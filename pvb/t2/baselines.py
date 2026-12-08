"""T2 平凡与经典基线（00 第 4 节 P205）与统一的评估（第 5.2 节）。

单位 = 刺激对 p × 记录电极 r（评估集已排除刺激电极与相邻电极）；目标 = N1 有无。每名患者分别：
  B0 距离        d、log d、1/d（刺激对中点到 r 的 MNI 距离）
  B1 接收端先验  r 作为记录电极、对“可用折”里其他刺激对的 N1 出现率与 N1 窗最小值的均值
  B2 连接度      观测段（只来自“可用折”刺激对的段）上 r 与 p 的两个电极之间各连接度的均值与最大值
  B3 = B0 + B1 + B2
“可用折”：测试折 f 的单位 → 除 f 外的折；训练单位（在折 g）→ 除 f、g 外的折。于是任何单位的特征都不含
它自己刺激对的标签或观测段，且训练与测试的特征按同一方式构造。
预测头：标准化 + L2 逻辑回归；C 由训练折上的留一折（按折分组）内层 CV 选（AUROC）。
P205b（task="reg"）：目标改为连续值（响应电极的幅度），预测头 = 标准化 + 岭回归，α 由同样的内层 CV 按 Spearman 选。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

FEATURE_SETS = {"B0": ["B0"], "B1": ["B1"], "B2": ["B2"], "B0+B1": ["B0", "B1"], "B0+B2": ["B0", "B2"],
                "B3": ["B0", "B1", "B2"]}


class ObsPool:
    """把一名患者各 run 的 owner 累加量合到患者级通道表上，按“可用 owner 集合”求平均连接度。"""

    def __init__(self, accs: list[dict]):
        chans = sorted({c for a in accs for c in a["channels"]})
        self.chans = chans
        self.ci = {c: i for i, c in enumerate(chans)}
        self.measures = list(accs[0]["measures"])
        owners = sorted({o for a in accs for o in a["owners"]})
        self.owners = owners
        oi = {o: i for i, o in enumerate(owners)}
        n, m = len(chans), len(self.measures)
        self.sums = np.zeros((len(owners), m, n, n))
        self.counts = np.zeros((len(owners), n, n))
        for a in accs:
            idx = np.array([self.ci[c] for c in a["channels"]])
            for k, o in enumerate(a["owners"]):
                self.sums[oi[o]][:, idx[:, None], idx[None, :]] += a["sums"][k]
                self.counts[oi[o]][np.ix_(idx, idx)] += a["counts"][k]
        self._cache: dict = {}

    def mean(self, owner_mask: np.ndarray) -> np.ndarray:
        key = owner_mask.tobytes()
        if key not in self._cache:
            s = self.sums[owner_mask].sum(axis=0)
            c = self.counts[owner_mask].sum(axis=0)
            with np.errstate(all="ignore"):
                M = s / c[None]
            d = np.arange(M.shape[1])
            M[:, d, d] = np.nan                            # 自身连接无意义（置换时 r 可能正是刺激电极）
            self._cache[key] = M
        return self._cache[key]


def b0(dist: np.ndarray) -> np.ndarray:
    d = np.maximum(dist, 1.0)
    return np.stack([d, np.log(d), 1.0 / d], axis=1)


def b1(units: pd.DataFrame, source: pd.DataFrame, allowed_pairs: set) -> np.ndarray:
    """units 的接收端先验：source（患者的全部单位）里“可用折”刺激对的标签，按记录电极平均。"""
    tr = source[source.stim_pair.isin(allowed_pairs)]
    g = tr.groupby("channel").agg(rate=("n1_detected", "mean"), amp=("winmin_uv", "mean"))
    return g.reindex(units.channel.to_numpy()).to_numpy(float)


def b2(units: pd.DataFrame, pool: ObsPool, owner_mask: np.ndarray) -> np.ndarray:
    M = pool.mean(owner_mask)                          # (n_meas, n_ch, n_ch)
    ci = pool.ci
    n = len(units)
    out = np.full((n, 2 * M.shape[0]), np.nan)
    r = np.array([ci.get(c, -1) for c in units.channel])
    e = np.array([[ci.get(x, -1) for x in p.split("-")] for p in units.stim_pair])
    ok = (r >= 0) & (e >= 0).all(axis=1)
    v1 = M[:, e[ok, 0], r[ok]].T
    v2 = M[:, e[ok, 1], r[ok]].T
    out[ok, : M.shape[0]] = np.nanmean(np.stack([v1, v2]), axis=0)
    out[ok, M.shape[0]:] = np.nanmax(np.stack([v1, v2]), axis=0)
    return out


def build_features(units: pd.DataFrame, fold_of_pair: dict, pool: ObsPool | None, excl_folds: set,
                   b2_pair_map: dict | None = None, source: pd.DataFrame | None = None, extra=None,
                   keep_pairs: set | None = None) -> dict:
    """对 units（同一组“可用折”）构造 B0/B1/B2。excl_folds = 不可用的折；source = 患者全部单位（B1 的标签来源，
    只取可用折的刺激对）。b2_pair_map：置换时 刺激对 → 取其 B2 的刺激对。
    extra（P206，2026-11-27）：extra(units, allowed) → {块名: (n, d) 数组}，allowed = 可用折的刺激对集合；
    基础模型表征只能来自 allowed 刺激对的观测段（pvb/t2/fm.py 的 EmbedPool 保证）。
    keep_pairs（P214，2026-12-08；默认 None = 原行为）：只保留这些刺激对——可用折集合与它取交集（没抽中的刺激对
    不进 B1 的标签来源、不进 B2 / extra 的观测段平均）。"""
    allowed = {p for p, f in fold_of_pair.items() if f not in excl_folds and (keep_pairs is None or p in keep_pairs)}
    src = units if source is None else source
    feats = {"B0": b0(units.dist_mm.to_numpy(float)), "B1": b1(units, src, allowed)}
    if pool is not None:
        om = np.array([o in allowed for o in pool.owners])
        u = units if b2_pair_map is None else units.assign(stim_pair=units.stim_pair.map(b2_pair_map))
        feats["B2"] = b2(u, pool, om)
    if extra is not None:
        feats.update(extra(units, allowed))
    return feats


def _fit_predict(Xtr, ytr, Xte, C, task: str = "clf", n_hi: int = 0, n_pc: int = 0):
    """task = clf：C 是逻辑回归的 C；task = reg：C 是岭回归的 α。
    n_hi > 0 且 n_pc > 0（P206，2026-11-27）：最后 n_hi 列（高维表征块）先标准化、只在训练集上拟合 PCA 降到 n_pc 维，
    再与前面的低维列（B0 等）拼接、整体标准化。n_hi = 0 时与 P205 / P205b 完全相同。"""
    med = np.nanmedian(Xtr, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    Xtr = np.where(np.isfinite(Xtr), Xtr, med); Xte = np.where(np.isfinite(Xte), Xte, med)
    if len(np.unique(ytr)) < 2:                        # 训练集只有一类 / 一个值：给常数预测
        return np.full(len(Xte), float(np.mean(ytr)))
    if n_hi > 0 and n_pc > 0:
        lo = Xtr.shape[1] - n_hi
        sh = StandardScaler().fit(Xtr[:, lo:])
        k = int(min(n_pc, n_hi, len(Xtr) - 1))
        pca = PCA(n_components=k, svd_solver="randomized" if k < min(len(Xtr), n_hi) // 2 else "full",
                  random_state=0).fit(sh.transform(Xtr[:, lo:]))
        Xtr = np.hstack([Xtr[:, :lo], pca.transform(sh.transform(Xtr[:, lo:]))])
        Xte = np.hstack([Xte[:, :lo], pca.transform(sh.transform(Xte[:, lo:]))])
    sc = StandardScaler().fit(Xtr)
    if task == "reg":
        return Ridge(alpha=C).fit(sc.transform(Xtr), ytr).predict(sc.transform(Xte))
    m = LogisticRegression(C=C, max_iter=2000).fit(sc.transform(Xtr), ytr)
    return m.predict_proba(sc.transform(Xte))[:, 1]


def _hi_transform(Htr, Hte, n_pc: int):
    """高维块的“缺失值中位数填补 → 标准化 → PCA”，只在 Htr 上拟合（与 _fit_predict 里的同一段逐位相同）。
    2026-11-30：抽出来是为了在 cv_predict 里按“外层折 × 内层留出”缓存——它与 C / α、特征组合都无关。"""
    Htr = np.asarray(Htr, np.float64); Hte = np.asarray(Hte, np.float64)
    med = np.nanmedian(Htr, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    Htr = np.where(np.isfinite(Htr), Htr, med); Hte = np.where(np.isfinite(Hte), Hte, med)
    n_hi = Htr.shape[1]
    sh = StandardScaler().fit(Htr)
    k = int(min(n_pc, n_hi, len(Htr) - 1))
    pca = PCA(n_components=k, svd_solver="randomized" if k < min(len(Htr), n_hi) // 2 else "full",
              random_state=0).fit(sh.transform(Htr))
    return pca.transform(sh.transform(Htr)), pca.transform(sh.transform(Hte))


def _fit_predict_z(Ltr, ytr, Lte, Ztr, Zte, C, task: str = "clf"):
    """低维块原样（缺失值按训练集中位数填补）+ 已变换好的高维块 Z → 整体标准化 → 预测头。与 _fit_predict 逐位相同。"""
    Ltr = np.asarray(Ltr, np.float64); Lte = np.asarray(Lte, np.float64)
    if Ltr.shape[1]:
        med = np.nanmedian(Ltr, axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        Ltr = np.where(np.isfinite(Ltr), Ltr, med); Lte = np.where(np.isfinite(Lte), Lte, med)
    if len(np.unique(ytr)) < 2:
        return np.full(len(Lte), float(np.mean(ytr)))
    Xtr, Xte = np.hstack([Ltr, Ztr]), np.hstack([Lte, Zte])
    sc = StandardScaler().fit(Xtr)
    if task == "reg":
        return Ridge(alpha=C).fit(sc.transform(Xtr), ytr).predict(sc.transform(Xte))
    m = LogisticRegression(C=C, max_iter=2000).fit(sc.transform(Xtr), ytr)
    return m.predict_proba(sc.transform(Xte))[:, 1]


def safe_spearman(y, s) -> float:
    y, s = np.asarray(y, float), np.asarray(s, float)
    ok = np.isfinite(y) & np.isfinite(s)
    if ok.sum() < 3 or np.ptp(y[ok]) == 0 or np.ptp(s[ok]) == 0:
        return float("nan")
    return float(spearmanr(y[ok], s[ok])[0])


def safe_auc(y, s) -> float:
    y = np.asarray(y, bool)
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else float("nan")


def cv_predict(units: pd.DataFrame, fold_of_pair: dict, pool: ObsPool | None, sets: list[str], cfg_b: dict,
               fixed_C: dict | None = None, b2_pair_map: dict | None = None, target: str = "n1_detected",
               task: str = "clf", source: pd.DataFrame | None = None, feature_sets: dict | None = None,
               extra=None, pca_blocks: tuple = (), n_pc: int = 0, cache_hi: bool = True,
               keep_pairs: set | None = None) -> tuple[dict, dict]:
    """外层 K 折（按刺激对的折）。返回 {set: 每个单位的预测分数}、{(set, fold): 选中的 C（或 α）}。
    task = clf（P205，目标 N1 有无，按 AUROC 选 C，网格 cfg_b["C_grid"]）/ reg（P205b，连续目标，按 Spearman 选 α，
    网格 cfg_b["alpha_grid"]）。source = B1 的标签来源（默认 units 本身；P205b 传 P205 的全部评估单位）。
    P206（2026-11-27；默认值下行为不变）：feature_sets = {set: [块名…]}（默认 FEATURE_SETS）；extra 见 build_features；
    pca_blocks 里的块排在最后，在预测头里只在训练集上 PCA 到 n_pc 维（_fit_predict）。
    cache_hi（2026-11-30）：高维块的“填补 → 标准化 → PCA”只取决于训练行，与 C / α 和特征组合无关 → 每个“外层折 × 内层留出”
    只算一次（_hi_transform + _fit_predict_z），结果与 cache_hi=False（原来的逐次重算）逐位相同（tests/test_t2_p206.py 核对）。
    keep_pairs（P214 数据量曲线，2026-12-08；默认 None 时行为逐位不变）：训练单位只取这些刺激对的单位，特征的“可用折”
    也与它取交集；测试折的单位不受影响（全部评估）。tests/test_p214.py 核对。"""
    FS = FEATURE_SETS if feature_sets is None else feature_sets
    fold = units.stim_pair.map(fold_of_pair).to_numpy()
    kept = np.ones(len(units), bool) if keep_pairs is None else units.stim_pair.isin(keep_pairs).to_numpy()
    reg = task == "reg"
    y = units[target].to_numpy(float if reg else bool)
    src = units if source is None else source
    grid = cfg_b["alpha_grid"] if reg else cfg_b["C_grid"]
    K = int(np.nanmax(fold)) + 1
    pred = {s: np.full(len(units), np.nan) for s in sets}
    chosen = {}
    for f in range(K):
        te = fold == f
        if not te.any():
            continue
        Fte = build_features(units[te], fold_of_pair, pool, {f}, b2_pair_map, source=src, extra=extra,
                             keep_pairs=keep_pairs)
        tr_parts = {}
        trm = {g: (fold == g) & kept for g in range(K)}   # keep_pairs = None 时就是 fold == g
        for g in range(K):
            if g == f or not trm[g].any():
                continue
            tr_parts[g] = build_features(units[trm[g]], fold_of_pair, pool, {f, g}, b2_pair_map, source=src,
                                         extra=extra, keep_pairs=keep_pairs)
        gs = sorted(tr_parts)
        if not gs:                                         # keep_pairs 下训练集可能为空：这一折不预测（NaN）
            continue
        ytr = np.concatenate([y[trm[g]] for g in gs])
        gtr = np.concatenate([np.full(trm[g].sum(), g) for g in gs])
        Zc: dict = {}                                      # 2026-11-30：高维块的变换缓存，键 = (块名…, 内层留出 h 或 "out")
        for s in sets:
            lo_cols = [c for c in FS[s] if c not in pca_blocks]
            hi_cols = [c for c in FS[s] if c in pca_blocks]
            cols = lo_cols + hi_cols
            n_hi = sum(Fte[c].shape[1] for c in hi_cols)
            use_z = cache_hi and n_hi > 0 and n_pc > 0
            if use_z:
                Ltr = np.concatenate([np.hstack([tr_parts[g][c] for c in lo_cols] or [np.zeros((trm[g].sum(), 0))])
                                      for g in gs])
                Lte = np.hstack([Fte[c] for c in lo_cols] or [np.zeros((te.sum(), 0))])
                Htr = np.concatenate([np.hstack([tr_parts[g][c] for c in hi_cols]) for g in gs])
                Hte = np.hstack([Fte[c] for c in hi_cols])

                def zz(h, _key=tuple(hi_cols), _Htr=Htr, _Hte=Hte):
                    k = (_key, h)
                    if k not in Zc:
                        if h == "out":
                            Zc[k] = _hi_transform(_Htr, _Hte, n_pc)
                        else:
                            Zc[k] = _hi_transform(_Htr[gtr != h], _Htr[gtr == h], n_pc)
                    return Zc[k]

                def fitp(trm, vam, c, h, _Ltr=Ltr, _zz=zz):
                    if len(np.unique(ytr[trm])) < 2:       # 与 _fit_predict 相同：常数预测，且不去算 PCA
                        return np.full(int(np.sum(vam)), float(np.mean(ytr[trm])))
                    Ztr_, Zva_ = _zz(h)
                    return _fit_predict_z(_Ltr[trm], ytr[trm], _Ltr[vam], Ztr_, Zva_, c, task)
            else:
                Xtr = np.concatenate([np.hstack([tr_parts[g][c] for c in cols]) for g in gs])
                Xte = np.hstack([Fte[c] for c in cols])

                def fitp(trm, vam, c, h, _Xtr=Xtr, _n_hi=n_hi):
                    return _fit_predict(_Xtr[trm], ytr[trm], _Xtr[vam], c, task, _n_hi, n_pc)
            if fixed_C is not None:
                C = fixed_C[(s, f)]
            else:
                best, C = -np.inf, grid[0]
                for c in grid:
                    sc = []
                    for h in gs:                                   # 内层：在训练折上留一折
                        tr_h, va_h = gtr != h, gtr == h
                        if reg:
                            if va_h.sum() >= 3 and tr_h.sum() >= 3:
                                sc.append(safe_spearman(ytr[va_h], fitp(tr_h, va_h, c, h)))
                        elif 0 < ytr[va_h].sum() < va_h.sum() and 0 < ytr[tr_h].sum() < tr_h.sum():
                            sc.append(safe_auc(ytr[va_h], fitp(tr_h, va_h, c, h)))
                    v = np.nanmean(sc) if np.isfinite(sc).any() else -np.inf
                    if v > best:
                        best, C = v, c
            chosen[(s, f)] = C
            if use_z and len(np.unique(ytr)) < 2:
                pred[s][te] = np.full(int(te.sum()), float(np.mean(ytr)))
            elif use_z:
                Ztr_o, Zte_o = zz("out")
                pred[s][te] = _fit_predict_z(Ltr, ytr, Lte, Ztr_o, Zte_o, C, task)
            else:
                pred[s][te] = _fit_predict(Xtr, ytr, Xte, C, task, n_hi, n_pc)
    return pred, chosen
