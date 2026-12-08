#!/usr/bin/env python
"""P215-T2：嵌入与经典连接度的重叠（docs/15 第 7 节 🔒 2026-12-08，探索性、只描述；实现 docs/15c 第 0.3 节）。

每名患者 × 每个模型（题 B 的单位、折、可用折与 P206 相同；特征都只来自可用折 owner 的观测段）：
 ① 读出：M（Mh 训练集内 PCA 到 n_pc 维 + Ms）→ 多输出岭回归 → B2（18 维）、B4（36 维）。α 由训练折内留一折选（平均 R²）；
    目标按训练集均值 / SD 标准化后拟合，预测还原后外层拼接，逐维算 R²；报每个模型 B2 / B4 的中位 R²（逐维、逐患者）
 ② 方差分解：题 B 目标（log 幅度）上 B0、B0+B2、B0+M、B0+B2+M 的交叉验证 R²（cv_predict，与 P206 同一预测头，α 按 Spearman 选）：
    共同 = R²(B0+B2) + R²(B0+M) − R²(B0+B2+M)；B2 独有 = R²(B0+B2+M) − R²(B0+M)；M 独有 = R²(B0+B2+M) − R²(B0+B2)
用法：PRJ_ARGS = --models brainbert,popt,mvpformer_s,mvpformer_m,chronos,moment --subjects all --procs 56
输入：data/t2/d5/{ccep_labels, observation, lagcov, fm/<模型>}
输出：$PRJ_OUT/runs/P215_t2_overlap_d5/<时间>_<git7>/  readout.csv、partition.csv、subjects.tsv、report.md、DONE
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

CODE = Path(os.environ["PRJ_CODE"])
sys.path.insert(0, str(CODE))
from pvb.probing import runs  # noqa: E402
from pvb.t2 import baselines as bl, fm, linresp as lr, suppl as sp  # noqa: E402

EXP_ID = "P215_t2_overlap_d5"
PART_FS = {"B0": ["B0"], "B0+B2": ["B0", "B2"], "B0+M": ["B0", "Mh", "Ms"], "B0+B2+M": ["B0", "B2", "Mh", "Ms"]}


def _impute(tr, te):
    med = np.nanmedian(tr, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    return np.where(np.isfinite(tr), tr, med), np.where(np.isfinite(te), te, med)


def _fit_readout(Ztr, Str, Ytr, Zte, Ste, alpha):
    """M → Y（多输出）。Z = Mh 经 bl._hi_transform（训练集内填补、标准化、PCA）后的结果。
    Y 的缺失按训练集中位数补（只用于拟合），按训练集标准化；返回还原到原尺度的预测。"""
    Str, Ste = _impute(np.asarray(Str, float), np.asarray(Ste, float))
    Xtr, Xte = np.hstack([Str, Ztr]), np.hstack([Ste, Zte])
    sc = StandardScaler().fit(Xtr)
    Yf, _ = _impute(np.asarray(Ytr, float), np.asarray(Ytr[:1], float))
    mu, sd = Yf.mean(0), Yf.std(0)
    sd = np.where(sd > 0, sd, 1.0)
    m = Ridge(alpha=alpha).fit(sc.transform(Xtr), (Yf - mu) / sd)
    return m.predict(sc.transform(Xte)) * sd + mu


def _r2_cols(Y, P):
    return np.array([sp.r2(Y[:, j], P[:, j]) for j in range(Y.shape[1])])


def readout(r, fold_of, pool, u, extra, grid, n_pc):
    """外层按折；每个外层折内用留一折（训练折）选 α（平均 R²，忽略 NaN 维）。返回 {目标块: (Y, P)}。"""
    fold = r.stim_pair.map(fold_of).to_numpy()
    K = int(np.nanmax(fold)) + 1
    out = {}
    for f in range(K):
        te = fold == f
        if not te.any():
            continue
        Fte = bl.build_features(r[te], fold_of, pool, {f}, source=u, extra=extra)
        parts = {g: bl.build_features(r[fold == g], fold_of, pool, {f, g}, source=u, extra=extra)
                 for g in range(K) if g != f and (fold == g).any()}
        gs = sorted(parts)
        if not gs:
            continue
        gtr = np.concatenate([np.full((fold == g).sum(), g) for g in gs])
        cat = lambda k: np.concatenate([parts[g][k] for g in gs])  # noqa: E731
        Htr, Str = cat("Mh").astype(np.float64), cat("Ms")
        Zin = {h: bl._hi_transform(Htr[gtr != h], Htr[gtr == h], n_pc) for h in gs
               if (gtr != h).sum() >= 5 and (gtr == h).sum() >= 3}          # 与 α、目标块无关：每个内层留出只算一次
        Zout = bl._hi_transform(Htr, Fte["Mh"].astype(np.float64), n_pc)
        for blk in ("B2", "B4"):
            Ytr = cat(blk)
            best, A = -np.inf, grid[0]
            for a in grid:
                sc = []
                for h, (Zt, Zv) in Zin.items():
                    trm, vam = gtr != h, gtr == h
                    P = _fit_readout(Zt, Str[trm], Ytr[trm], Zv, Str[vam], a)
                    sc.append(np.nanmean(_r2_cols(Ytr[vam], P)))
                v = np.nanmean(sc) if np.isfinite(sc).any() else -np.inf
                if v > best:
                    best, A = v, a
            P = _fit_readout(Zout[0], Str, Ytr, Zout[1], Fte["Ms"], A)
            Y0, P0 = out.get(blk, (np.full((len(r), Ytr.shape[1]), np.nan), np.full((len(r), Ytr.shape[1]), np.nan)))
            Y0[te], P0[te] = Fte[blk], P
            out[blk] = (Y0, P0)
    return out


def run_part(sub: str, cfg: dict, data: Path, model: str):
    t0 = time.time()
    pc = cfg["p206"]
    cb = {**cfg["baselines"], **cfg["amplitude"]}
    u, pool, pairs, fold_of = sp.load_subject(sub, cfg, data)
    info = dict(subject=sub, model=model, n_units=len(u))
    ok, why = sp.evaluable(u, fold_of, cfg)
    if not ok:
        return {**info, "note": f"不可评估：{why}"}, [], [], f"SKIP {sub} {model} {why}"
    r = sp.resp_units(u)
    info["n_resp"] = len(r)
    if len(r) < cb["min_units"]:
        return {**info, "note": "有 N1 的单位太少"}, [], [], f"SKIP {sub} n_resp={len(r)}"
    ef = sorted(glob.glob(str(sp.fm_dir(cfg, data, model) / sub / "*_emb.npz")))
    lf = sorted(glob.glob(str(data / "t2" / "d5" / "lagcov" / sub / "*_lag.npz")))
    if not ef or not lf:
        return {**info, "note": "没有表征或 lagcov"}, [], [], f"MISS {sub} {model}"
    ep = fm.EmbedPool([dict(np.load(f, allow_pickle=False)) for f in ef])
    lp = lr.LagPool([dict(np.load(f, allow_pickle=False)) for f in lf])
    fx = fm.make_extra(ep)

    def extra(units, allowed):
        return {**fx(units, allowed), **lp.blocks(units, allowed)}

    n_pc = int(pc["n_pc"])
    ro = readout(r, fold_of, pool, u, extra, cb["alpha_grid"], n_pc)
    R1 = []
    for blk, (Y, P) in ro.items():
        rr = _r2_cols(Y, P)
        for j, v in enumerate(rr):
            R1.append(dict(subject=sub, model=model, target=blk, dim=j, r2=v, frac_nan=float(np.isnan(Y[:, j]).mean())))
    pr, _ = bl.cv_predict(r, fold_of, pool, list(PART_FS), cb, target="amp_log", task="reg", source=u,
                          feature_sets=PART_FS, extra=fx, pca_blocks=("Mh",), n_pc=n_pc)
    R2 = [dict(subject=sub, model=model, feature_set=s, r2=sp.r2(r.amp_log, pr[s]),
               spearman=bl.safe_spearman(r.amp_log, pr[s])) for s in PART_FS]
    info.update(note="", seconds=round(time.time() - t0, 1))
    med = {b: float(np.nanmedian(_r2_cols(*ro[b]))) for b in ro}
    v = {x["feature_set"]: x["r2"] for x in R2}
    return info, R1, R2, (f"OK  {sub}  {model}  读出 R² 中位 B2 {med.get('B2', np.nan):.3f} B4 {med.get('B4', np.nan):.3f}  "
                          f"R² B0+B2 {v['B0+B2']:.3f} B0+M {v['B0+M']:.3f} B0+B2+M {v['B0+B2+M']:.3f}  {info['seconds']} s")


def summarize(d: Path, ro: pd.DataFrame, pa: pd.DataFrame, info: pd.DataFrame, subs: list, log):
    n_fail = int(info.get("note", pd.Series(dtype=str)).fillna("").str.contains("FAIL").sum())
    rep = [f"# {EXP_ID}（探索性，只描述；docs/15c 第 0.3 节）", ""]
    if len(ro):
        per = ro.groupby(["model", "target", "subject"]).r2.median().reset_index()
        t1 = per.groupby(["model", "target"]).r2.describe(percentiles=[0.25, 0.5, 0.75])[["count", "25%", "50%", "75%"]]
        dimmed = ro.groupby(["model", "target", "dim"]).r2.median().unstack("dim").round(3)
        rep += ["## ① 从嵌入读出经典连接度（每名患者先取各维 R² 的中位，再看患者分布）", "", t1.round(3).to_string(), "",
                "逐维（患者中位）：B2 的 18 维 = 9 种连接度 ×（两个刺激电极的均值、最大值）；B4 的 36 维 = 4 个滞后 × 3 个 λ × 3", "",
                dimmed.to_string(), ""]
    if len(pa):
        w = pa.pivot_table(index=["model", "subject"], columns="feature_set", values="r2").reset_index()
        w["共同"] = w["B0+B2"] + w["B0+M"] - w["B0+B2+M"] - w["B0"]
        w["B2独有"] = w["B0+B2+M"] - w["B0+M"]
        w["M独有"] = w["B0+B2+M"] - w["B0+B2"]
        w["B0之上合计"] = w["B0+B2+M"] - w["B0"]
        w.to_csv(d / "partition_wide.csv", index=False)
        t2 = w.groupby("model")[["B0", "B0+B2", "B0+M", "B0+B2+M", "共同", "B2独有", "M独有", "B0之上合计"]].median()
        sp_ = pa.pivot_table(index="model", columns="feature_set", values="spearman", aggfunc="median")
        rep += ["## ② 题 B 目标的方差分解（交叉验证 R²，患者中位；共同 / 独有都在 B0 之上）", "", t2.round(4).to_string(), "",
                "- 共同 = R²(B0+B2) + R²(B0+M) − R²(B0+B2+M) − R²(B0)；B2 独有 = R²(B0+B2+M) − R²(B0+M)；M 独有 = R²(B0+B2+M) − R²(B0+B2)",
                "", "同一批预测的 Spearman（患者中位；B0+B2、B0+M 应与 P206 接近）：", "", sp_.round(4).to_string()]
    (d / "report.md").write_text("\n".join(rep) + "\n", encoding="utf-8")
    log("\n".join(rep))
    n_ev = pa.subject.nunique() if len(pa) else 0
    log(f"SUMMARY exp={EXP_ID} subjects={n_ev}/{len(subs)} fail={n_fail}")
    runs.mark_done(d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/datasets/p_d5_ds004080.yaml")
    ap.add_argument("--models", default=",".join(sp.PRETRAINED))
    ap.add_argument("--subjects", default="")
    ap.add_argument("--procs", type=int, default=5)
    a = ap.parse_args()
    cfg = yaml.safe_load(open(CODE / a.config, encoding="utf-8"))
    data = Path(os.environ["PRJ_DATA"])
    all_subs = sorted(Path(f).name[: -len("_labels.parquet")] for f in glob.glob(str(data / cfg["labels_dir"] / "*_labels.parquet")))
    subs = all_subs if a.subjects == "all" else ([s for s in a.subjects.split(",") if s] or cfg["subjects_gate"])
    models = [m for m in a.models.split(",") if m]
    d = runs.new_run_dir(Path(os.environ["PRJ_OUT"]), EXP_ID)
    runs.write_snapshot(d, {**cfg, "_args": vars(a), "_subjects": subs})
    log = runs.Log(d)
    log(f"{EXP_ID}: {len(subs)} 名患者 × {models}")
    I, R1, R2 = [], [], []
    jobs = [(s, m) for s in subs for m in models]
    with ProcessPoolExecutor(max_workers=max(1, min(a.procs, len(jobs)))) as ex:
        futs = {ex.submit(run_part, s, cfg, data, m): (s, m) for s, m in jobs}
        for fu in as_completed(futs):
            s, m = futs[fu]
            try:
                info, a1, a2, msg = fu.result()
            except Exception as e:  # noqa: BLE001
                info, a1, a2, msg = dict(subject=s, model=m, note=f"FAIL {e!r}"[:300]), [], [], f"FAIL {s} {m} {e!r}"
            I.append(info); R1 += a1; R2 += a2; log(msg)
    info = pd.DataFrame(I).sort_values(["subject", "model"])
    info.to_csv(d / "subjects.tsv", sep="\t", index=False)
    ro, pa = pd.DataFrame(R1), pd.DataFrame(R2)
    ro.to_csv(d / "readout.csv", index=False)
    pa.to_csv(d / "partition.csv", index=False)
    summarize(d, ro, pa, info, subs, log)


if __name__ == "__main__":
    main()
