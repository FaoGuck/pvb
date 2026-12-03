"""P208 扰动条件化微调（docs/09；第 1–5 节 🔒 2026-12-02，第 6 节训练细节在闸门试跑后写死）。

评测与 P205b / P206 完全相同：单位 = 刺激对 p × 记录电极 r（P205b 的单位：全数据 N1 判为有），目标 = log N1 幅度，
指标 = 每名患者外层预测拼接后的 Spearman（题 B 主）+ 逐刺激对内 Spearman（次要）；折 / 可用折 = pvb/t2/folds.py。

一、数据准备（prep_run；scripts/p208_prep.py 在云上读原始数据一次）
  观测段 = observation.segment_table（与 P204 / P206 相同），可用通道 = observation.segment_valid（同一套屏蔽规则）；
  每个 owner 刺激对最多取 k 段（按 (患者, owner) 的固定种子抽，可复现），降采样到 512 Hz 存 float16（MVPFormer 的输入）；
  可选：同一段的冻结 BrainBERT 特征（PopT 的输入，与 P206 相同的读法）。只做段内运算，不跨段、不跨刺激对。

二、防泄漏（00 第 6 节第 2 条；tests/test_p208.py 做替换测试）
  测试折 f 的单位：观测段只来自 fold ∉ {f} 的 owner；本患者训练单位（fold g）：只来自 ∉ {f, g} 的 owner；
  跨患者训练时其他患者的单位（fold g）：只来自 ∉ {g} 的 owner。→ 本患者 fold f 的 owner 段与 fold f 的目标都不进本轮任何训练。
  经典特征（同一预测头的对照）用 baselines.build_features，排除规则相同。

三、模型 = 编码器（每个观测段一次前向 → 每个可用通道一个 D 维向量）+ 预测头
  模型一侧的输入 [E_r, s, E_r ⊙ s, |E_r − s|]（s = (E_e1 + E_e2) / 2，与 P206 的 Mh 同构）+ B0（与经典一侧同一个距离特征）；
  经典一侧的输入 [B0, B1, B2]；两侧是**同一结构**的两层 MLP（C4 原文的“同一预测头”）。
  目标在每名患者内用训练单位的均值 / 标准差标准化（跨患者训练需要；Spearman 不受影响）。

  2026-12-03 闸门 gate-2 后的修正（docs/09 第 6 节）：原来 4D + 1 维一起过 LayerNorm，距离那 1 维被 3 072 维嵌入淹没，
  微调后的 MVPFormer-S 连距离都没学到（闸门 5 人题 B 中位 −0.01，低于只用距离的 0.30）。现在：
  ①LayerNorm 只作用于嵌入部分，B0 用训练单位的均值 / 标准差标准化后拼在 LayerNorm 之后（ModelHead）；
  ②先线性探测再微调：前 warmup_epochs 轮编码器不求梯度、只训练预测头；③每 accum 个刺激对累积一次梯度；
  ④对照变体 zero（编码器输出全 0，同一个头）= 硬性冒烟检查：它应接近只用距离的 B0。
  2026-12-03 gate-3 后的第二次修正：zero 通过了（0.33 / 0.31），但加了嵌入反而更差（0.10 / 0.12）→ 两侧都改用
  TwoBranchHead：pred = f(B0) + g([LN(x), B0])，g 的最后一层初始化为 0（开始时两侧 = zero，x 只在能降损失时被用上）；
  训练时每个刺激对也取 n_train_segments（2）个段、预测取平均（与验证 / 测试的读法一致，降低嵌入噪声）。
"""
from __future__ import annotations

import zlib
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from pvb.t2 import observation as obs

# ---------------------------------------------------------------- 一、数据准备


def pick_segments(segs: pd.DataFrame, k: int, key: str) -> pd.DataFrame:
    """每个 owner 最多 k 段；种子 = crc32(key + owner)，与运行顺序无关。"""
    out = []
    for o, g in segs.groupby("owner_pair", sort=True):
        if len(g) <= k:
            out.append(g)
        else:
            rng = np.random.default_rng(zlib.crc32(f"{key}|{o}".encode()))
            out.append(g.iloc[np.sort(rng.choice(len(g), k, replace=False))])
    return pd.concat(out).reset_index(drop=True) if out else segs.iloc[0:0]


def prep_run(reader, chans: list[str], picks: list[int], segs: pd.DataFrame, sfreq: float, cfg_obs: dict,
             k: int, key: str, target_sf: float = 512.0, n_times: int = 1531, bb=None, xyz: dict | None = None) -> dict:
    """返回一个 run 的样本：seg_x (n_seg, n_ch, n_times) float16（不可用通道为 0）、seg_valid (n_seg, n_ch)、seg_owner、
    seg_next、channels；bb 不为 None 时另有 seg_bb (n_seg, n_ch, 768) float16（不可用为 NaN）。"""
    from pvb.t2.fm import resample
    sel = pick_segments(segs, k, key)
    n_ch = len(chans)
    ci = {c: i for i, c in enumerate(chans)}
    X = np.zeros((len(sel), n_ch, n_times), np.float16)
    V = np.zeros((len(sel), n_ch), bool)
    BB = np.full((len(sel), n_ch, 768), np.nan, np.float16) if bb is not None else None
    for j, r in enumerate(sel.itertuples(index=False)):
        x = reader.segments(picks, np.array([r.start]), r.stop - r.start)[0].astype(np.float64)
        valid = obs.segment_valid(x, r.owner_pair, r.next_pair, ci, cfg_obs)
        if valid.sum() < 2:
            continue
        idx = np.where(valid)[0]
        xv = np.nan_to_num(x[valid])
        y = resample(xv, sfreq, target_sf)
        m = min(n_times, y.shape[1])
        X[j][idx, :m] = y[:, :m].astype(np.float16)
        V[j, idx] = True
        if bb is not None:
            names = [chans[i] for i in idx]
            ctx = dict(names=names, xyz=None if xyz is None else np.array([xyz.get(n, (np.nan,) * 3) for n in names], float))
            F = bb.features(resample(xv, sfreq, bb.sfreq).astype(np.float32), ctx)
            BB[j][idx] = F.astype(np.float16)
    out = dict(channels=np.array(chans), seg_owner=sel.owner_pair.to_numpy().astype(str),
               seg_next=sel.next_pair.to_numpy().astype(str), seg_x=X, seg_valid=V)
    if BB is not None:
        out["seg_bb"] = BB
    return out


# ---------------------------------------------------------------- 二、患者数据与可用段


@dataclass
class Patient:
    """一名患者：评估单位（P205b 的单位）、折、经典特征用的观测池，以及 P208 的观测段样本（各 run 合到通道并集上）。"""
    sub: str
    units: pd.DataFrame                    # P205b 的单位（有 N1），含 stim_pair、channel、dist_mm、amp_log、fold
    source: pd.DataFrame                   # P205 的全部评估单位（B1 的标签来源）
    fold_of: dict
    pool: object                           # baselines.ObsPool（经典特征 B2）
    channels: list[str]
    seg_x: np.ndarray                      # (n_seg, n_ch, n_times) float16
    seg_valid: np.ndarray                  # (n_seg, n_ch) bool
    seg_owner: np.ndarray                  # (n_seg,) str
    seg_bb: np.ndarray | None = None
    xyz: np.ndarray | None = None          # (n_ch, 3) MNI
    ci: dict = field(default_factory=dict)

    def __post_init__(self):
        self.ci = {c: i for i, c in enumerate(self.channels)}
        self.seg_fold = np.array([self.fold_of.get(o, -1) for o in self.seg_owner])

    def allowed_segments(self, excl_folds: set) -> np.ndarray:
        """owner 不在 excl_folds 里、且 owner 有折号的段（没有折号的 owner = 不在本患者评估集里的刺激对，同样可用）。"""
        return np.where(~np.isin(self.seg_fold, list(excl_folds)))[0]


def merge_runs(runs: list[dict]) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """同一患者的多个 run（通道表可能不同）合到通道并集上；不在某个 run 里的通道在那些段里记为不可用。"""
    chans = sorted({c for r in runs for c in r["channels"].tolist()})
    ci = {c: i for i, c in enumerate(chans)}
    n_t = runs[0]["seg_x"].shape[2]
    has_bb = all("seg_bb" in r for r in runs)
    X, V, O, B = [], [], [], []
    for r in runs:
        idx = np.array([ci[c] for c in r["channels"].tolist()])
        n = len(r["seg_owner"])
        x = np.zeros((n, len(chans), n_t), np.float16); x[:, idx] = r["seg_x"]
        v = np.zeros((n, len(chans)), bool); v[:, idx] = r["seg_valid"]
        X.append(x); V.append(v); O.append(r["seg_owner"])
        if has_bb:
            b = np.full((n, len(chans), r["seg_bb"].shape[2]), np.nan, np.float16); b[:, idx] = r["seg_bb"]; B.append(b)
    return chans, np.concatenate(X), np.concatenate(V), np.concatenate(O), (np.concatenate(B) if has_bb else None)


def pair_electrodes(pair: str) -> tuple[str, str]:
    from pvb.t2 import io_d5
    e = io_d5.pair_electrodes(pair)
    return e[0], e[1]


# ---------------------------------------------------------------- 三、样本：一个刺激对 × 一组单位 × 可用段


@dataclass
class Item:
    pi: int                                # 患者下标
    pair: str
    rows: np.ndarray                       # 该患者 units 里的行号
    excl: frozenset                        # 观测段排除的折
    y: np.ndarray                          # 标准化后的目标


def make_items(P: list[Patient], plan: list[tuple[int, set, np.ndarray]], ystats: dict) -> list[Item]:
    """plan：(患者下标, 观测段排除的折, 该患者 units 的行掩码)。同一患者、同一刺激对、同一排除规则的单位合成一个 Item。"""
    items = []
    for pi, excl, mask in plan:
        u = P[pi].units
        mu, sd = ystats[pi]
        sub = u[mask]
        for pair, g in sub.groupby("stim_pair", sort=True):
            rows = g.index.to_numpy()
            items.append(Item(pi, pair, rows, frozenset(excl), ((u.amp_log.to_numpy()[rows] - mu) / sd).astype(np.float32)))
    return items


# ---------------------------------------------------------------- 四、torch 部分（编码器包装 + 同一预测头）


def build_torch():
    import torch
    from torch import nn

    class PairHead(nn.Module):
        """同一预测头：两层 MLP（docs/09 第 3 节）。模型一侧与经典一侧只是输入维数不同。"""

        def __init__(self, d_in, hidden=256, dropout=0.1):
            super().__init__()
            self.net = nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, hidden), nn.GELU(), nn.Dropout(dropout),
                                     nn.Linear(hidden, 1))

        def forward(self, z):
            return self.net(z).squeeze(-1)

    class TwoBranchHead(nn.Module):
        """两侧共用的预测头（12-03 gate-3 之后；docs/09 第 6 节）：pred = f(B0) + g([LN(x), B0])。
        f、g 都是与 PairHead 同样的两层 MLP（256、GELU、dropout 0.1）；**g 的最后一层初始化为 0** → 训练开始时两侧都等于
        只用距离的 zero，x 只在能降低损失时才被用上（gate-3：3 072 维嵌入直接拼进去时，头连 B0 都学不好）。
        模型一侧 x = 嵌入 [E_r, s, E_r ⊙ s, |E_r − s|]；经典一侧 x = [B1, B2]。B0 已按训练单位标准化。"""

        def __init__(self, d_x, d_side=3, hidden=256, dropout=0.1):
            super().__init__()
            self.f = nn.Sequential(nn.Linear(d_side, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, 1))
            self.norm = nn.LayerNorm(d_x)
            self.g = nn.Sequential(nn.Linear(d_x + d_side, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, 1))
            nn.init.zeros_(self.g[-1].weight); nn.init.zeros_(self.g[-1].bias)

        def forward(self, x, side):
            return (self.f(side) + self.g(torch.cat([self.norm(x), side], dim=1))).squeeze(-1)

    class ZeroEncoder(nn.Module):
        """对照变体 zero：每个通道输出 D 维全 0（没有可训练参数）→ 模型一侧只剩 B0。硬性冒烟检查用。"""

        def __init__(self, D=768):
            super().__init__()
            self.D = D

        def forward(self, x):
            return x.new_zeros((x.shape[0], self.D))

    class TinyEncoder(nn.Module):
        """测试用的小编码器（逐通道 1D 卷积 + 时间平均；D = 16）。不是 P208 的模型。"""

        def __init__(self, D=16):
            super().__init__()
            self.D = D
            self.c = nn.Sequential(nn.Conv1d(1, 8, 15, stride=4), nn.GELU(), nn.Conv1d(8, D, 9, stride=4))

        def forward(self, x):                     # x (C, T) → (C, D)
            x = x / (x.std(dim=1, keepdim=True) + 1e-6)
            return self.c(x[:, None]).mean(dim=2)

    class MVPFormerSeg(nn.Module):
        """MVPFormer：一个观测段的全部可用通道一起输入 (1, C, T) → tokens (1, C, 1, D) → (C, D)（与 P206 的读法相同）。"""

        def __init__(self, m, D):
            super().__init__()
            self.m, self.D = m, D

        def forward(self, x):
            return self.m(x[None], return_features=True)["tokens"][0].mean(dim=1)

    return dict(torch=torch, nn=nn, PairHead=PairHead, TwoBranchHead=TwoBranchHead, ZeroEncoder=ZeroEncoder,
                TinyEncoder=TinyEncoder, MVPFormerSeg=MVPFormerSeg)


def pair_features(E, ci_r, ci_1, ci_2):
    """E (n_ch, D)；返回 (n_r, 4D)。有效性由调用方用 unit_ok 判断。距离（B0）另走 ModelHead 的 side 输入。"""
    T = build_torch()["torch"]
    Er = E[ci_r]
    s = 0.5 * (E[ci_1] + E[ci_2])
    s = s.expand_as(Er)
    return T.cat([Er, s, Er * s, (Er - s).abs()], dim=1)


def b0_stats(P: list[Patient], items: list) -> tuple[np.ndarray, np.ndarray]:
    """B0 = baselines.b0(距离) 的均值 / 标准差，只用训练单位（与 run_classical 对经典特征的标准化同一规则）。"""
    from pvb.t2.baselines import b0
    X = np.vstack([b0(P[it.pi].units.dist_mm.to_numpy(float)[it.rows]) for it in items]) if items else np.ones((2, 3))
    mu, sd = X.mean(axis=0), X.std(axis=0)
    sd[sd == 0] = 1
    return mu, sd


def unit_ok(valid: np.ndarray, rr: np.ndarray, e1: int, e2: int) -> np.ndarray:
    """记录电极 r 与两个刺激电极在这个段里都可用。"""
    return valid[rr] & valid[e1] & valid[e2]


def choose_segment(p: Patient, allowed: np.ndarray, e1: int, e2: int, rng: np.random.Generator | None):
    """优先选 e1、e2 都可用的段；训练时随机选，测试时由调用方按顺序取。"""
    if len(allowed) == 0:
        return None
    ok = allowed[p.seg_valid[allowed, e1] & p.seg_valid[allowed, e2]]
    cand = ok if len(ok) else allowed
    return int(cand[rng.integers(len(cand))]) if rng is not None else cand


def choose_segments(p: Patient, allowed: np.ndarray, e1: int, e2: int, rng: np.random.Generator, k: int) -> list[int]:
    """训练用：从同一候选集（同 choose_segment）里不放回随机取 k 个段（不够就全取）。"""
    if len(allowed) == 0:
        return []
    ok = allowed[p.seg_valid[allowed, e1] & p.seg_valid[allowed, e2]]
    cand = ok if len(ok) else allowed
    return [int(s) for s in rng.choice(cand, min(k, len(cand)), replace=False)]


def encode_segment(enc, p: Patient, s: int, dev):
    """一个段 → (n_ch, D) 张量（不可用通道填 0）与有效掩码 (n_ch,) bool。
    不能用 NaN 占位：被屏蔽的行不进损失，但反向传播时 NaN × 0 = NaN 仍会污染梯度（模拟测试发现）。"""
    T = build_torch()["torch"]
    idx = np.where(p.seg_valid[s])[0]
    x = T.from_numpy(p.seg_x[s][idx].astype(np.float32)).to(dev)
    e = enc(x)
    E = T.zeros((len(p.channels), e.shape[1]), device=dev, dtype=e.dtype)
    E = E.index_copy(0, T.from_numpy(idx).to(dev), e)
    return E, p.seg_valid[s]


@dataclass
class TrainCfg:
    epochs: int = 30
    lr_head: float = 1e-3
    lr_enc: float = 1e-5
    train_encoder: bool = True
    weight_decay: float = 1e-2
    patience: int = 5                      # 只在预热之后计数
    n_test_segments: int = 8
    seed: int = 0
    warmup_epochs: int = 3                 # 先线性探测：前几轮编码器不求梯度、只训练预测头
    accum: int = 8                         # 每 accum 个刺激对（Item）更新一次
    n_train_segments: int = 2              # 训练时每个刺激对随机取几个段、预测取平均（验证 2、测试 n_test_segments）


def _val_score(pred: dict, items: list[Item], P: list[Patient]) -> float:
    """内层验证：按患者算 Spearman 再取平均（与外层指标同口径）。pred 的键 = (患者下标, 刺激对)（不同患者可能有同名刺激对）。"""
    from scipy.stats import spearmanr
    by = {}
    for it in items:
        k = (it.pi, it.pair)
        if k not in pred:
            continue
        ok = np.isfinite(pred[k])
        by.setdefault(it.pi, ([], []))
        by[it.pi][0].extend(it.y[ok].tolist()); by[it.pi][1].extend(pred[k][ok].tolist())
    sc = [spearmanr(a, b)[0] for a, b in by.values() if len(a) >= 5 and np.ptp(a) > 0 and np.ptp(b) > 0]
    return float(np.nanmean(sc)) if sc else -np.inf


def run_model(P: list[Patient], train: list[Item], val: list[Item], test: list[Item], enc_factory, D: int,
              cfg: TrainCfg, dev: str = "cpu", log=print) -> dict:
    """训练（内层验证早停，取最好的一轮）→ 对 test 的每个单位给预测（多个可用段取平均）。返回 {(pi, row): 预测}。"""
    tt = build_torch()
    T, nn = tt["torch"], tt["nn"]
    T.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    enc = enc_factory().to(dev)
    head = tt["TwoBranchHead"](4 * D, 3).to(dev)
    from pvb.t2.baselines import b0 as _b0
    b0_mu, b0_sd = b0_stats(P, train)

    def side(p, rows):
        return T.from_numpy(((_b0(p.units.dist_mm.to_numpy(float)[rows]) - b0_mu) / b0_sd).astype(np.float32)).to(dev)

    params = [{"params": list(head.parameters()), "lr": cfg.lr_head}]
    enc_params = [q for q in enc.parameters() if q.requires_grad]
    if cfg.train_encoder and enc_params:
        params.append({"params": enc_params, "lr": cfg.lr_enc})
    else:
        for q in enc.parameters():
            q.requires_grad_(False)
    train_enc = cfg.train_encoder and bool(enc_params)
    opt = T.optim.AdamW(params, weight_decay=cfg.weight_decay)

    def predict_items(items, n_seg, stochastic=False):
        enc.eval(); head.eval()
        out = {}
        with T.no_grad():
            for it in items:
                p = P[it.pi]
                e1, e2 = (p.ci.get(e) for e in pair_electrodes(it.pair))
                if e1 is None or e2 is None:
                    continue
                cand = choose_segment(p, p.allowed_segments(it.excl), e1, e2, None)
                if cand is None or len(cand) == 0:
                    continue
                rr = np.array([p.ci[c] for c in p.units.channel.to_numpy()[it.rows]])
                sd_ = side(p, it.rows)
                acc = T.zeros(len(rr), device=dev); cnt = T.zeros(len(rr), device=dev)
                for s in cand:                          # 按顺序取段，直到每个单位都有 n_seg 个有效段（记录电极可能在某些段里被屏蔽）
                    if bool((cnt >= n_seg).all()):
                        break
                    E, vmask = encode_segment(enc, p, int(s), dev)
                    z = pair_features(E, T.from_numpy(rr).to(dev), e1, e2)
                    ok = T.from_numpy(unit_ok(vmask, rr, e1, e2)).to(dev) & (cnt < n_seg)
                    if ok.any():
                        acc[ok] += head(z[ok], sd_[ok]); cnt[ok] += 1
                pred = (acc / cnt.clamp(min=1)).cpu().numpy()
                pred[cnt.cpu().numpy() == 0] = np.nan
                out[(it.pi, it.pair, tuple(it.rows))] = pred
        return out

    best, best_state, bad = -np.inf, None, 0
    accum = max(1, int(cfg.accum))
    for ep in range(cfg.epochs):
        warm = ep < cfg.warmup_epochs                  # 预热：编码器不求梯度、eval 模式（只训练预测头）
        enc.train(train_enc and not warm); head.train()
        order = rng.permutation(len(train))
        tot, n, k_acc = 0.0, 0, 0
        opt.zero_grad()
        for i in order:
            it = train[i]
            p = P[it.pi]
            e1, e2 = (p.ci.get(e) for e in pair_electrodes(it.pair))
            if e1 is None or e2 is None:
                continue
            segs = choose_segments(p, p.allowed_segments(it.excl), e1, e2, rng, cfg.n_train_segments)
            if not segs:
                continue
            rr = np.array([p.ci[c] for c in p.units.channel.to_numpy()[it.rows]])
            rr_t = T.from_numpy(rr).to(dev)
            sd_ = side(p, it.rows)
            acc = T.zeros(len(rr), device=dev); cnt = T.zeros(len(rr), device=dev)
            for s in segs:                             # 与测试同一读法：各段的预测取平均
                with T.set_grad_enabled(train_enc and not warm):
                    E, vmask = encode_segment(enc, p, s, dev)
                z = pair_features(E, rr_t, e1, e2)
                okm = T.from_numpy(unit_ok(vmask, rr, e1, e2)).to(dev)
                acc = acc + T.where(okm, head(z, sd_), T.zeros_like(acc)); cnt = cnt + okm.float()
            ok = cnt > 0
            if not ok.any():
                continue
            y = T.from_numpy(it.y).to(dev)
            loss = (((acc / cnt.clamp(min=1)) - y)[ok] ** 2).mean()
            (loss / accum).backward()                  # 每个刺激对同权；累积 accum 个再更新
            k_acc += 1
            if k_acc == accum:
                opt.step(); opt.zero_grad(); k_acc = 0
            tot += float(loss) * int(ok.sum()); n += int(ok.sum())
        if k_acc:
            opt.step(); opt.zero_grad()
        vp = predict_items(val, 2)
        vs = _val_score({(k[0], k[1]): v for k, v in vp.items()}, val, P) if val else -tot
        log(f"    epoch {ep + 1}{'（预热）' if warm else ''}: 训练 MSE {tot / max(n, 1):.4f}  验证 Spearman {vs:.4f}")
        if vs > best + 1e-6:
            best, bad = vs, 0
            best_state = ({k: v.detach().clone() for k, v in enc.state_dict().items()},
                          {k: v.detach().clone() for k, v in head.state_dict().items()})
        elif not warm:
            bad += 1
            if bad >= cfg.patience:
                break
    if best_state is not None:
        enc.load_state_dict(best_state[0]); head.load_state_dict(best_state[1])
    tp = predict_items(test, cfg.n_test_segments)
    out = {}
    for (pi, _pair, rows), pred in tp.items():
        for r, v in zip(rows, pred):
            out[(pi, int(r))] = float(v)
    return out


def fold_embed_sums(enc, p: Patient, dev) -> tuple[dict, dict]:
    """冻结编码器：每个段编码一次，按 owner 的折（seg_fold，−1 = 不在评估集里的刺激对）累加 → {折: (n_ch, D) 和}、{折: (n_ch,) 段数}。
    与 P206 的 EmbedPool 同一读法（按可用 owner 求平均），只是段来自 P208 的样本。"""
    T = build_torch()["torch"]
    S, C = {}, {}
    with T.no_grad():
        for s in range(len(p.seg_owner)):
            if not p.seg_valid[s].any():
                continue
            E, v = encode_segment(enc, p, s, dev)
            f = int(p.seg_fold[s])
            if f not in S:
                S[f] = np.zeros((len(p.channels), E.shape[1]), np.float64); C[f] = np.zeros(len(p.channels))
            S[f] += E.float().cpu().numpy() * v[:, None]; C[f] += v
    return S, C


def frozen_features(P: list[Patient], plan, sums: dict, ystats: dict, dev="cpu"):
    """plan 同 make_items。每个单位：可用折（∉ excl）全部段的平均嵌入 → pair_features；B0 另给。
    返回 (X (n, 4D), B0 (n, 3), y, keys)；记录电极或刺激电极在可用段里一次都没出现的单位不要。"""
    T = build_torch()["torch"]
    from pvb.t2.baselines import b0
    Xs, Bs, ys, keys = [], [], [], []
    for pi, excl, mask in plan:
        p = P[pi]
        S, C = sums[pi]
        fs = [f for f in S if f not in excl]
        if not fs or not mask.any():
            continue
        Ssum = sum(S[f] for f in fs); Csum = sum(C[f] for f in fs)
        Em = T.from_numpy((Ssum / np.maximum(Csum, 1)[:, None]).astype(np.float32)).to(dev)
        u = p.units
        mu, sd = ystats[pi]
        rows = np.where(mask)[0]
        for pair, g in u.iloc[rows].groupby("stim_pair", sort=True):
            e1, e2 = (p.ci.get(e) for e in pair_electrodes(pair))
            if e1 is None or e2 is None:
                continue
            rr_all = g.index.to_numpy()
            rr = np.array([p.ci[c] for c in u.channel.to_numpy()[rr_all]])
            ok = (Csum[rr] > 0) & (Csum[e1] > 0) & (Csum[e2] > 0)
            if not ok.any():
                continue
            z = pair_features(Em, T.from_numpy(rr[ok]).to(dev), e1, e2).cpu().numpy()
            Xs.append(z); Bs.append(b0(u.dist_mm.to_numpy(float)[rr_all[ok]]))
            ys.append(((u.amp_log.to_numpy()[rr_all[ok]] - mu) / sd).astype(np.float32))
            keys += [(pi, int(r)) for r in rr_all[ok]]
    if not Xs:
        return np.zeros((0, 1), np.float32), np.zeros((0, 3)), np.zeros(0, np.float32), []
    return np.vstack(Xs).astype(np.float32), np.vstack(Bs), np.concatenate(ys), keys


def run_frozen(P: list[Patient], train_plan, val_plan, test_plan, enc_factory, cfg: TrainCfg, ystats: dict, dev="cpu",
               cache: dict | None = None, log=print) -> dict:
    """frozen 变体（12-03 gate-4 后；docs/09 第 6 节）：冻结编码器 + 可用折**全部段**的平均嵌入（P206 的读法）→ 同一个 TwoBranchHead，
    训练方式与 run_classical 相同（表格数据，小批量，内层验证早停）。cache：{患者下标: fold_embed_sums}，同一进程内复用。"""
    tt = build_torch()
    T = tt["torch"]
    T.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    cache = {} if cache is None else cache
    need = sorted({pi for plan in (train_plan, val_plan, test_plan) for pi, _e, _m in plan} - set(cache))
    if need:
        enc = enc_factory().to(dev).eval()
        for pi in need:
            cache[pi] = fold_embed_sums(enc, P[pi], dev)
        del enc
    Xtr, Btr, ytr, _ = frozen_features(P, train_plan, cache, ystats, dev)
    Xva, Bva, yva, kva = frozen_features(P, val_plan, cache, ystats, dev)
    Xte, Bte, _, kte = frozen_features(P, test_plan, cache, ystats, dev)
    bmu, bsd = Btr.mean(axis=0), Btr.std(axis=0); bsd[bsd == 0] = 1
    to = lambda X: T.from_numpy(np.asarray(X, np.float32)).to(dev)  # noqa: E731
    tb = lambda B: to((B - bmu) / bsd)  # noqa: E731
    Xtr_t, Btr_t, ytr_t = to(Xtr), tb(Btr), to(ytr)
    Xva_t, Bva_t, Xte_t, Bte_t = to(Xva), tb(Bva), to(Xte), tb(Bte)
    head = tt["TwoBranchHead"](Xtr.shape[1], 3).to(dev)
    opt = T.optim.AdamW(head.parameters(), lr=cfg.lr_head, weight_decay=cfg.weight_decay)
    from scipy.stats import spearmanr
    va_pi = np.array([k[0] for k in kva])
    best, state, bad = -np.inf, None, 0
    for ep in range(cfg.epochs * 4):
        head.train()
        for b in np.array_split(rng.permutation(len(ytr)), max(1, len(ytr) // 256)):
            loss = ((head(Xtr_t[b], Btr_t[b]) - ytr_t[b]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        head.eval()
        with T.no_grad():
            pv = head(Xva_t, Bva_t).cpu().numpy() if len(yva) else np.zeros(0)
        sc = [spearmanr(yva[va_pi == i], pv[va_pi == i])[0] for i in np.unique(va_pi) if (va_pi == i).sum() >= 5]
        vs = float(np.nanmean(sc)) if sc else -np.inf
        if vs > best + 1e-6:
            best, bad, state = vs, 0, {k: v.detach().clone() for k, v in head.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg.patience * 2:
                break
    if state is not None:
        head.load_state_dict(state)
    head.eval()
    with T.no_grad():
        pt = head(Xte_t, Bte_t).cpu().numpy() if len(kte) else np.zeros(0)
    return {k: float(v) for k, v in zip(kte, pt)}


def run_classical(P: list[Patient], train_plan, val_plan, test_plan, cfg: TrainCfg, ystats: dict, dev="cpu", log=print) -> dict:
    """同一预测头接经典特征 [B0, B1, B2]（C4 的主比较）。特征按每个单位的排除规则算（baselines.build_features）。
    plan 同 make_items：(患者下标, 排除的折, 行掩码)。"""
    from pvb.t2 import baselines as bl
    tt = build_torch()
    T = tt["torch"]
    T.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)

    def feats(plan, ystats):
        Xs, ys, keys = [], [], []
        for pi, excl, mask in plan:
            p = P[pi]
            u = p.units[mask]
            if not len(u):
                continue
            F = bl.build_features(u, p.fold_of, p.pool, set(excl), source=p.source)
            X = np.hstack([F[k] for k in ("B0", "B1", "B2") if k in F]).astype(np.float64)   # 没有观测池（测试）时无 B2
            mu, sd = ystats[pi]
            Xs.append(X); ys.append(((u.amp_log.to_numpy() - mu) / sd).astype(np.float32))
            keys += [(pi, int(r)) for r in u.index]
        return (np.vstack(Xs), np.concatenate(ys), keys) if Xs else (np.zeros((0, 1)), np.zeros(0), [])

    Xtr, ytr, _ = feats(train_plan, ystats)
    Xva, yva, kva = feats(val_plan, ystats)
    Xte, _, kte = feats(test_plan, ystats)
    med = np.nanmedian(Xtr, axis=0); med = np.where(np.isfinite(med), med, 0.0)
    fill = lambda X: np.where(np.isfinite(X), X, med)  # noqa: E731
    Xtr, Xva, Xte = fill(Xtr), fill(Xva), fill(Xte)
    mu, sd = Xtr.mean(axis=0), Xtr.std(axis=0); sd[sd == 0] = 1
    to = lambda X: T.from_numpy(((X - mu) / sd).astype(np.float32)).to(dev)  # noqa: E731
    Xtr_t, Xva_t, Xte_t, ytr_t = to(Xtr), to(Xva), to(Xte), T.from_numpy(ytr).to(dev)
    # 同一个两支头（TwoBranchHead）：前 3 列 = B0（baselines.b0 的 [d, log d, 1/d]）走 side，其余 [B1, B2] 走 x
    nb0 = 3
    head = tt["TwoBranchHead"](Xtr.shape[1] - nb0, nb0).to(dev)
    H = lambda X: head(X[:, nb0:], X[:, :nb0])  # noqa: E731
    opt = T.optim.AdamW(head.parameters(), lr=cfg.lr_head, weight_decay=cfg.weight_decay)
    best, state, bad = -np.inf, None, 0
    from scipy.stats import spearmanr
    va_pi = np.array([k[0] for k in kva])
    for ep in range(cfg.epochs * 4):                    # 表格数据一轮很快，轮数放宽，同样早停
        head.train()
        for b in np.array_split(rng.permutation(len(ytr)), max(1, len(ytr) // 256)):
            loss = ((H(Xtr_t[b]) - ytr_t[b]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        head.eval()
        with T.no_grad():
            pv = H(Xva_t).cpu().numpy() if len(yva) else np.zeros(0)
        sc = [spearmanr(yva[va_pi == i], pv[va_pi == i])[0] for i in np.unique(va_pi) if (va_pi == i).sum() >= 5]
        vs = float(np.nanmean(sc)) if sc else -np.inf
        if vs > best + 1e-6:
            best, bad, state = vs, 0, {k: v.detach().clone() for k, v in head.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg.patience * 2:
                break
    if state is not None:
        head.load_state_dict(state)
    head.eval()
    with T.no_grad():
        pt = H(Xte_t).cpu().numpy() if len(kte) else np.zeros(0)
    return {k: float(v) for k, v in zip(kte, pt)}


# ---------------------------------------------------------------- 五、训练方案（跨患者 A / 患者内 B）


def patient_groups(subs: list[str], n_groups: int = 5, seed: int = 0) -> dict:
    """跨患者：患者按固定种子打乱后轮流分到 n_groups 组。"""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(subs))
    return {subs[i]: int(k % n_groups) for k, i in enumerate(order)}


def split_val(P: list[Patient], pi: int, mask: np.ndarray, frac: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """内层验证：从训练单位里按刺激对留出 frac（固定种子），返回 (训练掩码, 验证掩码)。"""
    u = P[pi].units
    pairs = np.array(sorted(u.stim_pair[mask].unique()))
    if len(pairs) < 3:
        return mask, np.zeros(len(u), bool)
    rng = np.random.default_rng(zlib.crc32(f"{P[pi].sub}|{seed}".encode()))
    nv = max(1, int(round(frac * len(pairs))))
    vp = set(rng.choice(pairs, nv, replace=False).tolist())
    isv = u.stim_pair.isin(vp).to_numpy()
    return mask & ~isv, mask & isv


def plans_cross_patient(P: list[Patient], groups: dict, G: int, f: int, val_frac: float, seed: int):
    """方式 A 的一次训练（测试组 G、测试折 f）。返回 (train_plan, val_plan, test_plan)，元素 = (患者下标, 排除的折, 行掩码)。"""
    train, val, test = [], [], []
    for pi, p in enumerate(P):
        fold = p.units.fold.to_numpy()
        if groups[p.sub] == G:
            test.append((pi, {f}, fold == f))
            for g in sorted(set(fold) - {f}):
                tr, va = split_val(P, pi, fold == g, val_frac, seed + 1000 * g)
                train.append((pi, {f, g}, tr)); val.append((pi, {f, g}, va))
        else:
            for g in sorted(set(fold)):
                tr, va = split_val(P, pi, fold == g, val_frac, seed + 1000 * g)
                train.append((pi, {g}, tr)); val.append((pi, {g}, va))
    return train, val, test


def plans_within(P: list[Patient], pi: int, f: int, val_frac: float, seed: int):
    """方式 B 的一次训练（患者 pi、测试折 f）：只用本患者的其他折。"""
    p = P[pi]
    fold = p.units.fold.to_numpy()
    train, val = [], []
    for g in sorted(set(fold) - {f}):
        tr, va = split_val(P, pi, fold == g, val_frac, seed + 1000 * g)
        train.append((pi, {f, g}, tr)); val.append((pi, {f, g}, va))
    return train, val, [(pi, {f}, fold == f)]


def target_stats(P: list[Patient], plan) -> dict:
    """每名患者目标的均值 / 标准差，只用该方案里的训练单位（测试折的目标不参与）。"""
    st = {}
    for pi, _excl, mask in plan:
        st.setdefault(pi, []).append(P[pi].units.amp_log.to_numpy()[mask])
    out = {}
    for pi in range(len(P)):
        v = np.concatenate(st[pi]) if pi in st else np.array([])
        out[pi] = (float(v.mean()), float(v.std()) or 1.0) if len(v) > 1 else (0.0, 1.0)
    return out
