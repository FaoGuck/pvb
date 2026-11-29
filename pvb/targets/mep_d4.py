"""P112：D4（ds004024）的 MEP 目标与质控的纯函数（🔒 2026-11-29 锁定，docs/00 第 14 节；docs/07_P112设计草案.md v1.0）。

与 D1（pvb/targets/mep.py、pvb/preprocess/qc.py）的对应：
  - mep_log / mep_resid / y_bin 的定义相同（log(max(峰峰值, 1 µV))、block 内 51 个试验滑动中位数去漂移、block 内中位数切分）；block = run
  - 质控规则相同（预激活 50 µV、block 内 MAD 3 × 1.4826、guard 0.9 s、W3 EEG 150 µV 不含 Fp1 / Fp2、坏导占比 > 20 %）
D4 特有（锁定）：
  - fit_tail：逐试验拟合 y = c + A·exp(−(t − t0)/τ)（拟合区避开脉冲饱和与 MEP 窗口），减去后再取峰峰值
  - 主窗口 15–55 ms；敏感性 S1 = 不校正 20–40、S2 = 校正 20–40
  - resolve_sides：两侧比 < 2 的 run 按同会话奇偶规律补判
  - bads_from_rest：D1 的 S3 判坏导规则用在 D4 的 rest run 上（数组版）
只用脉冲后的肌电（目标本身）和脉冲前的 EEG 窗口；不涉及 EEG 与 MEP 的关系。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from pvb.preprocess.qc import mad_outlier
from pvb.targets.mep import block_running_median


def ptp(x: np.ndarray, t_ms: np.ndarray, win) -> np.ndarray:
    m = (t_ms >= win[0]) & (t_ms <= win[1])
    s = x[..., m]
    return s.max(axis=-1) - s.min(axis=-1)


def fit_tail(seg: np.ndarray, t_ms: np.ndarray, fit_ms, t0_ms: float, tau_ms) -> tuple[np.ndarray, np.ndarray]:
    """seg：(n, T) µV。每行在拟合区上对每个 τ 做 c + A·exp(−(t − t0)/τ) 的最小二乘，取残差平方和最小的 τ。
    返回 (拟合曲线 (n, T)，选中的 τ (n,))。含 NaN 的行返回 NaN。τ = inf → 只拟合常数。"""
    fm = np.zeros(len(t_ms), bool)
    for a, b in fit_ms:
        fm |= (t_ms >= a) & (t_ms <= b)
    out = np.full(seg.shape, np.nan)
    tau_out = np.full(len(seg), np.nan)
    ok = np.isfinite(seg).all(axis=1)
    if not ok.any():
        return out, tau_out
    Y = seg[ok][:, fm].T                                    # (n_fit, n_ok)
    best_sse = np.full(ok.sum(), np.inf)
    best_curve = np.zeros((ok.sum(), len(t_ms)))
    best_tau = np.full(ok.sum(), np.nan)
    for tau in tau_ms:
        tau = float(tau)
        if np.isinf(tau):
            B_all = np.ones((len(t_ms), 1))
        else:
            B_all = np.stack([np.ones(len(t_ms)), np.exp(-(t_ms - t0_ms) / tau)], axis=1)
        B = B_all[fm]
        coef, *_ = np.linalg.lstsq(B, Y, rcond=None)        # (k, n_ok)
        sse = ((Y - B @ coef) ** 2).sum(axis=0)
        better = sse < best_sse - 1e-12
        if better.any():
            best_sse[better] = sse[better]
            best_curve[better] = (B_all @ coef[:, better]).T
            best_tau[better] = tau
    out[ok] = best_curve
    tau_out[ok] = best_tau
    return out, tau_out


def trial_measures(seg: np.ndarray, t_ms: np.ndarray, p112: dict, ti: int) -> pd.DataFrame:
    """seg：(n_trial, 2, T)，两导 EMG（0 = Right，1 = Left），t_ms 以脉冲为 0。ti = 目标肌下标。
    返回每个试验一行：主分析 / S1 / S2 的 MEP、预激活、噪声、非目标导联的校正后峰峰值（验证用）、选中的 τ。"""
    ea = p112["emg_artifact"]
    win = p112["mep_window_ms"]
    S = p112["sensitivity"]
    oi = 1 - ti
    fit_t, tau_t = fit_tail(seg[:, ti], t_ms, ea["fit_ms"], ea["t0_ms"], ea["tau_ms"])
    fit_o, _ = fit_tail(seg[:, oi], t_ms, ea["fit_ms"], ea["t0_ms"], ea["tau_ms"])
    rt, ro = seg[:, ti] - fit_t, seg[:, oi] - fit_o
    nz = p112["validation"]["noise_ms"]
    return pd.DataFrame({
        "mep_uv": ptp(rt, t_ms, win),                                        # 主分析：校正、15–55 ms
        "mep_uv_S1": ptp(seg[:, ti], t_ms, S["S1"]["window_ms"]),            # 不校正、20–40（= D1 / P110）
        "mep_uv_S2": ptp(rt, t_ms, S["S2"]["window_ms"]),                    # 校正、20–40
        "tau_ms": tau_t,
        "pre_pp_uv": ptp(seg[:, ti], t_ms, p112["qc"]["pre_window_ms"]),
        "noise_pp_uv": ptp(seg[:, ti], t_ms, nz),
        "other_corr_uv": ptp(ro, t_ms, win),                                 # 验证：非目标导联校正后
        "other_raw_uv": ptp(seg[:, oi], t_ms, win),                          # 对照：非目标导联不校正
        "other_noise_uv": ptp(seg[:, oi], t_ms, nz),
    })


def run_side(seg: np.ndarray, t_ms: np.ndarray, win=(20, 40)) -> tuple[int, float]:
    """与 P111 相同：两导在 20–40 ms 的峰峰值中位数较大的一导为目标肌。返回 (目标下标, 两侧比)。"""
    med = np.nanmedian(ptp(seg, t_ms, win), axis=0)
    ti = int(np.nanargmax(med))
    return ti, float(med[ti] / max(med[1 - ti], 1e-9))


def resolve_sides(runs: pd.DataFrame, min_ratio: float) -> pd.Series:
    """runs：每个 run 一行，列 session、run（整数）、ti_emg（EMG 判定的目标下标）、side_ratio。
    返回最终的目标下标（0 / 1），不明为 -1。规则（锁定）：两侧比 ≥ min_ratio 的 run 用自己的判定；
    < min_ratio 的 run：同一会话里两侧比 ≥ min_ratio 的 run 若全部符合同一个奇偶规律（奇数 → a、偶数 → b、a ≠ b），按它补判；否则不明。"""
    out = pd.Series(-1, index=runs.index, dtype=int)
    for _, g in runs.groupby("session"):
        sure = g[g.side_ratio >= min_ratio]
        out[sure.index] = sure.ti_emg.astype(int)
        rule = None
        if len(sure):
            odd = set(sure[sure.run % 2 == 1].ti_emg.astype(int))
            even = set(sure[sure.run % 2 == 0].ti_emg.astype(int))
            if len(odd) <= 1 and len(even) <= 1 and (odd or even):
                a = next(iter(odd)) if odd else 1 - next(iter(even))
                b = next(iter(even)) if even else 1 - a
                if a != b:
                    rule = (a, b)
        unsure = g[g.side_ratio < min_ratio]
        if rule is not None:
            out[unsure.index] = [rule[0] if r % 2 == 1 else rule[1] for r in unsure.run]
    return out


def bads_from_rest(x_uv: np.ndarray, sfreq: float, names: list[str], flat_uv: float, robust_z: float) -> tuple[list[str], dict]:
    """D1 的 detect_bads_rest（pvb/preprocess/badchan.py）的数组版：1–45 Hz（mne 默认 FIR，与 Raw.filter 相同）后各导联标准差；
    < flat_uv 或 log 标准差的稳健 z 分数绝对值 > robust_z → 坏导。"""
    import mne
    y = mne.filter.filter_data(np.asarray(x_uv, np.float64), sfreq, 1.0, 45.0, verbose="ERROR")
    sd = y.std(axis=1)
    lg = np.log(np.maximum(sd, 1e-6))
    mad = np.median(np.abs(lg - np.median(lg))) * 1.4826
    z = (lg - np.median(lg)) / (mad if mad > 0 else 1.0)
    bads = [c for c, s, zz in zip(names, sd, z) if s < flat_uv or abs(zz) > robust_z]
    return bads, {c: (round(float(s), 3), round(float(zz), 2)) for c, s, zz in zip(names, sd, z)}


def side_targets(df: pd.DataFrame, qc: dict, cols=("mep_uv", "mep_uv_S1", "mep_uv_S2")) -> pd.DataFrame:
    """一个被试一侧的全部试验（列 run、trial、valid 及 cols）：每个 MEP 变量算 mep_log / mep_resid / y_bin 与 MAD 剔除。
    与 D1 相同：只在有效试验上；block = run；去漂移窗口 qc["detrend_window"]。"""
    df = df.sort_values(["run", "trial"]).reset_index(drop=True)
    v = df["valid"].to_numpy(bool)
    blk = df["run"].to_numpy()
    mm = qc["mep_mad"]
    for c in cols:
        sfx = c.replace("mep_uv", "")
        y = np.full(len(df), np.nan)
        y[v] = np.log(np.maximum(df.loc[v, c].to_numpy(float), 1.0))
        med = np.full(len(df), np.nan)
        med[v] = block_running_median(y[v], blk[v], int(qc["detrend_window"]))
        r = y - med
        df[f"mep_log{sfx}"], df[f"mep_resid{sfx}"] = y, r
        bm = pd.Series(r[v]).groupby(blk[v]).median()
        df[f"y_bin{sfx}"] = np.where(v, (r > pd.Series(blk).map(bm).to_numpy()).astype(float), np.nan)
        rej = np.zeros(len(df), bool)
        for b in np.unique(blk[v]):
            i = np.where(v & (blk == b))[0]
            rej[i] = mad_outlier(r[i], mm["k"], mm["scale"])
        df[f"rej_mep_mad{sfx}"] = rej
    return df
