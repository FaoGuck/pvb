"""P212 线性响应基线 B4（docs/12 第 2 节，🔒 2026-12-03；探索性）。

理论：平稳线性随机系统 dx = A x dt + 噪声，在通道 j 注入脉冲后的响应 R(τ) e_j = e^{Aτ} e_j，而自发活动的滞后协方差
C(τ) = e^{Aτ} C(0) → **R(τ) = C(τ) C(0)⁻¹**（涨落–耗散 / 线性响应关系）。与 B2 的区别：多元（条件化掉其他通道）、有方向、有滞后。

一、累加（与 P204 / B2 同一套观测段、屏蔽、降采样：observation.segment_table / segment_valid、cfg_obs["sfreq"]）
  每段：有效通道 → 去均值 → S0 += X Xᵀ、S_τ += X[:, τ:] X[:, :−τ]ᵀ（x(t + τ) x(t)ᵀ），按 owner 累加；
  另记每对通道的样本数 nsamp（两个通道都有效的段的样本数之和）与段数 nseg（滞后 τ 的有效样本数 = nsamp − τ · nseg）。
二、预测某个单位（刺激对 p = (e1, e2)、记录电极 r）时：只对**可用折**的 owner 求和（与 B2 同一条防泄漏规则）→ C(0)、C(τ)。
  条件化集合 = 可用段覆盖率 ≥ 50 % 的通道 ∪ {e1, e2} ∪ 该刺激对的全部记录电极（锁定原文：“r、e1、e2 必须在内”）；
  集合里与必含通道从未同时有效的通道去掉（成对样本数为 0 无法估计协方差）。
  C(0) 正则：特征值分解，负特征值截到 0，再加 λ · mean(特征值)（“收缩 λ · tr(C₀)/n · I”；截负值是因为成对估计不保证半正定）。
  特征（4 个 τ × 3 个 λ × 3 = 36 维）：|R_{r,e1}|、|R_{r,e2}|、|R_{r,e1} − R_{r,e2}|（双极刺激，两个触点极性相反）
  对照 B4pw（两两、不条件化，12 维）：|C(τ)_{r,e} / √(C(0)_{rr} C(0)_{ee})|，e = e1、e2，及两者之差的绝对值
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import resample_poly

from pvb.t2 import observation as obs

LAGS_MS = (10, 20, 30, 50)
LAMBDAS = (0.01, 0.1, 1.0)
COVERAGE_MIN = 0.5


def lag_samples(sf: float, lags_ms=LAGS_MS) -> list[int]:
    return [int(round(ms * sf / 1000.0)) for ms in lags_ms]


def segment_lagcov(x: np.ndarray, lags: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """x (n_v, T)，已去均值。返回 S0 (n_v, n_v)、S (L, n_v, n_v)，S[l] = Σ_t x(t + τ_l) x(t)ᵀ。"""
    S0 = x @ x.T
    S = np.stack([x[:, t:] @ x[:, : x.shape[1] - t].T for t in lags])
    return S0, S


def owner_lag_accumulators(reader, chans: list[str], picks: list[int], segs: pd.DataFrame, sfreq: float,
                           cfg_obs: dict, lags_ms=LAGS_MS) -> dict:
    """与 observation.owner_accumulators 同一套段与屏蔽；reader 需有 segments(picks, starts, n_samp)。"""
    owners = sorted(segs.owner_pair.unique())
    oi = {o: i for i, o in enumerate(owners)}
    n_ch, L = len(chans), len(lags_ms)
    up, down = int(cfg_obs["sfreq"]), int(round(sfreq))
    gcd = np.gcd(up, down)
    lags = lag_samples(up, lags_ms)
    S0 = np.zeros((len(owners), n_ch, n_ch)); S = np.zeros((len(owners), L, n_ch, n_ch))
    nsamp = np.zeros((len(owners), n_ch, n_ch), np.int64); nseg = np.zeros((len(owners), n_ch, n_ch), np.int32)
    n_seg_owner = np.zeros(len(owners), np.int32)
    ci = {c: i for i, c in enumerate(chans)}
    for r in segs.itertuples(index=False):
        x = reader.segments(picks, np.array([r.start]), r.stop - r.start)[0].astype(np.float64)
        valid = obs.segment_valid(x, r.owner_pair, r.next_pair, ci, cfg_obs)
        if valid.sum() < 2:
            continue
        xv = np.nan_to_num(x[valid])
        if up != down:
            xv = resample_poly(xv, up // gcd, down // gcd, axis=1)
        if xv.shape[1] <= max(lags):
            continue
        xv = xv - xv.mean(axis=1, keepdims=True)
        s0, s = segment_lagcov(xv, lags)
        idx = np.where(valid)[0]
        o = oi[r.owner_pair]
        blk = np.ix_(idx, idx)
        S0[o][blk] += s0
        S[o][:, idx[:, None], idx[None, :]] += s
        nsamp[o][blk] += xv.shape[1]
        nseg[o][blk] += 1
        n_seg_owner[o] += 1
    return dict(owners=np.array(owners), channels=np.array(chans), lags_ms=np.array(lags_ms), lags=np.array(lags),
                sfreq=np.array(float(up)), S0=S0.astype(np.float32), S=S.astype(np.float32), nsamp=nsamp, nseg=nseg,
                n_segments=n_seg_owner)


class LagPool:
    """一名患者各 run 的滞后协方差累加量，合到患者级通道表上；按“可用 owner 集合”求协方差（与 baselines.ObsPool 同一写法）。"""

    def __init__(self, accs: list[dict]):
        self.chans = sorted({c for a in accs for c in a["channels"]})
        self.ci = {c: i for i, c in enumerate(self.chans)}
        self.owners = sorted({o for a in accs for o in a["owners"]})
        oi = {o: i for i, o in enumerate(self.owners)}
        self.lags = [int(v) for v in accs[0]["lags"]]
        n, L, O = len(self.chans), len(self.lags), len(self.owners)
        self.S0 = np.zeros((O, n, n)); self.S = np.zeros((O, L, n, n))
        self.nsamp = np.zeros((O, n, n)); self.nseg = np.zeros((O, n, n)); self.nso = np.zeros(O)
        for a in accs:
            assert [int(v) for v in a["lags"]] == self.lags, "各 run 的滞后不一致"
            idx = np.array([self.ci[c] for c in a["channels"]])
            blk = np.ix_(idx, idx)
            for k, o in enumerate(a["owners"]):
                j = oi[o]
                self.S0[j][blk] += a["S0"][k]
                self.S[j][:, idx[:, None], idx[None, :]] += a["S"][k]
                self.nsamp[j][blk] += a["nsamp"][k]
                self.nseg[j][blk] += a["nseg"][k]
                self.nso[j] += a["n_segments"][k]
        self._cache: dict = {}

    def cov(self, owner_mask: np.ndarray):
        """→ (C0 (n, n), C (L, n, n), 覆盖率 (n,))；从未同时有效的通道对为 NaN。"""
        key = owner_mask.tobytes()
        if key not in self._cache:
            ns = self.nsamp[owner_mask].sum(0); ng = self.nseg[owner_mask].sum(0)
            with np.errstate(all="ignore"):
                C0 = np.where(ns > 0, self.S0[owner_mask].sum(0) / ns, np.nan)
                C = np.stack([np.where(ns - t * ng > 0, self.S[owner_mask][:, l].sum(0) / (ns - t * ng), np.nan)
                              for l, t in enumerate(self.lags)])
            tot = self.nso[owner_mask].sum()
            cover = np.diag(ng) / tot if tot > 0 else np.zeros(len(self.chans))
            self._cache = {key: (C0, C, cover)}            # 只留最近一个（cv_predict 按“外层折 × 内层”依次调用）
        return self._cache[key]

    def blocks(self, units: pd.DataFrame, allowed: set) -> dict:
        """extra 接口：{"B4": (n, 36), "B4pw": (n, 12)}；记录电极或刺激电极不在集合里的单位为 NaN（预测头用训练集中位数填补）。"""
        from pvb.t2 import io_d5
        om = np.array([o in allowed for o in self.owners])
        n_u, L = len(units), len(self.lags)
        B4 = np.full((n_u, L * len(LAMBDAS) * 3), np.nan)
        PW = np.full((n_u, L * 3), np.nan)
        if not om.any():
            return {"B4": B4, "B4pw": PW}
        C0, C, cover = self.cov(om)
        diag_ok = np.isfinite(np.diag(C0)) & (np.diag(C0) > 0)
        base = np.where((cover >= COVERAGE_MIN) & diag_ok)[0]
        ci = self.ci
        chan_idx = np.array([ci.get(c, -1) for c in units.channel])
        pair_arr = units.stim_pair.to_numpy()
        for pair in pd.unique(pair_arr):
            e = [ci.get(x, -1) for x in io_d5.pair_electrodes(pair)][:2]
            if len(e) < 2 or min(e) < 0 or not diag_ok[e].all():
                continue
            gi = np.where(pair_arr == pair)[0]
            rr = chan_idx[gi]
            need = sorted(set(e) | {int(r) for r in rr if r >= 0 and diag_ok[r]})
            st = sorted(set(base.tolist()) | set(need))
            # 非必含通道：与任一必含通道从未同时有效（协方差 NaN）就去掉
            nd = np.array(need)
            st = [i for i in st if i in need or np.isfinite(C0[i, nd]).all()]
            sub = C0[np.ix_(st, st)]
            if not np.isfinite(sub).all():                 # 必含通道彼此从未同时有效：这个刺激对不给 B4
                continue
            pos = {i: k for k, i in enumerate(st)}
            w, V = np.linalg.eigh(0.5 * (sub + sub.T))
            w = np.maximum(w, 0.0)
            mw = float(w.mean()) if w.mean() > 0 else 1.0
            pe = [pos[e[0]], pos[e[1]]]
            inv_e = [V @ ((V[pe, :] / (w + lam * mw)).T) for lam in LAMBDAS]     # 每个 λ：C0reg⁻¹ 的两列 (m, 2)
            okr = np.array([r >= 0 and r in pos for r in rr])
            if not okr.any():
                continue
            gr, rk = gi[okr], rr[okr]
            f4, pw = [], []
            for l in range(L):
                Cr = np.nan_to_num(C[l][np.ix_(rk, st)])   # C(τ)_{r, ·}（成对样本为 0 的项按 0）
                for k in range(len(LAMBDAS)):
                    R = Cr @ inv_e[k]                     # (n_r, 2)：R_{r,e1}、R_{r,e2}
                    f4 += [np.abs(R[:, 0]), np.abs(R[:, 1]), np.abs(R[:, 0] - R[:, 1])]
                v = np.stack([C[l][rk, x] / np.sqrt(C0[rk, rk] * C0[x, x]) for x in e], axis=1)
                pw += [np.abs(v[:, 0]), np.abs(v[:, 1]), np.abs(v[:, 0] - v[:, 1])]
            B4[gr] = np.stack(f4, axis=1)
            PW[gr] = np.stack(pw, axis=1)
        return {"B4": B4, "B4pw": PW}
