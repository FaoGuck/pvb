"""P210：T2 可达上限诊断的结构 / 刺激参数预测器（docs/10，🔒 2026-12-03；探索性）。

都走 baselines.cv_predict 的 extra 接口：extra(units, allowed) → {块名: (n, d)}，allowed = 可用折的刺激对集合。
  S1  log 电流（该刺激对的 current_ma）
  S2  患者内结构先验：可用折里其他刺激对 q 的单位 (q, r′) 的响应，按 MNI 空间核加权平均
        权重 = Ks(p, q) · Kr(r, r′)，Ks = exp(−‖c_p − c_q‖² / 2σ²)（c = 刺激对两电极的中点），Kr = exp(−‖x_r − x_r′‖² / 2σ²)
        → 分子 = Ks @ (Y ⊙ M) @ Krᵀ、分母 = Ks @ M @ Krᵀ（Y = 刺激对 × 电极的响应图，M = 可用掩码）；
        另加“同一记录电极”版本（只用 Ks、r′ = r）。量 = N1 出现率、log 幅度；σ ∈ SIGMAS。共 2 × 3 × 2 = 12 列
  S3  人群先验：其他患者的 (刺激对, 电极) 响应图，同样的核（MNI 坐标），目标在各患者内 z 分数；与折无关（每名患者算一次）。
        量 = N1 出现率、z(log 幅度)；σ ∈ SIGMAS。共 6 列
防泄漏：S2 只用 allowed 刺激对（与 B1 同一规则；allowed 不含测试折与当前训练折）；S3 只用其他患者。
不用 base_sd_uv（它来自留出刺激对自己的试验）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SIGMAS = (5.0, 10.0, 20.0)


def log_amp(winmin_uv) -> np.ndarray:
    return np.log(np.maximum(-np.asarray(winmin_uv, float), 1.0))


def pair_mid(pair: str, xyz: dict) -> np.ndarray:
    e = pair.split("-")
    p = [xyz.get(x) for x in e]
    p = [v for v in p if v is not None]
    return np.mean(p, axis=0) if len(p) == 2 else np.full(3, np.nan)


def _kern(A: np.ndarray, B: np.ndarray, s: float) -> np.ndarray:
    d2 = ((A[:, None, :] - B[None, :, :]) ** 2).sum(axis=2)
    K = np.exp(-d2 / (2 * s * s))
    K[~np.isfinite(K)] = 0.0
    return K


class ResponseMap:
    """一名患者的 (刺激对 × 电极) 响应图：rate（N1 有无）、amp（log 幅度或其 z 分数）、mask（该单位在评估集里）。"""

    def __init__(self, src: pd.DataFrame, xyz: dict, zscore: bool = False):
        self.pairs = sorted(src.stim_pair.unique())
        self.chans = sorted(src.channel.unique())
        pi = {p: i for i, p in enumerate(self.pairs)}
        ci = {c: i for i, c in enumerate(self.chans)}
        n_p, n_c = len(self.pairs), len(self.chans)
        self.rate = np.zeros((n_p, n_c)); self.amp = np.zeros((n_p, n_c)); self.mask = np.zeros((n_p, n_c))
        a = log_amp(src.winmin_uv)
        if zscore:
            sd = a.std()
            a = (a - a.mean()) / (sd if sd > 0 else 1.0)
        ip = src.stim_pair.map(pi).to_numpy(); ic = src.channel.map(ci).to_numpy()
        self.rate[ip, ic] = src.n1_detected.to_numpy(float)
        self.amp[ip, ic] = a
        self.mask[ip, ic] = 1.0
        self.pmid = np.array([pair_mid(p, xyz) for p in self.pairs])
        self.cxyz = np.array([xyz.get(c, (np.nan,) * 3) for c in self.chans], float)


def _interp(target_pmid, target_cxyz, rm: ResponseMap, pair_mask: np.ndarray, same_receiver_idx=None):
    """→ {(量, σ, 版本): (n_tp, n_tc) 数组}。pair_mask：rm.pairs 中可用的（布尔）。same_receiver_idx：目标电极在 rm.chans 里的下标（−1 = 没有）。"""
    out = {}
    M = rm.mask * pair_mask[:, None]
    for s in SIGMAS:
        Ks = _kern(target_pmid, rm.pmid, s)                      # (n_tp, n_q)
        Kr = _kern(target_cxyz, rm.cxyz, s)                      # (n_tc, n_r')
        D = Ks @ M @ Kr.T
        for q, Y in (("rate", rm.rate), ("amp", rm.amp)):
            N = Ks @ (Y * M) @ Kr.T
            with np.errstate(all="ignore"):
                out[(q, s, "map")] = np.where(D > 1e-12, N / D, np.nan)
            if same_receiver_idx is not None:
                Ds = Ks @ M                                      # (n_tp, n_r')
                Ns = Ks @ (Y * M)
                v = np.full((len(target_pmid), len(same_receiver_idx)), np.nan)
                ok = same_receiver_idx >= 0
                with np.errstate(all="ignore"):
                    v[:, ok] = np.where(Ds[:, same_receiver_idx[ok]] > 1e-12,
                                        Ns[:, same_receiver_idx[ok]] / Ds[:, same_receiver_idx[ok]], np.nan)
                out[(q, s, "same_r")] = v
    return out


class StructurePrior:
    """一名患者的 S1 / S2 / S3。source = 该患者全部评估单位（P205 的 u，B1 的标签来源）；others = {患者: ResponseMap(z 分数)}。"""

    def __init__(self, source: pd.DataFrame, xyz: dict, others: dict | None = None):
        self.src = source
        self.xyz = xyz
        self.rm = ResponseMap(source, xyz)
        self.cur = source.groupby("stim_pair").current_ma.first() if "current_ma" in source else pd.Series(dtype=float)
        self.others = others or {}
        self._s3: pd.DataFrame | None = None

    def _s3_table(self) -> pd.DataFrame:
        """S3 与折无关：对本患者所有 (刺激对, 电极) 算一次，缓存。"""
        if self._s3 is None:
            tp, tc = self.rm.pmid, self.rm.cxyz
            num, den = {}, {}                                    # 全部其他患者的分子、分母先合起来再除（等价于一张合并的大图）
            for o, rm in self.others.items():
                for s in SIGMAS:
                    Ks = _kern(tp, rm.pmid, s); Kr = _kern(tc, rm.cxyz, s)
                    D = Ks @ rm.mask @ Kr.T
                    den[s] = den.get(s, 0) + D
                    for q, Y in (("rate", rm.rate), ("amp", rm.amp)):
                        num[(q, s)] = num.get((q, s), 0) + Ks @ (Y * rm.mask) @ Kr.T
            cols = {}
            for (q, s), N in num.items():
                with np.errstate(all="ignore"):
                    cols[f"S3_{q}_{int(s)}"] = np.where(den[s] > 1e-12, N / den[s], np.nan).ravel()
            idx = pd.MultiIndex.from_product([self.rm.pairs, self.rm.chans], names=["stim_pair", "channel"])
            self._s3 = pd.DataFrame(cols, index=idx)
        return self._s3

    def blocks(self, units: pd.DataFrame, allowed: set, which=("S1", "S2", "S3")) -> dict:
        n = len(units)
        out = {}
        if "S1" in which:
            c = units.stim_pair.map(self.cur).to_numpy(float)
            out["S1"] = np.log(np.where(c > 0, c, np.nan))[:, None]
        if "S2" in which:
            tp = sorted(units.stim_pair.unique()); tc = sorted(units.channel.unique())
            tpi = {p: i for i, p in enumerate(tp)}; tci = {c: i for i, c in enumerate(tc)}
            pm = np.array([pair_mid(p, self.xyz) for p in tp])
            cx = np.array([self.xyz.get(c, (np.nan,) * 3) for c in tc], float)
            ci_src = {c: i for i, c in enumerate(self.rm.chans)}
            same = np.array([ci_src.get(c, -1) for c in tc])
            pmask = np.array([p in allowed for p in self.rm.pairs])
            parts = _interp(pm, cx, self.rm, pmask, same)
            ip = units.stim_pair.map(tpi).to_numpy(); ic = units.channel.map(tci).to_numpy()
            out["S2"] = np.stack([parts[k][ip, ic] for k in sorted(parts, key=str)], axis=1)
        if "S3" in which:
            T = self._s3_table()
            key = pd.MultiIndex.from_arrays([units.stim_pair.to_numpy(), units.channel.to_numpy()])
            out["S3"] = T.reindex(key).to_numpy(float) if len(T.columns) else np.zeros((n, 0))
        return out
