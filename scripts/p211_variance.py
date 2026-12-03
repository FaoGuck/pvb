#!/usr/bin/env python
"""P211：T2 余量的方差分解（docs/12 第 1 节，🔒 2026-12-03；探索性）。本地只读分析，几分钟。

每名患者（P205b 的 73 名可评估患者、有 N1 的单位 = P205b 的 preds.parquet 里的单位）：
  y_h = log(max(−winmin_h, 1))，h ∈ {odd, even}（P202 的奇 / 偶数次平均）；去距离 e_h = y_h − p_B0（P205b 的折外 B0 预测）
  S = cov(e_odd, e_even)：去掉距离后**可重复**的残差方差（试验噪声不进入）
  成分的估计全部用一半（h）、在另一半（h'）上量，再交换两半取平均（“刺激对”= (run_id, stim_pair)）：
    â(−r)  该刺激对其他记录电极的 e_h 均值（刺激侧：刺激点属性 + 刺激那一刻的状态）
    ĉ(−p)  同一 run 里其他刺激对的 e_h 刺激对均值的平均（运行：天数 / 时刻 / 状态；只在 ≥ 2 个 run 的患者上有意义）
    b̂(−p) 该记录电极对其他刺激对的 e_h 均值（记录侧）
    份额 = cov(x̂_h, e_h') / S（â、b̂ 是各自成分的“边际”份额）；加性合计 = 一半上双因素加性拟合（留一修正）与 e_h' 的协方差 / S；
    交互项 = 1 − 加性合计
    （实现说明 12-03：①锁定文本写“投影在 e_odd 上”——在构造估计量的同一半上量会把同一刺激对共享的试验噪声算进去，按第 1.2 节
     “一半估计、另一半上量”实现；②“对 [â, b̂] 最小二乘”有回归衰减，改为双因素加性拟合，估计的是同一个量。见 additive_loo）
  B3：q = p_B3 − p_B0（折外，不用被测刺激对的响应）；份额 cov(q, e_h') / S；在 â、b̂、加性之后：先把 q 对它们残差化再量协方差
  另报：Spearman–Brown 校正上限 √(2ρ / (1 + ρ))，ρ = 两半窗内最小值的 Spearman（= P205b 的上限）
  敏感性：①距离用全数据最小二乘（B0 的 [d, log d, 1/d]）去掉；②只用单位 ≥ 20 的刺激对；③逐刺激对内（每半先在刺激对内去中心）
用法：PRJ_OUT=… PRJ_DATA=… python scripts/p211_variance.py --p205b out/runs/P205b_amplitude_d5/20261127-0808_b0df3a4
输出：$PRJ_OUT/runs/P211_variance_d5/<时间>_<git7>/  subjects.tsv、group.tsv、report.md、DONE
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CODE = Path(os.environ.get("PRJ_CODE", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(CODE))

EXP_ID = "P211_variance_d5"
BINS = [(0, 20), (20, 40), (40, np.inf)]


def amp(w):
    return np.log(np.maximum(-np.asarray(w, float), 1.0))


def _cov(x, y):
    ok = np.isfinite(x) & np.isfinite(y)
    return float(np.cov(x[ok], y[ok])[0, 1]) if ok.sum() >= 5 else np.nan


def loo_group_mean(v: np.ndarray, key: np.ndarray) -> np.ndarray:
    """同组其他元素的均值（留一）；组里只有自己时为 NaN。"""
    s = pd.Series(v)
    g = s.groupby(key)
    tot, cnt = g.transform("sum").to_numpy(), g.transform("count").to_numpy()
    out = (tot - v) / (cnt - 1)
    out[cnt <= 1] = np.nan
    return out


def estimators(e: np.ndarray, pair: np.ndarray, chan: np.ndarray, run: np.ndarray) -> dict:
    """由一半的残差 e 构造三个留一估计量（各单位一个值）。"""
    a = loo_group_mean(e, pair)
    # b̂(−p)：同一记录电极、其他刺激对。同一 (电极, 刺激对) 只有一个单位，所以按电极留一即可
    b = loo_group_mean(e, chan)
    # ĉ(−p)：先得每个刺激对的均值，再在同一 run 里对其他刺激对求平均
    pm = pd.Series(e).groupby(pair).mean()
    pr = pd.Series(run).groupby(pair).first()
    t = pd.DataFrame({"m": pm, "run": pr})
    c_pair = pd.Series(loo_group_mean(t.m.to_numpy(), t.run.to_numpy()), index=t.index)
    c = c_pair.reindex(pair).to_numpy()
    return {"a": a, "b": b, "c": c}


def additive_loo(e: np.ndarray, pair: np.ndarray, chan: np.ndarray, h_max: float = 0.9, slope: np.ndarray | None = None) -> np.ndarray:
    """一半上的双因素加性拟合 μ + a_p + b_r（普通最小二乘，固定效应），再做**精确**留一：f_loo = (f − h·e) / (1 − h)，
    h = 帽子矩阵对角 x_i (XᵀX)⁺ x_iᵀ → 不把单位自己的交互项算进加性部分；h > h_max（几乎只由自己决定、没有外部信息）的单位记 NaN。
    （实现说明 12-03：①锁定文本写“e_even 对 [â, b̂] 最小二乘”，有回归衰减（模拟复现）→ 改双因素拟合，估计同一个量；
     ②第一版用 h ≈ 1/n_p + 1/n_r 的近似，在真实数据的稀疏设计（很多记录电极只出现在一两个刺激对里）下不准，
       表现为交互份额随刺激对大小变化（全部 0.744 vs 单位 ≥ 20 的刺激对 0.410）→ 改为精确杠杆值，并加稀疏设计的模拟测试）"""
    pi = pd.factorize(pair)[0]; ci = pd.factorize(chan)[0]
    N, P_, C_ = len(e), pi.max() + 1, ci.max() + 1
    X = np.zeros((N, P_ + C_))
    X[np.arange(N), pi] = 1.0; X[np.arange(N), P_ + ci] = 1.0      # 截距含在两组哑变量里（秩亏，用伪逆）
    if slope is not None:                              # 附加（未锁定）：每个刺激对自己的距离斜率 β_p · (log d − 该刺激对的均值)
        Z = np.zeros((N, P_))
        sc = slope - pd.Series(slope).groupby(pi).transform("mean").to_numpy()
        Z[np.arange(N), pi] = sc
        X = np.hstack([X, Z])
    G = np.linalg.pinv(X.T @ X)
    f = X @ (G @ (X.T @ e))
    h = np.einsum("ij,jk,ik->i", X, G, X)
    out = (f - h * e) / (1 - np.minimum(h, 0.999))
    out[h > h_max] = np.nan
    return out


def resid(q: np.ndarray, X: list[np.ndarray]) -> np.ndarray:
    """q 对 [1, X…] 最小二乘的残差（X 里有 NaN 的单位 → NaN）。用来量“在 X 之后 B3 还剩多少”，不对 y 做回归（避免衰减）。"""
    M = np.column_stack([np.ones_like(q)] + X)
    ok = np.isfinite(M).all(axis=1) & np.isfinite(q)
    out = np.full_like(q, np.nan)
    if ok.sum() >= len(X) + 5:
        beta, *_ = np.linalg.lstsq(M[ok], q[ok], rcond=None)
        out[ok] = q[ok] - M[ok] @ beta
    return out


def decompose(e_o: np.ndarray, e_e: np.ndarray, q: np.ndarray, pair, chan, run, n_runs: int, logd=None) -> dict:
    S = _cov(e_o, e_e)
    out = {"S": S}
    if not np.isfinite(S) or S <= 0:
        return out
    acc: dict[str, list] = {}
    for eh, ehp in ((e_o, e_e), (e_e, e_o)):
        E = estimators(eh, pair, chan, run)
        f = additive_loo(eh, pair, chan)
        r = {"share_pair": _cov(E["a"], ehp) / S, "share_recv": _cov(E["b"], ehp) / S,
             "share_run": _cov(E["c"], ehp) / S if n_runs >= 2 else np.nan,
             "share_additive": _cov(f, ehp) / S,
             "share_B3": _cov(q, ehp) / S,
             "B3_after_pair": _cov(resid(q, [E["a"]]), ehp) / S,
             "B3_after_recv": _cov(resid(q, [E["b"]]), ehp) / S,
             "B3_after_additive": _cov(resid(q, [f]), ehp) / S}
        if logd is not None:                           # 附加（未锁定，12-03 合理性检查后加）：加性 + 刺激对特有的距离斜率
            fs = additive_loo(eh, pair, chan, slope=logd)
            r["x_share_additive_slope"] = _cov(fs, ehp) / S
            r["x_B3_after_additive_slope"] = _cov(resid(q, [fs]), ehp) / S
        for k, v in r.items():
            acc.setdefault(k, []).append(v)
    out.update({k: float(np.nanmean(v)) if np.isfinite(v).any() else np.nan for k, v in acc.items()})
    out["share_interaction"] = 1 - out["share_additive"] if np.isfinite(out["share_additive"]) else np.nan
    return out


def b0_ols(d: np.ndarray, y: np.ndarray) -> np.ndarray:
    from pvb.t2.baselines import b0
    X = np.column_stack([np.ones(len(d)), b0(d)])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return X @ beta


def subject_rows(g: pd.DataFrame) -> list[dict]:
    pair = (g.run_id + "|" + g.stim_pair).to_numpy()
    chan, run = g.channel.to_numpy(), g.run_id.to_numpy()
    y_o, y_e, y = amp(g.winmin_odd_uv), amp(g.winmin_even_uv), g.amp_log.to_numpy(float)
    q = (g.p_B3 - g.p_B0).to_numpy(float)
    n_runs = g.run_id.nunique()
    base = dict(subject=g.subject.iat[0], n_units=len(g), n_pairs=len(set(pair)), n_runs=n_runs)
    rho = pd.Series(y_o).corr(pd.Series(y_e), method="spearman")
    base.update(ceiling_rho=rho, ceiling_sb=float(np.sqrt(2 * rho / (1 + rho))) if rho > 0 else np.nan)
    rows = []
    # 主分析：去掉折外 B0
    e_o, e_e = y_o - g.p_B0.to_numpy(float), y_e - g.p_B0.to_numpy(float)
    d = g.dist_mm.to_numpy(float)
    rows.append({**base, "variant": "main", "bin": "all",
                 **decompose(e_o, e_e, q, pair, chan, run, n_runs, logd=np.log(np.maximum(d, 1.0)))})
    for lo, hi in BINS:                                   # 按距离分段（每段内各自的 S）
        m = (d >= lo) & (d < hi)
        if m.sum() >= 30:
            rows.append({**base, "variant": "main", "bin": f"{lo}-{hi if np.isfinite(hi) else 'inf'}",
                         **decompose(e_o[m], e_e[m], q[m], pair[m], chan[m], run[m], n_runs)})
    # 敏感性①：全数据最小二乘去距离
    f = b0_ols(d, y)
    rows.append({**base, "variant": "S1_ols_distance", "bin": "all", **decompose(y_o - f, y_e - f, q, pair, chan, run, n_runs)})
    # 敏感性②：只用单位 ≥ 20 的刺激对
    cnt = pd.Series(pair).map(pd.Series(pair).value_counts()).to_numpy()
    m = cnt >= 20
    if m.sum() >= 30:
        rows.append({**base, "variant": "S2_pairs_ge20", "bin": "all",
                     **decompose(e_o[m], e_e[m], q[m], pair[m], chan[m], run[m], n_runs)})
    # 敏感性③：逐刺激对内（每半在刺激对内去中心 = 去掉刺激侧）
    cen = lambda v: v - pd.Series(v).groupby(pair).transform("mean").to_numpy()  # noqa: E731
    rows.append({**base, "variant": "S3_within_pair", "bin": "all",
                 **decompose(cen(e_o), cen(e_e), cen(q), pair, chan, run, n_runs)})
    return rows


def boot_median(v: np.ndarray, B: int = 10000, seed: int = 0) -> tuple[float, float, float]:
    v = v[np.isfinite(v)]
    if len(v) < 3:
        return (np.nan,) * 3
    rng = np.random.default_rng(seed)
    bs = np.median(v[rng.integers(0, len(v), (B, len(v)))], axis=1)
    return float(np.median(v)), float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))


SHARES = ["share_pair", "share_run", "share_recv", "share_additive", "share_interaction", "share_B3",
          "B3_after_pair", "B3_after_recv", "B3_after_additive",
          "x_share_additive_slope", "x_B3_after_additive_slope"]    # x_ = 附加（未锁定）


def word(x):
    return "—" if not np.isfinite(x) else ("主要" if x >= 0.5 else "部分" if x >= 0.25 else "次要")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p205b", required=True, help="P205b 运行目录（含 preds.parquet）")
    ap.add_argument("--labels", default="", help="默认 $PRJ_DATA/t2/d5/ccep_labels")
    a = ap.parse_args()
    from pvb.probing import runs
    out = Path(os.environ["PRJ_OUT"])
    p5 = Path(a.p205b) if Path(a.p205b).is_absolute() else out.parent / a.p205b
    lab_dir = Path(a.labels) if a.labels else Path(os.environ["PRJ_DATA"]) / "t2" / "d5" / "ccep_labels"
    d = runs.new_run_dir(out, EXP_ID)
    runs.write_snapshot(d, {"_args": vars(a), "p205b": str(p5)})
    log = runs.Log(d)
    P = pd.read_parquet(p5 / "preds.parquet")
    key = ["subject", "run_id", "stim_pair", "channel"]
    rows = []
    for sub, g in P.groupby("subject"):
        L = pd.read_parquet(lab_dir / f"{sub}_labels.parquet", columns=key + ["winmin_odd_uv", "winmin_even_uv"])
        assert not L.duplicated(key).any(), f"{sub} 标签表里同一单位出现两次"
        m = g.merge(L, on=key, how="left", validate="one_to_one")
        assert m.winmin_odd_uv.notna().all() and m.winmin_even_uv.notna().all(), f"{sub} 有单位没对上两半"
        sr = subject_rows(m)
        rows += sr
        r0 = sr[0]                                       # 主分析、全部距离
        log(f"OK  {sub}  单位 {len(m)}  刺激对 {m.stim_pair.nunique()}  run {m.run_id.nunique()}  "
            f"S {r0.get('S', np.nan):.3f}  刺激侧 {r0.get('share_pair', np.nan):.2f}  记录侧 {r0.get('share_recv', np.nan):.2f}  "
            f"交互 {r0.get('share_interaction', np.nan):.2f}  B3 {r0.get('share_B3', np.nan):.2f}")
    T = pd.DataFrame(rows)
    T.to_csv(d / "subjects.tsv", sep="\t", index=False)
    G = []
    for (var, b), h in T.groupby(["variant", "bin"], sort=False):
        for k in SHARES + ["S"]:
            md, lo, hi = boot_median(h[k].to_numpy(float))
            G.append(dict(variant=var, bin=b, quantity=k, n=int(np.isfinite(h[k]).sum()), median=md, ci_lo=lo, ci_hi=hi))
    G = pd.DataFrame(G)
    G.to_csv(d / "group.tsv", sep="\t", index=False)
    main_ = G[(G.variant == "main") & (G.bin == "all")].set_index("quantity")
    ce = T[(T.variant == "main") & (T.bin == "all")]
    L = ["# P211 余量的方差分解（探索性，docs/12 第 1 节 🔒）", "", f"- P205b：{p5.name}；患者 {ce.subject.nunique()} 名", "",
         "## 主分析（份额都相对于去距离后的可重复残差方差 S；患者中位数 [自助 95 % CI]）", "",
         "| 量 | 中位 | 95 % CI | 读法 |", "|---|---|---|---|"]
    for k in SHARES:
        if k in main_.index:
            r = main_.loc[k]
            L.append(f"| {k} | {r['median']:.3f} | [{r.ci_lo:.3f}, {r.ci_hi:.3f}] | {word(r['median']) if k.startswith('share') else ''} |")
    L += ["", f"- 运行份额只在 ≥ 2 个 run 的患者上算（n = {int(main_.loc['share_run', 'n'])}）；≥ 0.25 → 写进局限（第 1.4 节）",
          f"- 上限：两半 Spearman 中位 {ce.ceiling_rho.median():.3f}；Spearman–Brown 校正后 {ce.ceiling_sb.median():.3f}", "",
          "## 全部（含距离分段与敏感性）", "", G.round(4).to_string(index=False)]
    (d / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[:20]))
    log(f"SUMMARY exp={EXP_ID} subjects={ce.subject.nunique()} rows={len(T)}")
    runs.mark_done(d)


if __name__ == "__main__":
    main()
