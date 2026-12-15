#!/usr/bin/env python
"""P206 次要指标的组水平汇总：逐刺激对内 Spearman（第二轮审阅 12-15 要求补报；探索性，本地几秒）。

指标定义（00 第 14 节 11-26 写死，pvb/t2/fm.within_pair_spearman）：每个刺激对内有 N1 的记录电极 ≥ 8 时，在该刺激对内
算预测与 log N1 幅度的 Spearman，再取该患者所有合格刺激对的中位数。数据 = P206 D 主运行的 metrics.csv（不重算预测）。
比较：(B0+M) − (B0+B2)，6 个预训练模型 + 6 个随机版本；双侧 Wilcoxon；BH-FDR 在 6 个预训练模型内（与正文主比较同族结构）；
患者中位数的自助 95 % CI（10 000 次，种子 0；中位数用排序实现，本机 np.median 会访问冲突）。
输出：$PRJ_OUT/summary/p206_within_pair.{csv,md}
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

RUN = "runs/P206_eval_d5/20261202-0921_4479dca"
PRE = ["brainbert", "popt", "mvpformer_s", "mvpformer_m", "chronos", "moment"]
NAME = {"brainbert": "BrainBERT", "popt": "PopT", "mvpformer_s": "MVPFormer-S", "mvpformer_m": "MVPFormer-M",
        "chronos": "Chronos", "moment": "MOMENT"}


def med(x) -> float:
    x = np.sort(np.asarray(x, float)); n = len(x)
    return float(x[n // 2]) if n % 2 else float(0.5 * (x[n // 2 - 1] + x[n // 2]))


def boot(v, B=10000, seed=0):
    v = np.asarray(v, float); v = v[np.isfinite(v)]; n = len(v)
    S = np.sort(v[np.random.default_rng(seed).integers(0, n, (B, n))], axis=1)
    bs = np.sort(S[:, n // 2] if n % 2 else 0.5 * (S[:, n // 2 - 1] + S[:, n // 2]))
    q = lambda a: float(bs[int(np.floor((B - 1) * a))] + (bs[min(int(np.floor((B - 1) * a)) + 1, B - 1)] - bs[int(np.floor((B - 1) * a))]) * ((B - 1) * a % 1))  # noqa: E731
    return med(v), q(0.025), q(0.975)


def bh(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p)
    q = np.empty(n); q[o] = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    return np.minimum(q, 1)


def main():
    out = Path(os.environ["PRJ_OUT"])
    m = pd.read_csv(out / RUN / "metrics.csv")
    w = m[m.metric == "spearman_amp_within_pair"]
    piv = w.pivot_table(index="subject", columns=["model", "feature_set"], values="value", aggfunc="first")
    npairs = w[(w.model == "baseline") & (w.feature_set == "B0")].groupby("subject").n_pairs.first().reindex(piv.index)
    ref = piv[("baseline", "B0+B2")]
    rows = []
    for mod in PRE + [p + "-rand" for p in PRE]:
        d = (piv[(mod, "B0+M")] - ref).to_numpy(float)
        ok = np.isfinite(d)
        md, lo, hi = boot(d[ok])
        rows.append(dict(model=mod, n=int(ok.sum()), median=md, ci_lo=lo, ci_hi=hi, n_neg=int((d[ok] < 0).sum()),
                         p=float(stats.wilcoxon(d[ok], alternative="two-sided").pvalue)))
    T = pd.DataFrame(rows)
    pre = T.model.isin(PRE)
    T.loc[pre, "q"] = bh(T.loc[pre, "p"])
    T.to_csv(out / "summary" / "p206_within_pair.csv", index=False)
    okp = ref.notna()
    L = ["# P206 逐刺激对内 Spearman 的组水平汇总（第二轮审阅补报；探索性）", "",
         f"- 数据：{RUN}/metrics.csv；刺激对内有 N1 的记录电极 ≥ 8 才算，患者值 = 合格刺激对的中位数",
         f"- 有效患者 {int(okp.sum())} / {len(ref)}；合格刺激对合计 {int(npairs[okp].sum())}，每名患者中位 {med(npairs[okp]):.0f}"
         f"（范围 {int(npairs[okp].min())}–{int(npairs[okp].max())}）",
         f"- 患者中位：上限 {med(piv[('ceiling', 'split_half')].dropna()):.3f}；B0 {med(piv[('baseline', 'B0')].dropna()):.3f}；"
         f"B0+B2 {med(ref.dropna()):.3f}；B3 {med(piv[('baseline', 'B3')].dropna()):.3f}", "",
         "| 模型 | n | (B0+M) − (B0+B2) 中位 [95 % CI] | 负 | p | q（6 个预训练内） |", "|---|---|---|---|---|---|"]
    for r in T.itertuples():
        L.append(f"| {r.model} | {r.n} | {r.median:+.3f} [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}] | {r.n_neg}/{r.n} | {r.p:.2g} | "
                 + (f"{r.q:.2g}" if np.isfinite(r.q) else "—") + " |")
    (out / "summary" / "p206_within_pair.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
