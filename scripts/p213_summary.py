#!/usr/bin/env python
"""P213 汇总与判据（docs/13 第 4 节，🔒 2026-12-05；探索性）。本地运行，几秒。

输入：scripts/p213_sim_eval.py 的运行目录（metrics.csv）；第 4.3 节另读真实数据的 P212 运行目录（metrics.csv）。
每个条件：患者中位；比较（题 B 主指标 + 逐刺激对内；双侧 Wilcoxon；本文件全部比较一起 BH-FDR）：
  B0+B4 − B0、B3+B4 − B3、B0+B2 − B0、B0+B4 − (B0+B2)、B0+B4 − (B0+B4pw)
判据（锁定原文见 docs/13 第 4 节）：
  PC-1  h = 0、低噪声：B0+B4 中位 ≥ O 中位 − 0.05，且 B0+B4 − B0 中位 ≥ 0.10、q < 0.05；先看 real，不满足依次看 x5、rest
  PC-2  h = 1：B3+B4 − B3 中位 < 0.02 或 q ≥ 0.05；每个（观测量, 噪声）内 B0+B4 − B0 中位随 h 单调不增（相邻回升 ≤ 0.01）
  4.3   （探索性，依赖 P212）真实的 (B0+B2 − B0, B3+B4 − B3) 中位落在模拟哪些条件的患者自助 95 % 区间内（只用 real 观测量）
  4.4   S1：B0+B4 − B0 比 h = 0 real 低噪声主条件下降 ≥ 0.05；S2：B0+B2 − B0 上升而 B0+B4 − B0 不升
用法：PRJ_OUT=… python scripts/p213_summary.py --run out/runs/P213_sim_d5/<…> [--p212 out/runs/P212_linresp_d5/20261204-0221_639b4f5]
输出：<run>/group.tsv、<run>/report.md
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
from pvb.stats import group  # noqa: E402

MAIN, SECOND = "spearman_amp_resp", "spearman_amp_within_pair"
COMPS = [("B0+B4", "B0"), ("B3+B4", "B3"), ("B0+B2", "B0"), ("B0+B4", "B0+B2"), ("B0+B4", "B0+B4pw")]


def boot_ci(v: np.ndarray, B: int = 1000, seed: int = 0) -> tuple[float, float]:
    v = v[np.isfinite(v)]
    rng = np.random.default_rng(seed)
    bs = np.median(rng.choice(v, (B, len(v)), replace=True), axis=1)
    return float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--p212", default="")
    a = ap.parse_args()
    d = Path(a.run)
    met = pd.read_csv(d / "metrics.csv")
    conds = pd.read_csv(d / "conds.tsv", sep="\t").set_index("cond")
    piv = met.pivot_table(index=["cond", "subject"], columns=["feature_set", "metric"], values="value", aggfunc="first")
    G, MED = [], []
    for c in conds.index:
        if c not in piv.index.get_level_values(0):
            continue
        P = piv.loc[c]
        MED.append(dict(cond=c, n=len(P), **{f"{fs}": float(P[(fs, MAIN)].median()) for fs, m in P.columns if m == MAIN}))
        for x, y in COMPS:
            for k in (MAIN, SECOND):
                if (x, k) in P and (y, k) in P:
                    G.append(dict(cond=c, compare=f"{x} − {y}", metric=k,
                                  **group.summarize((P[(x, k)] - P[(y, k)]).to_numpy(float), "two-sided")))
    G = pd.DataFrame(G)
    G["q"] = group.bh_fdr(G["p"].to_numpy(float))
    G = G.join(conds[["h", "amount", "noise", "sens"]], on="cond")
    G.to_csv(d / "group.tsv", sep="\t", index=False)
    MED = pd.DataFrame(MED).join(conds[["h", "amount", "noise", "sens"]], on="cond")

    def gv(c, comp, col="median", k=MAIN):
        r = G[(G["cond"] == c) & (G["compare"] == comp) & (G["metric"] == k)]
        return float(r[col].iat[0]) if len(r) else np.nan

    def mv(c, fs):
        r = MED[MED["cond"] == c]
        return float(r[fs].iat[0]) if len(r) and fs in r else np.nan

    L = [f"# P213 汇总（探索性，docs/13）", "", f"- 运行：{d.name}", "", "## 各条件的患者中位（题 B 主指标）", "",
         MED.round(3).to_string(index=False), ""]
    # PC-1
    L += ["## PC-1 协议可通过（h = 0、低噪声）", ""]
    pc1 = None
    for am in ["real", "x5", "rest"]:
        c = f"h0.00_{am}_low"
        b4, o, inc, q = mv(c, "B0+B4"), mv(c, "O"), gv(c, "B0+B4 − B0"), gv(c, "B0+B4 − B0", "q")
        ok = (b4 >= o - 0.05) and (inc >= 0.10) and (q < 0.05)
        L.append(f"- {am}：B0+B4 {b4:.3f}，O {o:.3f}（差 {o - b4:+.3f}）；B0+B4 − B0 {inc:+.3f}（q = {q:.2g}）→ {'满足' if ok else '不满足'}")
        if ok and pc1 is None:
            pc1 = am
    L.append("- **读法**：" + ("真实观测量下即满足 → 协议可通过" if pc1 == "real" else
                              f"只在 {pc1} 下满足 → 协议在真实观测量下偏紧（观测量是瓶颈）" if pc1 else
                              "长静息也不满足 → 管线或模拟有错，停下来查，不作解读"))
    L.append("")
    # PC-2
    L += ["## PC-2 协议能区分", ""]
    ok_all = True
    for am in ["real", "x5", "rest"]:
        for nz in ["low", "high"]:
            c1 = f"h1.00_{am}_{nz}"
            m1, q1 = gv(c1, "B3+B4 − B3"), gv(c1, "B3+B4 − B3", "q")
            a1 = (m1 < 0.02) or (q1 >= 0.05)
            seq = [gv(f"h{h:.2f}_{am}_{nz}", "B0+B4 − B0") for h in [0.0, 0.25, 0.5, 0.75, 1.0]]
            mono = all(seq[i + 1] <= seq[i] + 0.01 for i in range(4) if np.isfinite(seq[i]) and np.isfinite(seq[i + 1]))
            ok_all &= a1 and mono
            L.append(f"- {am} / {nz}：h = 1 时 B3+B4 − B3 {m1:+.3f}（q = {q1:.2g}）{'✓' if a1 else '✗'}；"
                     f"B0+B4 − B0 随 h：{' → '.join(f'{v:+.3f}' for v in seq)} {'单调 ✓' if mono else '不单调 ✗'}")
    L += [f"- **读法**：{'全部满足 → 协议能区分' if ok_all else '有不满足的组合（见上）'}", ""]
    # 4.4
    L += ["## 敏感性（第 4.4 节）", ""]
    base = "h0.00_real_low"
    if "S1_saturation" in conds.index:
        dd = gv("S1_saturation", "B0+B4 − B0") - gv(base, "B0+B4 − B0")
        L.append(f"- S1 饱和：B0+B4 − B0 相对主条件 {dd:+.3f} → {'下降 ≥ 0.05：刺激不在线性区列为 B4 的已知局限' if dd <= -0.05 else '下降 < 0.05'}")
    if "S2_volume" in conds.index:
        d2 = gv("S2_volume", "B0+B2 − B0") - gv(base, "B0+B2 − B0")
        d4 = gv("S2_volume", "B0+B4 − B0") - gv(base, "B0+B4 − B0")
        L.append(f"- S2 容积传导：B0+B2 − B0 {d2:+.3f}、B0+B4 − B0 {d4:+.3f} → "
                 f"{'支持“条件化能去掉容积传导”' if (d2 > 0 and d4 <= 0) else '不支持该说法'}")
    L.append("")
    # 4.3
    if a.p212:
        R = pd.read_csv(Path(a.p212) / "metrics.csv")
        R = R[(R.model == "base") & (R.metric == MAIN)].pivot_table(index="subject", columns="feature_set", values="value")
        x_r, y_r = (R["B0+B2"] - R["B0"]).to_numpy(float), (R["B3+B4"] - R["B3"]).to_numpy(float)
        xm, ym = float(np.nanmedian(x_r)), float(np.nanmedian(y_r))
        L += ["## 第 4.3 节：拿模拟读真实结果（**探索性；在这个模拟器的假设下**）", "",
              f"- 真实（P212，{len(R)} 人）：B0+B2 − B0 中位 {xm:+.3f}、B3+B4 − B3 中位 {ym:+.3f}", ""]
        hits = []
        for c in conds.index:
            sens = conds.loc[c, "sens"]                  # 主网格从 tsv 读回是 NaN（NaN 为真值，12-07 修正）
            if conds.loc[c, "amount"] != "real" or (pd.notna(sens) and str(sens)) or c not in piv.index.get_level_values(0):
                continue
            P = piv.loc[c]
            xs = (P[("B0+B2", MAIN)] - P[("B0", MAIN)]).to_numpy(float)
            ys = (P[("B3+B4", MAIN)] - P[("B3", MAIN)]).to_numpy(float)
            (xl, xh), (yl, yh) = boot_ci(xs), boot_ci(ys)
            inside = (xl <= xm <= xh) and (yl <= ym <= yh)
            hits.append(dict(cond=c, h=conds.loc[c, "h"], noise=conds.loc[c, "noise"], x_med=np.median(xs), x_ci=f"[{xl:.3f}, {xh:.3f}]",
                             y_med=np.median(ys), y_ci=f"[{yl:.3f}, {yh:.3f}]", compatible=inside))
        H = pd.DataFrame(hits)
        L += [H.round(3).to_string(index=False), "",
              f"- 与真实值相容的 h：{sorted(set(H[H.compatible].h)) if len(H) and H.compatible.any() else '无'}", ""]
    L += ["## 组水平（双侧 Wilcoxon；q = 本文件全部比较一起 BH-FDR）", "",
          G[["cond", "compare", "metric", "n", "median", "ci_lo", "ci_hi", "n_pos", "p", "q"]].round(4).to_string(index=False)]
    (d / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[: 60]))


if __name__ == "__main__":
    main()
