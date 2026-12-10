"""S2：T1 补充材料。P215-T1 表征内容、P120 层扫描全貌、P119b 的 D4 数据量曲线、P123 序列依赖。

数据（本地 out/summary/，只读）：
  a  p215t1_readout.csv（W4 嵌入 → 局部频带功率的 R²；被试中位，D1 + D4 合并；随机初始化模型名带 random_）
  b  p215t1_varpart.csv（W4；模型独有 / 共同 / 经典独有的 R²，被试中位）
  c  p120_fixed.csv（y_cont；每个模型 × 窗口 × 池化 × 层的“模型 − 经典”合并 Z，实心 = diff_q < 0.05）
  d  p119_curve.csv（D4，y_cont）
  e  p123_autocorr.csv（逐被试 MEP 自相关：yc = 去漂移目标、lnraw = 原始 ln MEP；被试中位）
用法：D:/miniconda/envs/sleep_staging/python.exe -X utf8 pvb/figs/figS2_t1_supplement.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S  # noqa: E402

SUM = Path(__file__).resolve().parents[2] / "out" / "summary"
MODELS = [("reve", "REVE", "o"), ("labram", "LaBraM", "s"), ("cbramod", "CBraMod", "^")]
BANDS = [("theta", "θ"), ("mu", "μ"), ("beta", "β"), ("gamma", "γ")]


def main():
    S.setup()
    fig = plt.figure(figsize=(S.W2, 4.9))
    gs = fig.add_gridspec(2, 1, hspace=0.7)
    g0 = gs[0].subgridspec(1, 3, width_ratios=[1.2, 1.0, 1.5], wspace=0.5)
    g1 = gs[1].subgridspec(1, 2, width_ratios=[1.0, 1.0], wspace=0.35)

    # ---- a：嵌入读出局部功率
    ax = fig.add_subplot(g0[0])
    ro = pd.read_csv(SUM / "p215t1_readout.csv")
    ro = ro[ro["window"] == "W4"]
    w = 0.13
    for j, (mk, name, mkr) in enumerate(MODELS):
        for pre, col, sgn in [(mk, S.C["model"], -1), (f"random_{mk}_s0", S.C["random"], 1)]:
            for b, (band, _) in enumerate(BANDS):
                v = ro[(ro["model"] == pre) & (ro["feature"] == f"loc_W4_{band}")]["r2"]
                x = b + (j - 1) * 2 * w + sgn * w / 2
                ax.plot(x, v.median(), marker=mkr, ms=3.0, color=col, mec="white", mew=0.3, ls="none")
    ax.axhline(0, color=S.INK2, lw=0.6, ls=(0, (2, 2)))
    ax.set_xticks(range(len(BANDS)))
    ax.set_xticklabels([f"{b[1]} power" for b in BANDS], fontsize=6)
    ax.set_ylabel("Readout R² (subject median)")
    ax.set_title("Embeddings encode local power", loc="left", fontsize=6.8)
    for mk, name, mkr in MODELS:
        ax.plot([], [], marker=mkr, color=S.INK2, ls="none", ms=3, label=name)
    ax.plot([], [], marker="o", color=S.C["model"], ls="none", ms=3, label="Pretrained")
    ax.plot([], [], marker="o", color=S.C["random"], ls="none", ms=3, label="Random init.")
    ax.legend(frameon=False, fontsize=5.2, ncol=2, loc="upper right", handletextpad=0.1, columnspacing=0.5,
              borderaxespad=0.0)
    ax.set_ylim(-0.25, 0.85)
    S.ygrid(ax)
    S.panel_label(ax, "a", x=-0.35)

    # ---- b：方差分解
    ax = fig.add_subplot(g0[1])
    vp = pd.read_csv(SUM / "p215t1_varpart.csv")
    vp = vp[vp["window"] == "W4"]
    parts = [("shared", "Shared", S.C["ceiling"]), ("unique_classical", "Classical unique", S.C["classical"]),
             ("unique_model", "Model unique", S.C["model"])]
    bw = 0.26
    for i, (mk, name, _) in enumerate(MODELS):
        d = vp[vp["model"] == mk]
        for k, (col, lab, c) in enumerate(parts):
            ax.bar(i + (k - 1) * bw, d[col].median() * 1000, width=bw * 0.92, color=c, label=lab if i == 0 else None)
    ax.axhline(0, color=S.INK2, lw=0.6)
    ax.set_xticks(range(len(MODELS)))
    ax.set_xticklabels([m[1] for m in MODELS], fontsize=6)
    ax.set_ylabel("MEP variance explained\n(R² × 10³, subject median)")
    ax.set_title("No model-unique variance", loc="left", fontsize=6.8)
    ax.legend(frameon=False, fontsize=5.4, loc="upper left", handlelength=1.0, borderaxespad=0.0)
    ax.set_ylim(-4.5, 10)
    S.ygrid(ax)
    S.panel_label(ax, "b", x=-0.42)

    # ---- c：P120 全部层 × 池化 × 窗口，合并 Z（模型 − 经典）
    ax = fig.add_subplot(g0[2])
    fx = pd.read_csv(SUM / "p120_fixed.csv")
    fx = fx[fx["target"] == "y_cont"]
    for mk, name, mkr in MODELS:
        for win, pool, ls in [("W1", "meanpool", ":"), ("W4", "meanpool", "-"), ("W4", "c4", "--")]:
            d = fx[(fx["model"] == mk) & (fx["window"] == win) & (fx["pool"] == pool)].sort_values("layer")
            depth = d["layer"] / d["layer"].max()
            ax.plot(depth, d["diff_Z"], ls=ls, lw=0.8, color=S.C["model"], alpha=0.7)
            sig = d["diff_q"] < 0.05
            ax.scatter(depth[sig], d["diff_Z"][sig], s=6, marker=mkr, color=S.C["model"], lw=0, zorder=3)
    ax.axhline(0, color=S.INK2, lw=0.6, ls=(0, (2, 2)))
    n_all = len(fx)
    n_below = int(((fx["diff_q"] < 0.05) & (fx["diff_Z"] < 0)).sum())
    n_above = int(((fx["diff_q"] < 0.05) & (fx["diff_Z"] > 0)).sum())
    ax.text(0.02, 0.97, f"{n_above}/{n_all} > classical, {n_below}/{n_all} < classical (q < 0.05)",
            transform=ax.transAxes, fontsize=5.8, va="top")
    ax.set_ylim(-5.0, 1.6)
    ax.set_xlabel("Relative layer depth", labelpad=1)
    ax.set_ylabel("Model − classical, pooled Z")
    ax.set_title("P120: every layer × pooling × window", loc="left", fontsize=6.8)
    ax.plot([], [], ls=":", color=S.C["model"], label="1 s, mean")
    ax.plot([], [], ls="-", color=S.C["model"], label="4 s, mean")
    ax.plot([], [], ls="--", color=S.C["model"], label="4 s, c4")
    ax.legend(frameon=False, fontsize=5.4, ncol=3, loc="lower center", handlelength=1.8, borderaxespad=0.1,
              columnspacing=0.8)
    S.ygrid(ax)
    S.panel_label(ax, "c", x=-0.2)

    # ---- d：D4 数据量曲线
    ax = fig.add_subplot(g1[0])
    cu = pd.read_csv(SUM / "p119_curve.csv")
    cu = cu[(cu["dataset"] == "d4") & (cu["target"] == "y_cont")]
    for pred, col, mk, lab in [("prev1", S.C["trivial"], "D", "Previous MEP"), ("classical_W4", S.C["classical"], "o",
                                                                              "Classical (4 s)")]:
        d = cu[cu["predictor"] == pred].sort_values("frac")
        ax.plot(d["frac"] * 100, d["median_gain"], marker=mk, ms=2.8, lw=1.2, color=col, mec="white", mew=0.3,
                label=lab)
    for mk, name, mkr in MODELS:
        d = cu[cu["predictor"] == f"{mk}_W4"].sort_values("frac")
        ax.plot(d["frac"] * 100, d["median_gain"], marker=mkr, ms=2.6, lw=1.0, color=S.C["model"], mec="white",
                mew=0.3, label=name)
    ax.axhline(0, color=S.INK2, lw=0.6, ls=(0, (2, 2)))
    ax.set_xticks([25, 50, 75, 100])
    ax.set_xlabel("Training data (%)", labelpad=1)
    ax.set_ylabel("Gain, D4 median (n = 12)")
    ax.set_title("Data-size curve, D4", loc="left", fontsize=6.8)
    ax.set_ylim(-0.03, 0.2)
    ax.legend(frameon=False, fontsize=5.4, ncol=2, loc="upper left", handlelength=1.4, borderaxespad=0.1,
              columnspacing=0.6)
    S.ygrid(ax)
    S.panel_label(ax, "d", x=-0.2)

    # ---- e：P123 自相关
    ax = fig.add_subplot(g1[1])
    ac = pd.read_csv(SUM / "p123_autocorr.csv")
    for ds, mk in [("d1", "o"), ("d4", "^")]:
        d = ac[ac["dataset"] == ds].groupby("lag")[["yc", "lnraw"]].median()
        ax.plot(d.index, d["lnraw"], marker=mk, ms=2.6, lw=1.0, color=S.C["trivial"], mec="white", mew=0.3,
                label=f"{ds.upper()} raw ln MEP")
        ax.plot(d.index, d["yc"], marker=mk, ms=2.6, lw=1.2, color=S.C["ceiling"], mec="white", mew=0.3,
                label=f"{ds.upper()} detrended target")
    ax.axhline(0, color=S.INK2, lw=0.6, ls=(0, (2, 2)))
    ax.set_xlabel("Lag (trials)", labelpad=1)
    ax.set_ylabel("Autocorrelation (subject median)")
    ax.set_title("Sequential dependence (P123)", loc="left", fontsize=6.8)
    ax.legend(frameon=False, fontsize=5.4, ncol=2, loc="upper right", handlelength=1.4, borderaxespad=0.1,
              columnspacing=0.6)
    ax.set_ylim(-0.1, 0.55)
    S.ygrid(ax)
    S.panel_label(ax, "e", x=-0.2)

    S.save(fig, "S2_t1_supplement")


if __name__ == "__main__":
    main()
