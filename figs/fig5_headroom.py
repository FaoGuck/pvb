"""F5：T2 的余量（题 B，Spearman ρ）。余量阶梯（P205b / P210 / P212）、方差分解（P211）、线性响应 B4（P212）、模拟正对照（P213）。

数据（本地 out/runs/，只读）：
  a  P210_structure_d5/20261203-0300_8f4bf7c/metrics.csv（ceiling、B0、B3、B3+S）+ P212_linresp_d5/20261204-0221_639b4f5/metrics.csv（B3+B4）；患者中位
  b  P211_variance_d5/20261203-2237_3deff7e/group.tsv（variant = main、bin = all；份额相对于去距离后的可重复残差方差）
  c  P212 metrics.csv 逐被试差：B0+B2 − B0、B0+B4 − B0、B3+B4 − B3；q 取 P212 group.tsv
  d  P213_sim_d5/20261205-1128_e9e3739/group.tsv（observation = real，低 / 高噪声，Δ 随隐藏通路比例 h）
  e  P213_diag_pc1/20261207-1011_nogit/pc1p.tsv（h = 0：B0、估计 B0+B4、理论 B0+B4、神谕 O）
用法：D:/miniconda/envs/sleep_staging/python.exe -X utf8 pvb/figs/fig5_headroom.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S  # noqa: E402

R = Path(__file__).resolve().parents[2] / "out" / "runs"
P210 = R / "P210_structure_d5/20261203-0300_8f4bf7c"
P211 = R / "P211_variance_d5/20261203-2237_3deff7e"
P212 = R / "P212_linresp_d5/20261204-0221_639b4f5"
P213 = R / "P213_sim_d5/20261205-1128_e9e3739"
PC1 = R / "P213_diag_pc1/20261207-1011_nogit/pc1p.tsv"
MET = "spearman_amp_resp"


def wide(path):
    m = pd.read_csv(path / "metrics.csv")
    m = m[m["metric"] == MET]
    m = m.assign(key=np.where(m["model"] == "ceiling", "ceiling", m["feature_set"]))
    return m.pivot_table(index="subject", columns="key", values="value")


def main():
    S.setup()
    rng = np.random.default_rng(2)
    fig = plt.figure(figsize=(S.W2, 4.7))
    gs = fig.add_gridspec(2, 1, hspace=0.75)
    g0 = gs[0].subgridspec(1, 2, width_ratios=[1.5, 1.0], wspace=0.55)
    g1 = gs[1].subgridspec(1, 3, width_ratios=[1.15, 1.1, 0.95], wspace=0.55)

    w210 = wide(P210)
    w212 = wide(P212)

    # ---- a：余量阶梯。条长 = 患者中位；括号里的增量 = 逐患者差的中位（与 docs/16 一致）
    ax = fig.add_subplot(g0[0])
    both = w210.join(w212[["B3+B4"]], how="left")
    steps = [("Distance (B0)", "B0", None, S.C["trivial"]),
             ("+ prior + connectivity (B3)", "B3", "B0", S.C["classical"]),
             ("+ structure, stim. params (P210)", "B3+S", "B3", S.C["trivial"]),
             ("+ linear response B4 (P212)", "B3+B4", "B3", S.C["linresp"]),
             ("Ceiling (split-half)", "ceiling", None, S.C["ceiling"])]
    y = np.arange(len(steps))[::-1]
    for (lab, key, ref, col), yy in zip(steps, y):
        v = both[key].median()
        if ref is None:
            ax.barh(yy, v, height=0.56, color=col)
            ax.text(v + 0.01, yy, f"{v:.3f}", va="center", fontsize=6)
        else:
            base = both[ref].median()
            inc = float((both[key] - both[ref]).median())
            ax.barh(yy, base, height=0.56, color=S.GRID)
            ax.barh(yy, max(v - base, 0.003), left=base, height=0.56, color=col)
            ax.text(max(v, base) + 0.01, yy, f"{v:.3f}  (Δ {inc:+.3f})", va="center", fontsize=6)
    head = float((both["ceiling"] - both["B3"]).median())
    b3 = both["B3"].median()
    ya = y[-1] + 0.5
    ax.annotate("", xy=(both["ceiling"].median(), ya), xytext=(b3, ya),
                arrowprops=dict(arrowstyle="<->", color=S.INK, lw=0.7, shrinkA=0, shrinkB=0))
    ax.text(both["ceiling"].median() + 0.015, ya, f"ceiling − B3 = {head:.2f}", va="center", fontsize=6)
    ax.set_yticks(y)
    ax.set_yticklabels([s[0] for s in steps], fontsize=6.2)
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("Spearman ρ, patient median (n = 73)", labelpad=1)
    ax.set_title("Headroom ladder, task B", loc="left")
    ax.xaxis.grid(True, color=S.GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    S.panel_label(ax, "a", x=-0.62)

    # ---- b：方差分解（P211）
    ax = fig.add_subplot(g0[1])
    g = pd.read_csv(P211 / "group.tsv", sep="\t")
    g = g[(g["variant"] == "main") & (g["bin"] == "all")].set_index("quantity")
    parts = [("share_pair", "Stimulation site"), ("share_run", "Run / session"), ("share_recv", "Recording site"),
             ("share_interaction", "Site × site\ninteraction")]
    yb = np.arange(len(parts))[::-1]
    for (k, lab), yy in zip(parts, yb):
        r = g.loc[k]
        col = S.C["ceiling"] if k == "share_interaction" else S.C["trivial"]
        ax.barh(yy, r["median"], height=0.56, color=col)
        ax.plot([r["ci_lo"], r["ci_hi"]], [yy, yy], color=S.INK, lw=0.8)
        ax.text(max(r["ci_hi"], r["median"]) + 0.02, yy, f"{r['median']:.2f}", va="center", fontsize=6)
    ax.set_yticks(yb)
    ax.set_yticklabels([p[1] for p in parts], fontsize=6.2)
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("Share of repeatable residual variance", labelpad=1)
    ax.set_title("Where the residual lives (P211)", loc="left")
    ax.xaxis.grid(True, color=S.GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    S.panel_label(ax, "b", x=-0.55)

    # ---- c：B4 逐被试
    ax = fig.add_subplot(g1[0])
    gq = pd.read_csv(P212 / "group.tsv", sep="\t")
    gq = gq[gq["metric"] == MET].set_index("compare")
    items = [("B0+B2", "B0", "B0 + conn.\n− B0", S.C["classical"], None),
             ("B0+B4", "B0", "B0 + B4\n− B0", S.C["linresp"], "B0+B4 − B0"),
             ("B3+B4", "B3", "B3 + B4\n− B3", S.C["linresp"], "B3+B4 − B3")]
    for k, (a, b, lab, col, key) in enumerate(items):
        d = (w212[a] - w212[b]).dropna()
        m = S.strip(ax, k, d, col, rng, size=4, alpha=0.6)
        txt = f"{m:+.3f}"
        if key is not None:
            q = gq.loc[key, "q"]
            txt += "\nq = " + f"{q:.0e}".replace("e-0", "e−").replace("e-", "e−")
        S.top_label(ax, k, txt)
    ax.axhline(0, color=S.INK2, lw=0.6, ls=(0, (2, 2)))
    ax.set_xticks(range(len(items)))
    ax.set_xticklabels([it[2] for it in items], fontsize=6)
    ax.set_xlim(-0.6, len(items) - 0.4)
    ax.set_ylim(-0.12, 0.42)
    ax.set_ylabel("Δ Spearman ρ (per patient)")
    ax.set_title("Linear response B4 (P212)", loc="left", pad=16)
    S.ygrid(ax)
    S.panel_label(ax, "c", x=-0.4, y=1.1)

    # ---- d：模拟，Δ 随 h
    ax = fig.add_subplot(g1[1])
    sg = pd.read_csv(P213 / "group.tsv", sep="\t")
    sg = sg[(sg["metric"] == MET) & (sg["amount"] == "real") & sg["sens"].isna()]
    for comp, col, mk in [("B0+B4 − B0", S.C["linresp"], "o"), ("B3+B4 − B3", S.C["linresp"], "s")]:
        for noise, ls, alpha in [("low", "-", 1.0), ("high", "--", 0.6)]:
            d = sg[(sg["compare"] == comp) & (sg["noise"] == noise)].sort_values("h")
            ax.plot(d["h"], d["median"], ls=ls, marker=mk, ms=2.8, lw=1.1, color=col, alpha=alpha, mec="white",
                    mew=0.3)
    ax.axhline(0, color=S.INK2, lw=0.6, ls=(0, (2, 2)))
    ax.text(1.02, sg[(sg["compare"] == "B0+B4 − B0") & (sg["noise"] == "low") & (sg["h"] == 1.0)]["median"].iloc[0],
            "B0+B4 − B0", fontsize=5.6, va="center", ha="left")
    ax.text(1.02, -0.012, "B3+B4 − B3", fontsize=5.6, va="center", ha="left")
    ax.plot([], [], color=S.INK2, ls="-", label="Low obs. noise")
    ax.plot([], [], color=S.INK2, ls="--", label="High obs. noise")
    ax.legend(frameon=False, loc="upper right", fontsize=5.6, handlelength=1.8, borderaxespad=0.1)
    ax.set_xlim(-0.05, 1.42)
    ax.spines["bottom"].set_bounds(0, 1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_ylim(-0.04, 0.36)
    ax.set_xlabel("Hidden-pathway fraction h", labelpad=1)
    ax.set_ylabel("Δ Spearman ρ (median, n = 20)")
    ax.set_title("Simulation: protocol detects\nlinear dynamics (P213)", loc="left")
    S.ygrid(ax)
    S.panel_label(ax, "d", x=-0.38, y=1.1)

    # ---- e：h = 0 时估计 B4、理论 B4、神谕
    ax = fig.add_subplot(g1[2])
    pc = pd.read_csv(PC1, sep="\t")
    r = pc[(pc["cond"] == "h0.00_real_low") & (pc["metric"] == MET)].iloc[0]
    bars = [("B0", r["B0"], S.C["trivial"]), ("Est.\nB0+B4", r["est"], S.C["linresp"]),
            ("Theory\nB0+B4", r["theory"], S.C["linresp"]), ("Oracle", r["O"], S.C["ceiling"])]
    for k, (lab, v, col) in enumerate(bars):
        ax.bar(k, v, width=0.62, color=col, alpha=0.55 if "Theory" in lab else 1.0,
               hatch="////" if "Theory" in lab else None, edgecolor="white", lw=0)
        ax.text(k, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=6)
    ax.set_xticks(range(len(bars)))
    ax.set_xticklabels([b[0] for b in bars], fontsize=5.8)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Spearman ρ (median, n = 20)")
    ax.set_title(f"Simulation, h = 0: reached\n{r['ratio']:.0%} of attainable gain", loc="left")
    S.ygrid(ax)
    S.panel_label(ax, "e", x=-0.42, y=1.1)

    S.save(fig, "F5_headroom")


if __name__ == "__main__":
    main()
