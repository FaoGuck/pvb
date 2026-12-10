"""F6：T1 方法学陷阱与敏感性（探索性）。置换负偏置、“当 0 用”的后果、窗口混杂、P117 敏感性。

数据（本地 out/summary/，只读）：
  a  f7_t1_nullmean.csv（y_cont；每被试对全部预测器的置换零分布均值、每 block 试验数 tpb）
  b  f7_t1_methods.csv（part = 2b，y_cont；q_raw = 相对 0，q_gain = 相对置换均值）
  c  f7_t1_methods.csv（part = 1a；模型 W4 显著的被试中，经典 W1 / W4 不显著的人数）
  d  p117_compare.csv（y_cont；main / nd / ql / qt 四种目标 / 质控定义下的合并 Z 与 q）
用法：D:/miniconda/envs/sleep_staging/python.exe -X utf8 pvb/figs/fig6_methods.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S  # noqa: E402

SUM = Path(__file__).resolve().parents[2] / "out" / "summary"


def cat_color(label: str) -> str:
    if label.startswith("random"):
        return S.C["random"]
    if label.startswith("classical"):
        return S.C["classical"]
    if label.startswith("prev"):
        return S.C["trivial"]
    return S.C["model"]


NICE = {"classical_W1": "Classical 1 s", "classical_W4": "Classical 4 s", "reve_W1": "REVE 1 s", "reve_W4": "REVE 4 s",
        "labram_W1": "LaBraM 1 s", "labram_W4": "LaBraM 4 s", "cbramod_W1": "CBraMod 1 s",
        "cbramod_W4": "CBraMod 4 s", "reve_c4_W4": "REVE 4 s (c4)", "random_reve_W4": "Rand. REVE",
        "random_labram_W4": "Rand. LaBraM", "random_cbramod_W4": "Rand. CBraMod", "prev1": "Previous MEP",
        "classical_W4_prev1": "Classical + prev."}


def main():
    S.setup()
    fig = plt.figure(figsize=(S.W2, 4.9))
    gs = fig.add_gridspec(2, 1, hspace=0.7, height_ratios=[1.15, 0.85])
    g0 = gs[0].subgridspec(1, 3, width_ratios=[1.0, 1.25, 0.9], wspace=0.75)
    g1 = gs[1].subgridspec(1, 4, wspace=0.12)

    # ---- a：置换均值 vs 每 block 试验数
    ax = fig.add_subplot(g0[0])
    nm = pd.read_csv(SUM / "f7_t1_nullmean.csv")
    nm = nm[nm["target"] == "y_cont"]
    for ds, mk in [("D1", "o"), ("D4", "^")]:
        d = nm[nm["ds"] == ds]
        ax.scatter(d["tpb"], d["mean"], s=12, marker=mk, color=S.C["ceiling"], alpha=0.8, lw=0.3, edgecolor="white",
                   label=f"{ds} (n = {len(d)})")
    rho_all, p_all = spearmanr(nm["tpb"], nm["mean"])
    d4 = nm[nm["ds"] == "D4"]
    rho4, p4 = spearmanr(d4["tpb"], d4["mean"])
    ax.axhline(0, color=S.INK2, lw=0.6, ls=(0, (2, 2)))
    ax.text(0.03, 0.97, f"ρ = {rho_all:+.2f} (all, p = {p_all:.3f})\nρ = {rho4:+.2f} (D4, p = {p4:.3f})",
            transform=ax.transAxes, fontsize=5.8, va="top")
    ax.set_xlabel("Trials per CV block", labelpad=1)
    ax.set_ylabel("Permutation-null mean ρ")
    ax.set_ylim(-0.1, 0.04)
    ax.set_title("Chance level < 0", loc="left")
    ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(1.0, 0.8), fontsize=5.8, handletextpad=0.2,
              borderaxespad=0.1)
    S.ygrid(ax)
    S.panel_label(ax, "a", x=-0.42)

    # ---- b：相对 0 vs 相对置换均值
    ax = fig.add_subplot(g0[1])
    mb = pd.read_csv(SUM / "f7_t1_methods.csv")
    mb = mb[(mb["part"] == "2b") & (mb["target"] == "y_cont")].copy()
    mb = mb.iloc[::-1].reset_index(drop=True)
    for i, r in mb.iterrows():
        a, b = -np.log10(r["q_raw"]), -np.log10(r["q_gain"])
        col = cat_color(r["label"])
        ax.plot([a, b], [i, i], color=S.GRID, lw=1.6, zorder=1, solid_capstyle="round")
        ax.scatter(a, i, s=14, facecolor="white", edgecolor=col, lw=0.9, zorder=3)
        ax.scatter(b, i, s=14, color=col, lw=0, zorder=4)
    ax.axvline(-np.log10(0.05), color=S.INK2, lw=0.6, ls=(0, (2, 2)))
    ax.text(-np.log10(0.05) + 0.05, len(mb) - 0.4, "q = 0.05", fontsize=5.6, va="center")
    ax.set_yticks(range(len(mb)))
    ax.set_yticklabels([NICE[x] for x in mb["label"]], fontsize=5.6)
    ax.set_ylim(-0.6, len(mb) + 0.2)
    ax.set_xlabel("−log10 q (D1 + D4 pooled)", labelpad=1)
    ax.set_title("Testing against 0 vs. against chance", loc="left")
    ax.scatter([], [], s=14, facecolor="white", edgecolor=S.INK2, lw=0.9, label="vs. 0")
    ax.scatter([], [], s=14, color=S.INK2, label="vs. permutation mean")
    ax.legend(frameon=False, loc="center right", bbox_to_anchor=(1.0, 0.27), fontsize=5.6, handletextpad=0.2,
              borderaxespad=0.1)
    ax.xaxis.grid(True, color=S.GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    S.panel_label(ax, "b", x=-0.6)

    # ---- c：窗口混杂（逐被试）
    ax = fig.add_subplot(g0[2])
    m1 = pd.read_csv(SUM / "f7_t1_methods.csv")
    m1 = m1[(m1["part"] == "1a") & (m1["ds"] == "D1")]
    names = {"reve": "REVE", "labram": "LaBraM", "cbramod": "CBraMod"}
    x = np.arange(len(m1))
    ax.bar(x - 0.19, m1["cls_W1_not"], width=0.36, color=S.C["classical"], alpha=0.4, label="vs. classical 1 s")
    ax.bar(x + 0.19, m1["cls_W4_not"], width=0.36, color=S.C["classical"], label="vs. classical 4 s")
    for xi, (v1, v4) in enumerate(zip(m1["cls_W1_not"], m1["cls_W4_not"])):
        ax.text(xi - 0.19, v1 + 0.1, f"{int(v1)}", ha="center", va="bottom", fontsize=6)
        ax.text(xi + 0.19, v4 + 0.1, f"{int(v4)}", ha="center", va="bottom", fontsize=6)
    ax.set_xticks(x)
    ax.set_xticklabels([names[mm] for mm in m1["model"]], fontsize=6)
    ax.set_ylim(0, 6.2)
    ax.set_ylabel("D1 subjects where model (4 s)\nwins but classical does not")
    ax.set_title("Window confound", loc="left")
    ax.legend(frameon=False, loc="upper left", fontsize=5.6, handlelength=1.0, borderaxespad=0.1)
    S.ygrid(ax)
    S.panel_label(ax, "c", x=-0.5)

    # ---- d：P117 敏感性
    pc = pd.read_csv(SUM / "p117_compare.csv")
    pc = pc[pc["target"] == "y_cont"]
    variants = [("main", "Main"), ("nd", "No detrend"), ("ql", "Looser QC"), ("qt", "Stricter QC")]
    concl = [("①", "(1) Model ≤ classical", lambda r: r["kind"] == "paired" and "classical" in str(r["b"])
              and r["a"] != "reve_c4_W4"),
             ("②", "(2) Previous MEP > classical", lambda r: True),
             ("③", "(3) EEG gain over history", lambda r: True),
             ("④", "(4) Pretrained > random", lambda r: True)]
    for i, (c, title, keep) in enumerate(concl):
        ax = fig.add_subplot(g1[i])
        d = pc[(pc["concl"] == c)]
        d = d[d.apply(keep, axis=1)]
        rng = np.random.default_rng(i)
        for k, (v, _) in enumerate(variants):
            dv = d[d["variant"] == v]
            for _, r in dv.iterrows():
                col = cat_color(r["a"]) if c != "③" else S.C["classical"]
                jit = (rng.random() - 0.5) * 0.3
                sig = r["q"] < 0.05
                ax.scatter(k + jit, r["Z"], s=13, facecolor=col if sig else "white", edgecolor=col, lw=0.8, zorder=3)
            nsig = int((dv["q"] < 0.05).sum())
            ax.text(k, 0.985, f"{nsig}/{len(dv)}", transform=ax.get_xaxis_transform(), ha="center", va="top",
                    fontsize=5.8)
        ax.axhline(0, color=S.INK2, lw=0.6, ls=(0, (2, 2)))
        ax.set_xticks(range(len(variants)))
        ax.set_xticklabels([v[1] for v in variants], fontsize=5.6, rotation=30, ha="right", rotation_mode="anchor")
        ax.set_xlim(-0.6, len(variants) - 0.4)
        ax.set_ylim(-4.0, 5.2)
        ax.set_title(title, loc="left", fontsize=6.6, pad=10)
        S.ygrid(ax)
        if i == 0:
            ax.set_ylabel("Pooled signed-rank Z")
            S.panel_label(ax, "d", x=-0.5, y=1.08)
        else:
            ax.tick_params(labelleft=False)
    fig.text(0.5, 0.0, "Filled = q < 0.05; numbers above = significant / tested", ha="center", fontsize=5.8,
             color=S.INK2)
    S.save(fig, "F6_methods")


if __name__ == "__main__":
    main()
