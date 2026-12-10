"""F1：设计示意（不读数据）。两种刺激 → 观测段 → 响应；同一套预测器阶梯与评估。

用法：D:/miniconda/envs/sleep_staging/python.exe -X utf8 pvb/figs/fig1_design.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.patches import FancyBboxPatch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S  # noqa: E402


def box(ax, x, y, w, h, text, col, fs=6.2, tint=0.13, bold_first=False, ha="center"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2",
                                fc=to_rgba(col, tint), ec=col, lw=0.9))
    if bold_first and "\n" in text:
        first, rest = text.split("\n", 1)
        tx = x + w / 2 if ha == "center" else x + 1.5
        ax.text(tx, y + h - 1.6, first, ha=ha, va="top", fontsize=fs, fontweight="bold", color=S.INK)
        ax.text(tx, y + h - 4.6, rest, ha=ha, va="top", fontsize=fs - 0.6, color=S.INK, linespacing=1.25)
    else:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=S.INK, linespacing=1.25)


def arrow(ax, x0, y0, x1, y1, col=None):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color=col or S.INK2, lw=0.9, mutation_scale=7, shrinkA=0,
                                shrinkB=0))


def trace(ax, x, y, w, h, kind, rng):
    t = np.linspace(0, 1, 200)
    if kind == "noise":
        s = np.convolve(rng.standard_normal(260), np.ones(9) / 9, mode="valid")[:200]
        s = s / np.abs(s).max()
    elif kind == "mep":
        s = np.where((t > 0.3) & (t < 0.75), np.sin((t - 0.3) / 0.45 * 2 * np.pi) * np.exp(-(t - 0.3) * 3), 0)
        s = s / np.abs(s).max()
    else:  # ccep：N1 负峰
        s = -1.0 * np.exp(-((t - 0.32) / 0.06) ** 2) + 0.45 * np.exp(-((t - 0.6) / 0.12) ** 2)
    ax.plot(x + t * w, y + h / 2 + s * h / 2 * 0.85, color=S.INK, lw=0.6)


def main():
    S.setup()
    rng = np.random.default_rng(4)
    fig, ax = plt.subplots(figsize=(S.W2, 2.95))
    ax.set_xlim(0, 174)
    ax.set_ylim(0, 80)
    ax.axis("off")

    # ---- 左：两条轨道
    ax.text(0, 78.5, "a", fontsize=9, fontweight="bold", va="top")
    ax.text(5, 78.5, "Two real perturbations, one protocol", fontsize=7.2, va="top")
    rows = [
        (47, "T1  TMS → MEP", "D1 (n = 20), D4 (n = 12)", "TMS pulse\nover M1",
         "Pre-stimulus\nscalp EEG (1 s / 4 s)", "MEP amplitude\n(ln, detrended)", "mep"),
        (19, "T2  Single-pulse stimulation → CCEP", "D5 (n = 73); Mayo (n = 11, external)",
         "Pulse to\nsite pair A", "Inter-stimulus iEEG\n(training-fold pairs only)", "N1 amplitude\nat site B",
         "ccep"),
    ]
    for y0, title, sub, stim, obs, resp, kind in rows:
        ax.text(3, y0 + 18.5, title, fontsize=6.6, fontweight="bold", va="bottom")
        ax.text(3, y0 + 15.3, sub, fontsize=5.8, color=S.INK2, va="bottom")
        box(ax, 2, y0, 19, 13, stim, S.C["ceiling"], tint=0.06, fs=5.8)
        box(ax, 25, y0, 30, 13, "", S.C["ceiling"], tint=0.03)
        ax.text(40, y0 + 12, obs, ha="center", va="top", fontsize=5.6, linespacing=1.2)
        trace(ax, 27, y0 + 1.2, 26, 4.8, "noise", rng)
        box(ax, 60, y0, 22, 13, "", S.C["ceiling"], tint=0.03)
        ax.text(71, y0 + 12, resp, ha="center", va="top", fontsize=5.6, linespacing=1.2)
        trace(ax, 63, y0 + 1.2, 16, 4.8, kind, rng)
        arrow(ax, 20, y0 + 6.5, 25, y0 + 6.5)
        arrow(ax, 55, y0 + 6.5, 60, y0 + 6.5)
    ax.text(43, 4.5, "Target: per-trial MEP (T1);\nN1 amplitude rank across response sites (T2, task B)",
            ha="center", va="center", fontsize=5.6, color=S.INK2, linespacing=1.3)

    # ---- 中间分隔与箭头
    ax.plot([87.5, 87.5], [4, 70], color=S.GRID, lw=0.8)

    # ---- 右：预测器阶梯
    ax.text(89, 78.5, "b", fontsize=9, fontweight="bold", va="top")
    ax.text(94, 78.5, "Predictor ladder (same folds, same readout)", fontsize=7.2, va="top")
    ladder = [
        ("Ceiling", "split-half reliability (T2); shared-state reference (T1)", S.C["ceiling"]),
        ("Trivial baselines", "previous MEP (T1); distance B0, population prior B1 (T2)", S.C["trivial"]),
        ("Classical features", "band power (T1); inter-electrode connectivity B2 (T2)", S.C["classical"]),
        ("Foundation models", "REVE, LaBraM, CBraMod (T1); BrainBERT, PopT, MVPFormer,\n"
                              "Chronos, MOMENT (T2): frozen, layer sweep, fine-tuned", S.C["model"]),
        ("Random initialisation", "same architectures, untrained weights", S.C["random"]),
        ("State / linear response", "μ phase and power (T1); linear response B4 (T2)", S.C["linresp"]),
    ]
    yy = 74
    hs = [9.6, 9.6, 9.6, 12.6, 9.6, 9.6]
    for (name, desc, col), h in zip(ladder, hs):
        yy -= h
        box(ax, 92, yy, 81, h - 1.3, f"{name}\n{desc}", col, tint=0.12, bold_first=True, ha="left", fs=6.0)
    ax.text(132, 4.5, "Score: cross-validated Spearman ρ (T1: minus permutation-null mean);\n"
                      "paired Wilcoxon vs. classical, BH-FDR; criteria locked in advance",
            ha="center", fontsize=5.6, color=S.INK2, va="center", linespacing=1.3)
    S.save(fig, "F1_design")


if __name__ == "__main__":
    main()
