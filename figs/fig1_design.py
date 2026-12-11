"""F1：设计示意（不读数据）。两种刺激 → 观测段 → 响应；同一套预测器阶梯与评估。

12-10 重排：字号 ≥ 7 pt，图里不用内部编号（TMS-1 / TMS-2 / UMCU / Mayo；distance、receiver prior、connectivity、linear response）。
坐标单位 = 毫米（横 174 mm）。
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

H = 96  # 图高（mm）


def box(ax, x, y, w, h, col, tint=0.12):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.5",
                                fc=to_rgba(col, tint), ec=col, lw=1.0))


def arrow(ax, x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color=S.INK2, lw=1.0, mutation_scale=8, shrinkA=0, shrinkB=0))


def trace(ax, x, y, w, h, kind, rng):
    t = np.linspace(0, 1, 200)
    if kind == "noise":
        s = np.convolve(rng.standard_normal(260), np.ones(9) / 9, mode="valid")[:200]
        s = s / np.abs(s).max()
    elif kind == "mep":
        s = np.where((t > 0.3) & (t < 0.75), np.sin((t - 0.3) / 0.45 * 2 * np.pi) * np.exp(-(t - 0.3) * 3), 0)
        s = s / np.abs(s).max()
    else:  # CCEP：N1 负峰
        s = -1.0 * np.exp(-((t - 0.32) / 0.06) ** 2) + 0.45 * np.exp(-((t - 0.6) / 0.12) ** 2)
    ax.plot(x + t * w, y + h / 2 + s * h / 2 * 0.85, color=S.INK, lw=0.7)


def main():
    S.setup_large()
    rng = np.random.default_rng(4)
    fig = plt.figure(figsize=(S.W2, H * S.MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 174)
    ax.set_ylim(0, H)
    ax.axis("off")
    A = S.ANN

    # ---- a：两种刺激
    ax.text(1, H - 2, "A", fontsize=S.PL, fontweight="bold", va="top")
    ax.text(6, H - 2, "Two real perturbations, one protocol", fontsize=9, va="top")
    rows = [
        (56, "TMS → MEP", "TMS-1 (n = 20), TMS-2 (n = 12)", "TMS pulse\nover M1",
         "Pre-stimulus\nscalp EEG\n(1-s or 4-s window)", "MEP amplitude\n(log, drift-\ncorrected)", "mep"),
        (16, "SPES → CCEP", "UMCU (n = 73); Mayo (n = 11, external)", "Single pulse\nto one\nelectrode\npair",
         "Inter-stimulus iEEG\n(training-fold\npairs only)", "N1 amplitude\nat each\nrecording site", "ccep"),
    ]
    bh = 21
    for y0, ttl, sub, stim, obs, resp, kind in rows:
        ax.text(2, y0 + bh + 7.5, ttl, fontsize=9, fontweight="bold", va="bottom")
        ax.text(2, y0 + bh + 2.5, sub, fontsize=A, color=S.INK2, va="bottom")
        box(ax, 2, y0, 19, bh, S.C["ceiling"], tint=0.06)
        ax.text(11.5, y0 + bh / 2, stim, ha="center", va="center", fontsize=A, linespacing=1.25)
        box(ax, 26, y0, 30, bh, S.C["ceiling"], tint=0.03)
        ax.text(41, y0 + bh - 1.5, obs, ha="center", va="top", fontsize=A, linespacing=1.2)
        trace(ax, 28, y0 + 1.3, 26, 5.5, "noise", rng)
        box(ax, 61, y0, 22, bh, S.C["ceiling"], tint=0.03)
        ax.text(72, y0 + bh - 1.5, resp, ha="center", va="top", fontsize=A, linespacing=1.2)
        trace(ax, 64, y0 + 1.3, 16, 5.5, kind, rng)
        arrow(ax, 21, y0 + bh / 2, 26, y0 + bh / 2)
        arrow(ax, 56, y0 + bh / 2, 61, y0 + bh / 2)
    ax.text(43, 6, "Target: per-trial MEP amplitude (TMS);\nN1 amplitude ranking across recording sites (SPES)",
            ha="center", va="center", fontsize=A, color=S.INK2, linespacing=1.3)

    ax.plot([87.5, 87.5], [3, H - 4], color=S.GRID, lw=0.9)

    # ---- b：预测器阶梯
    ax.text(90, H - 2, "B", fontsize=S.PL, fontweight="bold", va="top")
    ax.text(95, H - 2, "Predictor ladder (same folds, same readout)", fontsize=9, va="top")
    ladder = [
        ("Ceiling", ["split-half reliability (SPES); shared-state reference (TMS)"], S.C["ceiling"]),
        ("Trivial baselines", ["previous MEP (TMS); distance, receiver prior (SPES)"], S.C["trivial"]),
        ("Classical features", ["band power (TMS); inter-electrode connectivity (SPES)"], S.C["classical"]),
        ("Foundation models", ["REVE, LaBraM, CBraMod (TMS); BrainBERT, PopT, MVPFormer,",
                               "Chronos, MOMENT (SPES): frozen, layer sweep, fine-tuned"], S.C["model"]),
        ("Random initialization", ["same architectures, untrained weights"], S.C["random"]),
        ("Brain state / linear response", ["μ phase and power (TMS); linear response (SPES)"], S.C["linresp"]),
    ]
    yy = H - 9
    lh = 3.6  # 每行文字高度（mm）
    for name, desc, col in ladder:
        h = 4.4 + lh * (1 + len(desc))
        yy -= h
        box(ax, 91, yy, 82, h - 1.4, col, tint=0.12)
        ax.text(93, yy + h - 2.6, name, fontsize=9, fontweight="bold", va="top")
        ax.text(93, yy + h - 2.6 - lh - 0.4, "\n".join(desc), fontsize=A, va="top", linespacing=1.25)
    ax.text(132, 6, "Score: cross-validated Spearman ρ (TMS: minus permutation-null mean);\n"
                    "paired Wilcoxon vs. classical, BH-FDR; criteria locked in advance",
            ha="center", va="center", fontsize=A, color=S.INK2, linespacing=1.3)
    S.save(fig, "F1_design")


if __name__ == "__main__":
    main()
