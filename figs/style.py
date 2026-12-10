"""论文图的统一风格（Brain Stimulation 投稿，2026-12-10）。

配色按“预测器类别”固定，所有图通用（dataviz 规范：分类色按固定顺序取，不循环；颜色跟着类别走，不跟名次）：
  经典特征 = 蓝（槽 1）、预训练模型 = 橙（槽 2）、随机初始化 = 青绿（槽 3）、线性响应 B4 / 生理状态 = 黄（槽 4）
  平凡基线（距离、上一个 MEP 等）= 中灰；上限 / 参照 = 深灰（用形状和标注区分，不占分类色）
文字一律用文字墨色，不用系列色。图中文字英文（期刊）。
"""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

C = {
    "classical": "#257de0",
    "model": "#f47230",
    "random": "#00b894",
    "linresp": "#f2a600",
    "trivial": "#9a9a9a",
    "ceiling": "#4a4a4a",
}
INK = "#191919"
INK2 = "#666666"
GRID = "#e6e6e6"
MM = 1 / 25.4
W2 = 190 * MM      # 双栏宽（12-10 改投 Biological Psychiatry：单栏 90、1.5 栏 140、双栏 190 mm；原 Brain Stimulation 为 174）
W1 = 85 * MM       # 单栏宽

OUT = Path(__file__).resolve().parents[2] / "out" / "figs"
ANN = 6          # 图内注释字号（setup_large 后为 7）
PL = 9           # 小图字母字号（setup_large 后为 10）


def setup():
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
        "legend.fontsize": 6.5, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.edgecolor": INK2, "axes.labelcolor": INK,
        "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300, "figure.dpi": 150,
    })


def setup_large():
    """12-10 重排版式（Yunkai：每图 ≤ 4 个小图、放大）：每个小图宽 ≥ 80 mm。
    Biological Psychiatry 规范：字号 8–12 pt、全图统一（刻度 / 注释 / 图例 8，轴标签 / 小标题 9，小图字母 11 粗体大写）。"""
    global ANN, PL
    setup()
    mpl.rcParams.update({
        "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "legend.fontsize": 8, "axes.linewidth": 0.7, "xtick.major.size": 3, "ytick.major.size": 3,
    })
    ANN, PL = 8, 11


def panel_label(ax, s, x=-0.16, y=1.04):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=PL, fontweight="bold", va="bottom", ha="left", color=INK)


def ygrid(ax):
    ax.yaxis.grid(True, color=GRID, lw=0.5)
    ax.set_axisbelow(True)


def strip(ax, xs: float, vals, color, rng, width=0.28, size=6, alpha=0.75, median=True, label_median=False, fmt="{:.2f}"):
    """逐被试的点（水平抖动）+ 中位数横线 + 四分位竖线。返回中位数。"""
    v = np.asarray(vals, float)
    v = v[np.isfinite(v)]
    jit = (rng.random(len(v)) - 0.5) * width
    ax.scatter(xs + jit, v, s=size, color=color, alpha=alpha, lw=0.3, edgecolor="white", zorder=3)
    med = float(np.median(v)) if len(v) else np.nan
    if median and len(v):
        q1, q3 = np.percentile(v, [25, 75])
        ax.plot([xs + width * 0.75, xs + width * 0.75], [q1, q3], color=INK, lw=1.0, zorder=4, solid_capstyle="round")
        ax.plot([xs - width * 0.7, xs + width * 0.7], [med, med], color=INK, lw=1.4, zorder=5, solid_capstyle="round")
        if label_median:
            ax.text(xs + width * 0.85, med, fmt.format(med), fontsize=ANN, color=INK, va="center", ha="left")
    return med


def top_label(ax, x, text, y=0.985):
    """把数值写在该列上方的一条带里（轴坐标 y），不压在点上。"""
    ax.text(x, y, text, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=ANN, color=INK)


def save(fig, name: str):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.02)
    print("saved", OUT / f"{name}.pdf")
