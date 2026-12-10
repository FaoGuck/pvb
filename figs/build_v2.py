"""12-10 重排版：正文 F3–F8、补充 S1–S5（F1、F2 由 fig1_design.py、fig2_ceilings.py 生成）。

版式（Yunkai 12-10）：每图 ≤ 4 个小图；2 个左右并排、4 个 2 × 2、3 个“上 1 下 2”；双栏 174 mm，每个小图宽 ≥ 80 mm；
字号 8–12 pt（Biological Psychiatry）。小图字母大写，每张图从 A 起。各小图的画法在 panels.py（数据与计算与旧脚本相同）。
用法：D:/miniconda/envs/sleep_staging/python.exe -X utf8 pvb/figs/build_v2.py [F3 F4 … S5]（不带参数 = 全部）
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S  # noqa: E402
import panels as P  # noqa: E402

IN = 1.0  # 英寸


def letters(fig, items, dx=0.0):
    """小图字母对齐到各小图（含刻度标签、标题）外框的左上角。items = [(ax, 'a'), …]"""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()
    pos = []
    for it in items:
        ax, s = it[0], it[1]
        bb = ax.get_tightbbox(r)
        (x0, _), (_, y1) = inv.transform((bb.x0, bb.y0)), inv.transform((bb.x1, bb.y1))
        row = it[2] if len(it) > 2 else round(ax.get_position().y1, 2)
        pos.append((x0, y1, row, s))
    # 同一排（轴上沿相同）的字母取同一高度
    top = {}
    for x0, y1, row, s in pos:
        top[row] = max(top.get(row, 0), y1)
    for x0, y1, row, s in pos:
        fig.text(x0 + dx, top[row], s.upper(), fontsize=S.PL, fontweight="bold", va="bottom", ha="left", color=S.INK)


def title(ax, s, pad=6):
    ax.set_title(s, loc="left", fontsize=9, pad=pad)


# ------------------------------------------------------------------------------------------------- 正文
def f3():
    fig = plt.figure(figsize=(S.W2, 3.0 * IN))
    gs = fig.add_gridspec(1, 2, wspace=0.42, left=0.1, right=0.98, bottom=0.27, top=0.83)
    ax_a, ax_b = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    P.t1_history(ax_a, np.random.default_rng(0))
    title(ax_a, "History vs. brain state vs. classical EEG", pad=16)
    P.t1_phase(ax_b)
    title(ax_b, "μ phase, high-μ half of trials", pad=16)
    letters(fig, [(ax_a, "a"), (ax_b, "b")])
    S.save(fig, "F3_t1_state")


def f4():
    fig = plt.figure(figsize=(S.W2, 5.2 * IN))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1], hspace=0.42, wspace=0.34, left=0.1, right=0.98, bottom=0.08,
                          top=0.93)
    ax_a = fig.add_subplot(gs[0, :])
    P.t1_model_vs_cls(ax_a, np.random.default_rng(0))
    title(ax_a, "Frozen foundation models vs. classical EEG (same window)", pad=14)
    ax_b = P.t1_layer_sweep(fig, gs[1, 0])
    title(ax_b, "Layer sweep (4-s window, mean pooling)")
    ax_c = fig.add_subplot(gs[1, 1])
    P.t1_datacurve(ax_c, "d1")
    title(ax_c, "Learning curve (TMS-1, 4-s window)")
    letters(fig, [(ax_a, "a"), (ax_b, "b"), (ax_c, "c")])
    S.save(fig, "F4_t1_models")


def f5():
    fig = plt.figure(figsize=(S.W2, 5.7 * IN))
    gs = fig.add_gridspec(2, 2, hspace=0.5, wspace=0.5, left=0.14, right=0.93, bottom=0.08, top=0.9)
    axs = [fig.add_subplot(gs[i // 2, i % 2]) for i in range(4)]
    P.t2_forest(axs[0], "B0+M − B0", cls_line=True)
    title(axs[0], "(Distance + model) − distance")
    axs[0].set_xlim(-0.04, 0.26)
    P.t2_forest(axs[1], "B0+M − B0+B2", legend=True)
    title(axs[1], "(Distance + model) − (distance + connectivity)")
    axs[1].set_xlim(-0.17, 0.04)
    P.t2_forest(axs[2], "B3+M − B3")
    title(axs[2], "(All baselines + model) − all baselines")
    axs[2].set_xlim(-0.05, 0.05)
    P.t2_mayo(axs[3])
    title(axs[3], "External replication (Mayo)", pad=4)
    letters(fig, list(zip(axs, "abcd")))
    S.save(fig, "F5_t2_models")


def f6():
    fig = plt.figure(figsize=(S.W2, 3.5 * IN))
    gs = fig.add_gridspec(1, 2, wspace=0.42, width_ratios=[1.12, 1.0], left=0.29, right=0.97, bottom=0.3, top=0.9)
    ax_a, ax_b = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    P.t2_readouts(ax_a, np.random.default_rng(1))
    title(ax_a, "Readouts and fine-tuning")
    P.t2_datacurve(ax_b)
    title(ax_b, "Learning curve")
    letters(fig, [(ax_a, "a"), (ax_b, "b")])
    S.save(fig, "F6_t2_readouts")


def f7():
    fig = plt.figure(figsize=(S.W2, 5.4 * IN))
    # 上排：阶梯（y 标签长，主轴靠右）；下排两格各自对齐
    g0 = fig.add_gridspec(1, 1, left=0.33, right=0.9, top=0.93, bottom=0.62)
    g1 = fig.add_gridspec(1, 2, left=0.17, right=0.98, top=0.45, bottom=0.11, wspace=0.42)
    ax_a = fig.add_subplot(g0[0])
    P.hr_ladder(ax_a)
    title(ax_a, "Headroom ladder (N1 amplitude ranking)")
    ax_b = fig.add_subplot(g1[0])
    P.hr_varshare(ax_b)
    title(ax_b, "Variance decomposition of the residual")
    ax_c = fig.add_subplot(g1[1])
    P.hr_b4(ax_c, np.random.default_rng(2))
    title(ax_c, "Linear-response baseline")
    letters(fig, [(ax_a, "a"), (ax_b, "b"), (ax_c, "c")])
    S.save(fig, "F7_t2_headroom")


def f8():
    fig = plt.figure(figsize=(S.W2, 6.0 * IN))
    gs = fig.add_gridspec(2, 2, hspace=0.42, wspace=0.55, left=0.1, right=0.955, bottom=0.09, top=0.94)
    ax_a = fig.add_subplot(gs[0, 0])
    P.me_null(ax_a)
    title(ax_a, "Chance level is below zero")
    ax_b = fig.add_subplot(gs[0, 1])
    P.me_q(ax_b)
    title(ax_b, "Testing against 0 vs. against chance")
    ax_c = fig.add_subplot(gs[1, 0])
    P.me_window(ax_c)
    title(ax_c, "Window confound (TMS-1)")
    ax_d = P.me_p117(fig, gs[1, 1])
    # d 的标题与 c 的标题同高
    fig.canvas.draw()
    inv = fig.transFigure.inverted()
    yt = inv.transform((0, ax_c.title.get_window_extent().y0))[1]
    xd = ax_d.get_position().x0
    hd = fig.text(xd, yt, "Sensitivity of TMS conclusions", fontsize=9, va="bottom")
    fig.text(xd, yt - 0.006, "filled = q < 0.05; numbers = significant / tested", fontsize=S.ANN, color=S.INK2,
             va="top")
    letters(fig, [(ax_a, "a"), (ax_b, "b"), (ax_c, "c", "r2"), (ax_d, "d", "r2")])
    S.save(fig, "F8_methods")


# ------------------------------------------------------------------------------------------------- 补充
def s1():
    fig = plt.figure(figsize=(S.W2, 8.2 * IN))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.75, 1.0], hspace=0.32, wspace=0.62, left=0.13, right=0.88,
                          bottom=0.09, top=0.95)
    ax_a = P.s_readout_grid(fig, gs[0, :])
    ax_a.text(0.0, 1.2, "(Distance + model) − (distance + connectivity) under alternative readouts (patient median)", transform=ax_a.transAxes,
              fontsize=9, va="bottom")
    ax_b = fig.add_subplot(gs[1, 0])
    P.s_p208(ax_b)
    title(ax_b, "Perturbation-conditioned fine-tuning")
    ax_c = fig.add_subplot(gs[1, 1])
    P.s_p4(ax_c)
    title(ax_c, "CCEP sensitivity analyses")
    letters(fig, [(ax_a, "a"), (ax_b, "b"), (ax_c, "c")])
    S.save(fig, "S1_t2_readouts_sensitivity")


def s2():
    fig = plt.figure(figsize=(S.W2, 3.0 * IN))
    gs = fig.add_gridspec(1, 2, wspace=0.42, left=0.1, right=0.98, bottom=0.25, top=0.9)
    ax_a, ax_b = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    P.s_p215_readout(ax_a)
    title(ax_a, "What the embeddings encode")
    P.s_p215_partition(ax_b)
    title(ax_b, "Variance partition above distance")
    letters(fig, [(ax_a, "a"), (ax_b, "b")])
    S.save(fig, "S2_t2_embedding_content")


def s3():
    fig = plt.figure(figsize=(S.W2, 5.2 * IN))
    gs = fig.add_gridspec(2, 2, hspace=0.45, wspace=0.42, left=0.1, right=0.98, bottom=0.08, top=0.94)
    ax_a = fig.add_subplot(gs[0, :])
    P.s_t1_readout(ax_a)
    title(ax_a, "EEG embeddings encode local band power (4-s window, TMS-1 + TMS-2)")
    ax_b = fig.add_subplot(gs[1, 0])
    P.s_t1_varpart(ax_b)
    title(ax_b, "No model-unique MEP variance")
    ax_c = fig.add_subplot(gs[1, 1])
    P.s_p123(ax_c)
    title(ax_c, "Serial dependence of MEP amplitude")
    letters(fig, [(ax_a, "a"), (ax_b, "b"), (ax_c, "c")])
    S.save(fig, "S3_t1_embedding_sequence")


def s4():
    fig = plt.figure(figsize=(S.W2, 3.5 * IN))
    gs = fig.add_gridspec(1, 2, wspace=0.38, left=0.09, right=0.98, bottom=0.3, top=0.9)
    ax_a, ax_b = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    P.s_p120_all(ax_a)
    title(ax_a, "Every layer × pooling × window")
    P.t1_datacurve(ax_b, "d4")
    title(ax_b, "Learning curve (TMS-2, 4-s window)")
    letters(fig, [(ax_a, "a"), (ax_b, "b")])
    S.save(fig, "S4_t1_layers_datacurve")


def s5():
    fig = plt.figure(figsize=(S.W2, 3.0 * IN))
    gs = fig.add_gridspec(1, 2, wspace=0.38, left=0.09, right=0.98, bottom=0.2, top=0.86)
    ax_a, ax_b = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    P.sim_h(ax_a)
    title(ax_a, "Simulation: protocol detects linear dynamics")
    ratio = P.sim_bars(ax_b)
    title(ax_b, f"h = 0: estimate reaches {ratio:.0%} of attainable gain")
    letters(fig, [(ax_a, "a"), (ax_b, "b")])
    S.save(fig, "S5_simulation")


ALL = {"F3": f3, "F4": f4, "F5": f5, "F6": f6, "F7": f7, "F8": f8, "S1": s1, "S2": s2, "S3": s3, "S4": s4, "S5": s5}

if __name__ == "__main__":
    S.setup_large()
    for k in (sys.argv[1:] or ALL):
        ALL[k]()
