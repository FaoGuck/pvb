"""F4：T2（颅内单脉冲 → CCEP，题 B：N1 幅度排序，Spearman ρ）。

数据（本地 out/，只读）：
  a–c  runs/P206_eval_d5/20261202-0921_4479dca/metrics.csv（逐被试，fold = all）→ 中位数；95% CI 取 summary/p206x_p206ref.csv（P206 组水平）
       a = B0+M − B0（距离之外），参照线 = B0+B2 − B0（经典连接度在距离之外）；b = B0+M − (B0+B2)；c = B3+M − B3
  d    summary/p206x_all.csv（8 种读法 R1–R4，B0+M − (B0+B2) 中位）+ summary/p208_group.csv（微调：模型 − 同一头接经典）
  e    runs/P214_datacurve_d5/20261208-0416_b84136c/group.tsv（各训练比例的 (B0+M) − (B0+B2) 中位；100 % = med_delta_100）
  f    D5：p206x_p206ref.csv；Mayo：out/p216/summary/p216_tests.csv（中位、95% CI、q）+ p216_subject_diffs.csv（逐被试点）
用法：D:/miniconda/envs/sleep_staging/python.exe -X utf8 pvb/figs/fig4_t2.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "out"
P206 = OUT / "runs/P206_eval_d5/20261202-0921_4479dca"
P214 = OUT / "runs/P214_datacurve_d5/20261208-0416_b84136c"
MET = "spearman_amp_resp"
XL = (-0.32, 0.3)   # F4f 的横轴范围（超出的逐患者点钉在边上画箭头）
MODELS = [("brainbert", "BrainBERT"), ("popt", "PopT"), ("mvpformer_s", "MVPFormer-S"), ("mvpformer_m", "MVPFormer-M"),
          ("chronos", "Chronos"), ("moment", "MOMENT")]
CMP = {"a": "B0+M − B0", "b": "B0+M − B0+B2", "c": "B3+M − B3"}


def forest(ax, ref, comp, show_labels):
    y = np.arange(len(MODELS))[::-1]
    for (mk, _), yy in zip(MODELS, y):
        for suf, col, off, mkr in [("", S.C["model"], 0.15, "o"), ("-rand", S.C["random"], -0.15, "s")]:
            r = ref[(ref["model"] == mk + suf) & (ref["compare"] == comp)].iloc[0]
            ax.plot([r["ci_lo"], r["ci_hi"]], [yy + off] * 2, color=col, lw=1.1, solid_capstyle="round")
            ax.plot(r["median"], yy + off, marker=mkr, ms=3.6, color=col, mec="white", mew=0.4, ls="none")
    ax.set_yticks(y)
    ax.set_yticklabels([m[1] for m in MODELS] if show_labels else [])
    ax.set_ylim(-0.7, len(MODELS) - 0.3)
    ax.axvline(0, color=S.INK2, lw=0.6, ls=(0, (2, 2)))
    ax.xaxis.grid(True, color=S.GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)


def main():
    S.setup()
    fig = plt.figure(figsize=(S.W2, 5.0))
    gs = fig.add_gridspec(2, 1, hspace=0.55)
    g0 = gs[0].subgridspec(1, 3, wspace=0.12)
    g1 = gs[1].subgridspec(1, 3, width_ratios=[1.25, 1.15, 1.2], wspace=0.55)
    ref = pd.read_csv(OUT / "summary/p206x_p206ref.csv")
    ref = ref[ref["metric"] == MET]

    m = pd.read_csv(P206 / "metrics.csv")
    m = m[m["metric"] == MET].pivot_table(index="subject", columns=["model", "feature_set"], values="value")
    cls_gain = float((m[("baseline", "B0+B2")] - m[("baseline", "B0")]).median())

    titles = {"a": "Beyond distance\n(B0 + M) − B0", "b": "vs. classical connectivity\n(B0 + M) − (B0 + B2)",
              "c": "Beyond best baseline\n(B3 + M) − B3"}
    axs = [fig.add_subplot(g0[i]) for i in range(3)]
    for i, k in enumerate("abc"):
        ax = axs[i]
        forest(ax, ref, CMP[k], show_labels=(i == 0))
        ax.set_title(titles[k], loc="left", fontsize=7)
        ax.set_xlabel("Δ Spearman ρ (median, 95% CI)", labelpad=1)
        S.panel_label(ax, k, x=-0.38 if i == 0 else -0.06, y=1.1)
    axs[0].axvline(cls_gain, color=S.C["classical"], lw=1.2)
    axs[0].text(cls_gain, len(MODELS) - 0.35, f" Classical\n conn.\n +{cls_gain:.2f}", color=S.INK, fontsize=5.6,
                va="top", ha="left")
    axs[0].set_xlim(-0.04, 0.24)
    axs[1].set_xlim(-0.17, 0.04)
    axs[2].set_xlim(-0.05, 0.05)
    axs[1].plot([], [], marker="o", color=S.C["model"], ms=3.6, lw=1.1, label="Pretrained")
    axs[1].plot([], [], marker="s", color=S.C["random"], ms=3.6, lw=1.1, label="Random init.")
    axs[1].legend(frameon=False, loc="lower left", fontsize=5.8, handlelength=1.4, borderaxespad=0.1)

    # ---- d：读法与微调
    ax = fig.add_subplot(g1[0])
    px = pd.read_csv(OUT / "summary/p206x_all.csv")
    px = px[(px["metric"] == MET) & (px["compare"] == "B0+M − B0+B2") & ~px["model"].str.contains("rand")]
    rows = [("P206", "Main (last layer, PCA 32)"), ("R1_tok", "Token connectivity"), ("R2_first", "Early layer"),
            ("R2_mid", "Middle layer"), ("R3_npc8", "PCA 8"), ("R3_npc16", "PCA 16"), ("R3_npc64", "PCA 64"),
            ("R3_npc128", "PCA 128"), ("R4_gbt", "Gradient-boosted head")]
    rng = np.random.default_rng(1)
    ylabs = []
    yy = 0
    allv = []
    for chk, lab in rows:
        src = ref[ref["compare"] == "B0+M − B0+B2"] if chk == "P206" else px[px["check"] == chk]
        src = src[src["model"].isin([mm for mm, _ in MODELS])]
        v = src["median"].values
        allv.append(v)
        ax.scatter(v, np.full(len(v), -yy) + (rng.random(len(v)) - 0.5) * 0.25, s=9, color=S.C["model"], alpha=0.85,
                   lw=0.3, edgecolor="white", zorder=3)
        ylabs.append(lab)
        yy += 1
    p8 = pd.read_csv(OUT / "summary/p208_group.csv")
    p8 = p8[(p8["metric"] == MET) & (p8["compare"] == "模型 − 同一头接经典")]
    yy += 0.4
    for mode in ("A", "B"):
        for var, col, mkr in [("mvpformer_s", S.C["model"], "o"), ("mvpformer_s-rand", S.C["random"], "s")]:
            r = p8[(p8["mode"] == mode) & (p8["variant"] == var)].iloc[0]
            off = 0.13 if mkr == "o" else -0.13
            ax.plot([r["ci_lo"], r["ci_hi"]], [-yy + off] * 2, color=col, lw=1.1)
            ax.plot(r["median"], -yy + off, marker=mkr, ms=3.4, color=col, mec="white", mew=0.4)
        ylabs.append(f"Fine-tuned MVPFormer-S ({mode})")
        yy += 1
    ticks = [-i for i in range(len(rows))] + [-(len(rows) + 0.4), -(len(rows) + 1.4)]
    ax.set_yticks(ticks)
    ax.set_yticklabels(ylabs, fontsize=5.8)
    ax.axhline(-(len(rows) - 0.3), color=S.GRID, lw=0.8)
    ax.axvline(0, color=S.INK2, lw=0.6, ls=(0, (2, 2)))
    ax.set_xlim(-0.16, 0.02)
    ax.set_xlabel("Model − classical, Δρ (median)", labelpad=1)
    ax.set_title("Readouts and fine-tuning", loc="left", fontsize=7)
    ax.xaxis.grid(True, color=S.GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    S.panel_label(ax, "d", x=-0.95, y=1.02)

    # ---- e：数据量曲线
    ax = fig.add_subplot(g1[1])
    g = pd.read_csv(P214 / "group.tsv", sep="\t")
    g = g[g["metric"] == MET]
    ends = []
    for mk, name in MODELS:
        d = g[g["model"] == mk]
        lo = {c.split("Δ(")[2].split("%")[0]: v for c, v in zip(d["compare"], d["med_delta_lo"])}
        xs = [25, 50, 75, 100]
        ys = [lo["25"], lo["50"], lo["75"], d["med_delta_100"].iloc[0]]
        ax.plot(xs, ys, marker="o", ms=2.4, lw=1.0, color=S.C["model"], mec="white", mew=0.3)
        ends.append((ys[-1], name))
    ends.sort()
    lab_y = []
    for yv, _ in ends:
        yv2 = yv if not lab_y else max(yv, lab_y[-1] + 0.0105)
        lab_y.append(yv2)
    for (yv, name), yl in zip(ends, lab_y):
        ax.text(102, yl, name, fontsize=5.4, va="center", ha="left", color=S.INK)
    ax.axhline(0, color=S.INK2, lw=0.6, ls=(0, (2, 2)))
    ax.set_xticks([25, 50, 75, 100])
    ax.set_xlim(20, 138)
    ax.spines["bottom"].set_bounds(25, 100)
    ax.set_ylim(-0.165, 0.01)
    ax.set_xlabel("Training data (%)", labelpad=1)
    ax.set_ylabel("(B0 + M) − (B0 + B2)")
    ax.set_title("Data-size curve", loc="left", fontsize=7)
    S.ygrid(ax)
    S.panel_label(ax, "e", x=-0.45, y=1.02)

    # ---- f：Mayo 外部复验
    ax = fig.add_subplot(g1[2])
    mt = pd.read_csv(OUT / "p216/summary/p216_tests.csv")
    mt = mt[(mt["metric"] == MET) & (mt["comp"] == "B0+M − B0+B2") & (mt["group"] == "全部")]
    sd = pd.read_csv(OUT / "p216/summary/p216_subject_diffs.csv")
    sd = sd[(sd["metric"] == MET) & (sd["comp"] == "B0+M − B0+B2")]
    y = np.arange(len(MODELS))[::-1]
    for (mk, name), yv in zip(MODELS, y):
        r = ref[(ref["model"] == mk) & (ref["compare"] == "B0+M − B0+B2")].iloc[0]
        ax.plot([r["ci_lo"], r["ci_hi"]], [yv + 0.17] * 2, color=S.C["model"], lw=1.1)
        ax.plot(r["median"], yv + 0.17, marker="o", ms=3.6, color=S.C["model"], mec="white", mew=0.4)
        q = mt[mt["model"] == mk].iloc[0]
        pts = sd[sd["model"] == mk]
        for mod, mkr in [("SEEG", "D"), ("ECoG", "v")]:
            pp = pts[pts["modality"] == mod]["diff"].values
            inr = (pp >= XL[0]) & (pp <= XL[1])
            ax.scatter(pp[inr], np.full(inr.sum(), yv - 0.2), s=5, marker=mkr, color=S.C["model"], alpha=0.35,
                       lw=0, zorder=2)
            # 超出坐标范围的患者：钉在轴边，用指向外侧的箭头形标记
            for v in pp[~inr]:
                ax.scatter(XL[0] + 0.006 if v < XL[0] else XL[1] - 0.006, yv - 0.2, s=9,
                           marker="<" if v < XL[0] else ">", color=S.C["model"], alpha=0.6, lw=0, zorder=2,
                           clip_on=False)
        ax.plot([q["ci_lo"], q["ci_hi"]], [yv - 0.2] * 2, color=S.INK, lw=1.1, zorder=4)
        ax.plot(q["median"], yv - 0.2, marker="D", ms=3.4, color="white", mec=S.INK, mew=0.9, zorder=5)
        ax.text(1.0, yv, f"{q['q']:.2f}", transform=ax.get_yaxis_transform(), fontsize=5.6, va="center", ha="left")
    ax.text(1.0, len(MODELS) - 0.4, "q (Mayo)", transform=ax.get_yaxis_transform(), fontsize=5.6, va="center",
            ha="left")
    ax.set_yticks(y)
    ax.set_yticklabels([m[1] for m in MODELS], fontsize=6)
    ax.set_ylim(-0.6, len(MODELS) + 0.5)
    ax.axvline(0, color=S.INK2, lw=0.6, ls=(0, (2, 2)))
    ax.set_xlim(*XL)
    ax.set_xlabel("(B0 + M) − (B0 + B2), Δρ", labelpad=1)
    ax.set_title("External replication (Mayo)", loc="left", fontsize=7)
    ax.xaxis.grid(True, color=S.GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.plot([], [], marker="o", color=S.C["model"], ms=3.4, lw=1.1, label="D5 (n = 73)")
    ax.plot([], [], marker="D", color=S.INK, mfc="white", ms=3.2, lw=1.1, label="Mayo (n = 11)")
    ax.legend(frameon=False, loc="upper left", ncol=2, fontsize=5.6, handlelength=1.4, borderaxespad=0.0,
              columnspacing=0.8)
    S.panel_label(ax, "f", x=-0.42, y=1.02)

    S.save(fig, "F4_t2")


if __name__ == "__main__":
    main()
