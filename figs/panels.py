"""论文图的各个小图（12-10 重排版用）。

每个函数在给定的 ax（或 SubplotSpec）上画一个小图；数据读取与计算与旧脚本（fig3_t1.py、fig4_t2.py、fig5_headroom.py、
fig6_methods.py、figS1_t2_robustness.py、figS2_t1_supplement.py）逐行相同，只改了字号与布局参数。
字号：注释 S.ANN（7 pt），轴标签 / 图例由 style.setup_large() 的 rcParams 给（8 pt）。
"""
from __future__ import annotations

import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "out"
SUM = OUT / "summary"
RUNS = OUT / "runs"
MET = "spearman_amp_resp"

T1M = [("reve", "REVE", "o"), ("labram", "LaBraM", "s"), ("cbramod", "CBraMod", "^")]
T2M = [("brainbert", "BrainBERT"), ("popt", "PopT"), ("mvpformer_s", "MVPFormer-S"), ("mvpformer_m", "MVPFormer-M"),
       ("chronos", "Chronos"), ("moment", "MOMENT")]

P206 = RUNS / "P206_eval_d5/20261202-0921_4479dca"
P210 = RUNS / "P210_structure_d5/20261203-0300_8f4bf7c"
P211 = RUNS / "P211_variance_d5/20261203-2237_3deff7e"
P212 = RUNS / "P212_linresp_d5/20261204-0221_639b4f5"
P213 = RUNS / "P213_sim_d5/20261205-1128_e9e3739"
PC1 = RUNS / "P213_diag_pc1/20261207-1011_nogit/pc1p.tsv"
P214 = RUNS / "P214_datacurve_d5/20261208-0416_b84136c"
P215 = RUNS / "P215_t2_overlap_d5/20261208-0416_b84136c"
P4RUNS = [RUNS / "P4_t2sens_d5/20261208-0417_b84136c", RUNS / "P4_t2sens_d5/20261208-1110_7560f89"]
XL_MAYO = (-0.32, 0.3)


def a(x):  # 注释字号
    return S.ANN


def hgrid(ax):
    ax.xaxis.grid(True, color=S.GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)


# =====================================================================================================  T1
def _t1_tp():
    tp = pd.read_csv(SUM / "t1_ceiling_vs_predictors.csv")
    return tp[tp["target"] == "y_cont"]


def _t1_state():
    rows = []
    for ds in ("d1", "d4"):
        f = sorted(glob.glob(str(RUNS / f"E119_state_{ds}/*/metrics.csv")))[-1]
        d = pd.read_csv(f)
        d = d[(d["target"] == "y_cont") & (d["frac"] == 1.0)]
        d = d.assign(gain=d["value"] - d["null_mean"])
        rows.append(d[["dataset", "subject", "predictor", "gain"]])
    return pd.concat(rows)


def t1_history(ax, rng):
    """旧 F3a：历史 vs 生理状态 vs 经典（逐被试）。"""
    tp, st = _t1_tp(), _t1_state()
    items = [("prev1", "Prev. MEP", S.C["trivial"], "tp"),
             ("P2_phase_amp", "μ phase–amp.", S.C["linresp"], "st"),
             ("P4_state", "μ/β state", S.C["linresp"], "st"),
             ("classical_W1", "Classical 1 s", S.C["classical"], "tp"),
             ("P5_state_prev1", "State + prev.", S.C["linresp"], "st")]
    gap = 0.9
    for di, (ds, name) in enumerate([("d1", "TMS-1 (n = 20)"), ("d4", "TMS-2 (n = 12)")]):
        base = di * (len(items) + gap)
        for k, (pred, lab, col, src) in enumerate(items):
            src_df = tp if src == "tp" else st
            v = src_df[(src_df["dataset"] == ds) & (src_df["predictor"] == pred)]["gain"]
            m = S.strip(ax, base + k, v, col, rng, size=7, width=0.34)
            # 中位数标签上下错开两行，避免 85 mm 宽时相邻标签相撞
            S.top_label(ax, base + k, f"{m:+.2f}".replace("-", "−"), y=0.985 if k % 2 == 0 else 0.915)
        ax.text(base + (len(items) - 1) / 2, 1.0, name, transform=ax.get_xaxis_transform(), ha="center",
                va="bottom", fontsize=8)
    ticks = [di * (len(items) + gap) + k for di in range(2) for k in range(len(items))]
    ax.set_xticks(ticks)
    ax.set_xticklabels([it[1] for it in items] * 2, rotation=35, ha="right", rotation_mode="anchor")
    ax.axhline(0, color=S.INK2, lw=0.6, ls=(0, (2, 2)))
    ax.set_ylim(-0.15, 0.56)
    ax.set_yticks([-0.1, 0, 0.1, 0.2, 0.3, 0.4])
    ax.set_ylabel("Prediction gain\n(Spearman ρ − permutation mean)")
    S.ygrid(ax)


def t1_phase(ax):
    """旧 F3b：μ 相位（μ 高的一半试验）。"""
    ph = pd.read_csv(SUM / "p119_desc_phase.csv")
    ph = ph[ph["subset"] == "mu_high"]
    centers = -np.pi + np.pi / 8 + np.arange(8) * np.pi / 4
    for ds, ls, mk, lab in [("d1", "-", "o", "TMS-1 (n = 20)"), ("d4", "--", "^", "TMS-2 (n = 12)")]:
        med = ph[ph["dataset"] == ds][[f"bin{i}" for i in range(8)]].median().values
        ax.plot(np.degrees(centers), med, ls=ls, marker=mk, ms=4.5, lw=1.4, color=S.C["linresp"],
                mec="white", mew=0.5, label=lab)
    ax.axhline(0, color=S.INK2, lw=0.6, ls=(0, (2, 2)))
    ax.set_xticks([-180, -90, 0, 90, 180])
    ax.set_xticklabels(["−180\ntrough", "−90", "0\npeak", "90", "180\ntrough"])
    ax.set_xlabel("μ phase at TMS (deg)", labelpad=2)
    ax.set_ylabel("MEP residual (ln, median)")
    ax.legend(frameon=False, loc="upper right", handlelength=3.2, borderaxespad=0.2)
    ax.set_ylim(-0.3, 0.42)
    S.ygrid(ax)


def t1_model_vs_cls(ax, rng):
    """旧 F3c：同窗口“模型 − 经典”逐被试；顶部 q。"""
    tp = _t1_tp()
    tm = pd.read_csv(SUM / "t1m_main_tests.csv")
    tm = tm[(tm["kind"] == "paired") & (tm["target"] == "y_cont")]
    labs = []
    k = 0
    for mkey, mname, _ in T1M:
        for w in ("W1", "W4"):
            for ds, mk, off in [("d1", "o", -0.17), ("d4", "^", 0.17)]:
                aa = tp[(tp["dataset"] == ds) & (tp["predictor"] == f"{mkey}_{w}")].set_index("subject")["gain"]
                bb = tp[(tp["dataset"] == ds) & (tp["predictor"] == f"classical_{w}")].set_index("subject")["gain"]
                dv = (aa - bb.reindex(aa.index)).dropna().values
                jit = (rng.random(len(dv)) - 0.5) * 0.18
                ax.scatter(k + off + jit, dv, s=11, marker=mk, color=S.C["model"], alpha=0.75, lw=0.3,
                           edgecolor="white", zorder=3)
                ax.plot([k + off - 0.12, k + off + 0.12], [np.median(dv)] * 2, color=S.INK, lw=1.6, zorder=5,
                        solid_capstyle="round")
            q = tm[(tm["a"] == f"{mkey}_{w}") & (tm["b"] == f"classical_{w}")]["q"].iloc[0]
            S.top_label(ax, k, f"{q:.3f}")
            labs.append(f"{mname} {'1 s' if w == 'W1' else '4 s'}")
            k += 1
    ax.text(-0.01, 0.985, "q", transform=ax.transAxes, ha="right", va="top", fontsize=S.ANN, style="italic")
    ax.axhline(0, color=S.INK2, lw=0.6, ls=(0, (2, 2)))
    ax.set_xticks(range(len(labs)))
    ax.set_xticklabels(labs)
    ax.set_xlim(-0.6, len(labs) - 0.4)
    ax.set_ylim(-0.32, 0.36)
    ax.set_yticks([-0.3, -0.2, -0.1, 0, 0.1, 0.2])
    ax.set_ylabel("Model − classical gain\n(same window)")
    ax.scatter([], [], marker="o", s=14, color=S.C["model"], label="TMS-1 (n = 20)")
    ax.scatter([], [], marker="^", s=14, color=S.C["model"], label="TMS-2 (n = 12)")
    ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1.0, 1.06), ncol=2, handletextpad=0.1,
              borderaxespad=0.0, columnspacing=1.0)
    S.ygrid(ax)


def t1_layer_sweep(fig, spec):
    """旧 F3d：P120 层扫描（D1，W4 meanpool），每个模型一个小格。返回最左的 ax。"""
    tp = _t1_tp()
    fx = pd.read_csv(SUM / "p120_fixed.csv")
    fx = fx[(fx["target"] == "y_cont") & (fx["window"] == "W4") & (fx["pool"] == "meanpool")]
    cls = tp[(tp["dataset"] == "d1") & (tp["predictor"] == "classical_W4")]["gain"].median()
    gd = spec.subgridspec(1, 3, wspace=0.1)
    axs = []
    for i, (mk, mname, _) in enumerate(T1M):
        ax = fig.add_subplot(gd[i])
        d = fx[fx["model"] == mk].sort_values("layer")
        ax.plot(d["layer"], d["gain_med_d1"], marker="o", ms=2.8, lw=1.1, color=S.C["model"], mec="white", mew=0.3)
        ax.axhline(cls, color=S.C["classical"], lw=1.3)
        ax.axhline(0, color=S.INK2, lw=0.6, ls=(0, (2, 2)))
        ax.set_ylim(-0.03, 0.17)
        ax.set_yticks([0, 0.05, 0.1, 0.15])
        ax.set_xlim(-1, d["layer"].max() + 1)
        ax.set_xticks([0, d["layer"].max()])
        ax.text(0.5, 0.97, mname, transform=ax.transAxes, ha="center", va="top", fontsize=8)
        S.ygrid(ax)
        if i == 1:
            ax.text(0.5, cls + 0.004, "Classical (4 s)", color=S.INK, fontsize=S.ANN, va="bottom", ha="center",
                    transform=ax.get_yaxis_transform())
            ax.set_xlabel("Layer", labelpad=2)
        if i == 0:
            ax.set_ylabel("Gain, TMS-1 median (n = 20)")
        else:
            ax.tick_params(labelleft=False)
        axs.append(ax)
    return axs[0]


def t1_datacurve(ax, ds, legend_loc="upper left"):
    """旧 F3e（D1）/ S2d（D4）：数据量曲线（4 s）。"""
    cu = pd.read_csv(SUM / "p119_curve.csv")
    cu = cu[(cu["dataset"] == ds) & (cu["target"] == "y_cont")]
    for pred, col, mk, lab in [("prev1", S.C["trivial"], "D", "Prev. MEP"),
                               ("classical_W4", S.C["classical"], "o", "Classical")]:
        d = cu[cu["predictor"] == pred].sort_values("frac")
        ax.plot(d["frac"] * 100, d["median_gain"], marker=mk, ms=4, lw=1.4, color=col, mec="white", mew=0.4,
                label=lab)
    for mk, name, mkr in T1M:
        d = cu[cu["predictor"] == f"{mk}_W4"].sort_values("frac")
        ax.plot(d["frac"] * 100, d["median_gain"], marker=mkr, ms=4, lw=1.2, color=S.C["model"], mec="white",
                mew=0.4, label=name)
    ax.set_xticks([25, 50, 75, 100])
    ax.set_xlabel("Training data (%)", labelpad=2)
    n = 20 if ds == "d1" else 12
    ax.set_ylabel(f"Gain, {'TMS-1' if ds == 'd1' else 'TMS-2'} median (n = {n})")
    if ds == "d1":
        ax.set_ylim(-0.01, 0.3)
        ax.set_yticks([0, 0.05, 0.1, 0.15, 0.2])
    else:
        ax.axhline(0, color=S.INK2, lw=0.6, ls=(0, (2, 2)))
        ax.set_ylim(-0.03, 0.22)
    ax.legend(frameon=False, loc=legend_loc, ncol=2, handlelength=1.6, borderaxespad=0.1, labelspacing=0.25,
              columnspacing=0.8, handletextpad=0.4)
    S.ygrid(ax)


# =====================================================================================================  T2
def _ref():
    ref = pd.read_csv(SUM / "p206x_p206ref.csv")
    return ref[ref["metric"] == MET]


def t2_forest(ax, comp, show_labels=True, legend=False, cls_line=False):
    """旧 F4a–c：森林图（预训练橙圆、随机青绿方；中位 + 95% CI）。"""
    ref = _ref()
    y = np.arange(len(T2M))[::-1]
    for (mk, _), yy in zip(T2M, y):
        for suf, col, off, mkr in [("", S.C["model"], 0.16, "o"), ("-rand", S.C["random"], -0.16, "s")]:
            r = ref[(ref["model"] == mk + suf) & (ref["compare"] == comp)].iloc[0]
            ax.plot([r["ci_lo"], r["ci_hi"]], [yy + off] * 2, color=col, lw=1.4, solid_capstyle="round")
            ax.plot(r["median"], yy + off, marker=mkr, ms=5, color=col, mec="white", mew=0.5, ls="none")
    ax.set_yticks(y)
    ax.set_yticklabels([m[1] for m in T2M] if show_labels else [])
    ax.set_ylim(-0.7, len(T2M) - 0.3)
    ax.axvline(0, color=S.INK2, lw=0.6, ls=(0, (2, 2)))
    hgrid(ax)
    ax.set_xlabel("Δ Spearman ρ (median, 95% CI)", labelpad=2)
    if cls_line:
        m = pd.read_csv(P206 / "metrics.csv")
        m = m[m["metric"] == MET].pivot_table(index="subject", columns=["model", "feature_set"], values="value")
        cls_gain = float((m[("baseline", "B0+B2")] - m[("baseline", "B0")]).median())
        ax.axvline(cls_gain, color=S.C["classical"], lw=1.4)
        ax.text(cls_gain + 0.004, len(T2M) - 0.4, f"Classical\nconnectivity\n+{cls_gain:.2f}", color=S.INK,
                fontsize=S.ANN, va="top", ha="left")
    if legend:
        ax.plot([], [], marker="o", color=S.C["model"], ms=5, lw=1.4, label="Pretrained")
        ax.plot([], [], marker="s", color=S.C["random"], ms=5, lw=1.4, label="Random init.")
        ax.legend(frameon=False, loc="lower left", handlelength=1.6, borderaxespad=0.1)


def t2_readouts(ax, rng):
    """旧 F4d：8 种读法（P206x）+ P208 微调。"""
    ref = _ref()
    px = pd.read_csv(SUM / "p206x_all.csv")
    px = px[(px["metric"] == MET) & (px["compare"] == "B0+M − B0+B2") & ~px["model"].str.contains("rand")]
    rows = [("P206", "Main (last layer, PCA 32)"), ("R1_tok", "Token connectivity"), ("R2_first", "Early layer"),
            ("R2_mid", "Middle layer"), ("R3_npc8", "PCA 8"), ("R3_npc16", "PCA 16"), ("R3_npc64", "PCA 64"),
            ("R3_npc128", "PCA 128"), ("R4_gbt", "Gradient-boosted head")]
    ylabs = []
    for yy, (chk, lab) in enumerate(rows):
        src = ref[ref["compare"] == "B0+M − B0+B2"] if chk == "P206" else px[px["check"] == chk]
        src = src[src["model"].isin([mm for mm, _ in T2M])]
        v = src["median"].values
        ax.scatter(v, np.full(len(v), -yy) + (rng.random(len(v)) - 0.5) * 0.25, s=16, color=S.C["model"],
                   alpha=0.85, lw=0.3, edgecolor="white", zorder=3)
        ylabs.append(lab)
    p8 = pd.read_csv(SUM / "p208_group.csv")
    p8 = p8[(p8["metric"] == MET) & (p8["compare"] == "模型 − 同一头接经典")]
    yy = len(rows) + 0.4
    for mode in ("A", "B"):
        for var, col, mkr in [("mvpformer_s", S.C["model"], "o"), ("mvpformer_s-rand", S.C["random"], "s")]:
            r = p8[(p8["mode"] == mode) & (p8["variant"] == var)].iloc[0]
            off = 0.14 if mkr == "o" else -0.14
            ax.plot([r["ci_lo"], r["ci_hi"]], [-yy + off] * 2, color=col, lw=1.4)
            ax.plot(r["median"], -yy + off, marker=mkr, ms=4.6, color=col, mec="white", mew=0.5)
        ylabs.append("MVPFormer-S, cross-patient FT" if mode == "A" else "MVPFormer-S, within-patient FT")
        yy += 1
    ticks = [-i for i in range(len(rows))] + [-(len(rows) + 0.4), -(len(rows) + 1.4)]
    ax.set_yticks(ticks)
    ax.set_yticklabels(ylabs)
    ax.axhline(-(len(rows) - 0.3), color=S.GRID, lw=0.9)
    ax.axvline(0, color=S.INK2, lw=0.6, ls=(0, (2, 2)))
    ax.set_xlim(-0.16, 0.02)
    ax.set_xlabel("Model − classical, Δρ (median)", labelpad=2)
    hgrid(ax)
    ax.scatter([], [], s=16, color=S.C["model"], label="Pretrained (one dot per model)")
    ax.plot([], [], marker="s", color=S.C["random"], ms=4.6, lw=1.4, label="Random init.")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.4, -0.2), ncol=2, handlelength=1.4,
              borderaxespad=0.0, columnspacing=1.0)


def t2_datacurve(ax):
    """旧 F4e：P214 数据量曲线，曲线末端直接标模型名。"""
    g = pd.read_csv(P214 / "group.tsv", sep="\t")
    g = g[g["metric"] == MET]
    ends = []
    for mk, name in T2M:
        d = g[g["model"] == mk]
        lo = {c.split("Δ(")[2].split("%")[0]: v for c, v in zip(d["compare"], d["med_delta_lo"])}
        xs = [25, 50, 75, 100]
        ys = [lo["25"], lo["50"], lo["75"], d["med_delta_100"].iloc[0]]
        ax.plot(xs, ys, marker="o", ms=3.6, lw=1.3, color=S.C["model"], mec="white", mew=0.4)
        ends.append((ys[-1], name))
    ends.sort()
    lab_y = []
    for yv, _ in ends:
        lab_y.append(yv if not lab_y else max(yv, lab_y[-1] + 0.0115))
    for (yv, name), yl in zip(ends, lab_y):
        ax.text(103, yl, name, fontsize=S.ANN, va="center", ha="left", color=S.INK)
    ax.axhline(0, color=S.INK2, lw=0.6, ls=(0, (2, 2)))
    ax.set_xticks([25, 50, 75, 100])
    ax.set_xlim(20, 132)
    ax.spines["bottom"].set_bounds(25, 100)
    ax.set_ylim(-0.165, 0.01)
    ax.set_xlabel("Training data (%)", labelpad=2)
    ax.set_ylabel("Model − connectivity, Δρ (median)")
    S.ygrid(ax)


def t2_mayo(ax):
    """旧 F4f：Mayo 外部复验。超出横轴的逐患者点钉在边上画箭头。"""
    ref = _ref()
    mt = pd.read_csv(OUT / "p216/summary/p216_tests.csv")
    mt = mt[(mt["metric"] == MET) & (mt["comp"] == "B0+M − B0+B2") & (mt["group"] == "全部")]
    sd = pd.read_csv(OUT / "p216/summary/p216_subject_diffs.csv")
    sd = sd[(sd["metric"] == MET) & (sd["comp"] == "B0+M − B0+B2")]
    y = np.arange(len(T2M))[::-1]
    XL = XL_MAYO
    for (mk, name), yv in zip(T2M, y):
        r = ref[(ref["model"] == mk) & (ref["compare"] == "B0+M − B0+B2")].iloc[0]
        ax.plot([r["ci_lo"], r["ci_hi"]], [yv + 0.18] * 2, color=S.C["model"], lw=1.4)
        ax.plot(r["median"], yv + 0.18, marker="o", ms=5, color=S.C["model"], mec="white", mew=0.5)
        q = mt[mt["model"] == mk].iloc[0]
        pts = sd[sd["model"] == mk]
        for mod, mkr in [("SEEG", "D"), ("ECoG", "v")]:
            pp = pts[pts["modality"] == mod]["diff"].values
            inr = (pp >= XL[0]) & (pp <= XL[1])
            ax.scatter(pp[inr], np.full(inr.sum(), yv - 0.2), s=10, marker=mkr, color=S.C["model"], alpha=0.35,
                       lw=0, zorder=2)
            for v in pp[~inr]:
                ax.scatter(XL[0] + 0.007 if v < XL[0] else XL[1] - 0.007, yv - 0.2, s=16,
                           marker="<" if v < XL[0] else ">", color=S.C["model"], alpha=0.6, lw=0, zorder=2,
                           clip_on=False)
        ax.plot([q["ci_lo"], q["ci_hi"]], [yv - 0.2] * 2, color=S.INK, lw=1.4, zorder=4)
        ax.plot(q["median"], yv - 0.2, marker="D", ms=4.6, color="white", mec=S.INK, mew=1.1, zorder=5)
        ax.text(1.02, yv, f"{q['q']:.2f}", transform=ax.get_yaxis_transform(), fontsize=S.ANN, va="center",
                ha="left")
    ax.text(1.02, len(T2M) - 0.4, "q (Mayo)", transform=ax.get_yaxis_transform(), fontsize=S.ANN, va="center",
            ha="left")
    ax.set_yticks(y)
    ax.set_yticklabels([m[1] for m in T2M])
    ax.set_ylim(-0.6, len(T2M) + 0.55)
    ax.axvline(0, color=S.INK2, lw=0.6, ls=(0, (2, 2)))
    ax.set_xlim(*XL)
    ax.set_xlabel("(Distance + model) − (distance + connectivity), Δρ", labelpad=2)
    hgrid(ax)
    ax.plot([], [], marker="o", color=S.C["model"], ms=5, lw=1.4, label="UMCU (n = 73)")
    ax.plot([], [], marker="D", color=S.INK, mfc="white", ms=4.6, lw=1.4, label="Mayo (n = 11)")
    ax.legend(frameon=False, loc="upper left", ncol=2, handlelength=1.6, borderaxespad=0.0, columnspacing=1.0)


# =====================================================================================================  余量
def _wide(path):
    m = pd.read_csv(path / "metrics.csv")
    m = m[m["metric"] == MET]
    m = m.assign(key=np.where(m["model"] == "ceiling", "ceiling", m["feature_set"]))
    return m.pivot_table(index="subject", columns="key", values="value")


def hr_ladder(ax):
    """旧 F5a：余量阶梯。条长 = 患者中位；Δ = 逐患者差的中位。"""
    w210, w212 = _wide(P210), _wide(P212)
    both = w210.join(w212[["B3+B4"]], how="left")
    steps = [("Distance", "B0", None, S.C["trivial"]),
             ("+ receiver prior + connectivity", "B3", "B0", S.C["classical"]),
             ("+ structural and stimulation priors", "B3+S", "B3", S.C["trivial"]),
             ("+ linear response", "B3+B4", "B3", S.C["linresp"]),
             ("Ceiling (split-half)", "ceiling", None, S.C["ceiling"])]
    y = np.arange(len(steps))[::-1]
    for (lab, key, ref, col), yy in zip(steps, y):
        v = both[key].median()
        if ref is None:
            ax.barh(yy, v, height=0.58, color=col)
            ax.text(v + 0.01, yy, f"{v:.3f}", va="center", fontsize=S.ANN)
        else:
            base = both[ref].median()
            inc = float((both[key] - both[ref]).median())
            ax.barh(yy, base, height=0.58, color=S.GRID)
            ax.barh(yy, max(v - base, 0.003), left=base, height=0.58, color=col)
            ax.text(max(v, base) + 0.01, yy, f"{v:.3f}  (Δ {inc:+.3f})", va="center", fontsize=S.ANN)
    head = float((both["ceiling"] - both["B3"]).median())
    b3 = both["B3"].median()
    ya = y[-1] + 0.5
    ax.annotate("", xy=(both["ceiling"].median(), ya), xytext=(b3, ya),
                arrowprops=dict(arrowstyle="<->", color=S.INK, lw=0.8, shrinkA=0, shrinkB=0))
    ax.text(both["ceiling"].median() + 0.015, ya, f"ceiling − all baselines = {head:.2f}", va="center", fontsize=S.ANN)
    ax.set_yticks(y)
    ax.set_yticklabels([s[0] for s in steps])
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("Spearman ρ, patient median (n = 73)", labelpad=2)
    hgrid(ax)


def hr_varshare(ax):
    """旧 F5b：P211 方差份额。"""
    g = pd.read_csv(P211 / "group.tsv", sep="\t")
    g = g[(g["variant"] == "main") & (g["bin"] == "all")].set_index("quantity")
    parts = [("share_pair", "Stimulation site"), ("share_run", "Run / session"), ("share_recv", "Recording site"),
             ("share_interaction", "Site × site\ninteraction")]
    yb = np.arange(len(parts))[::-1]
    for (k, lab), yy in zip(parts, yb):
        r = g.loc[k]
        col = S.C["ceiling"] if k == "share_interaction" else S.C["trivial"]
        ax.barh(yy, r["median"], height=0.58, color=col)
        ax.plot([r["ci_lo"], r["ci_hi"]], [yy, yy], color=S.INK, lw=1.0)
        ax.text(max(r["ci_hi"], r["median"]) + 0.02, yy, f"{r['median']:.2f}", va="center", fontsize=S.ANN)
    ax.set_yticks(yb)
    ax.set_yticklabels([p[1] for p in parts])
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("Share of repeatable residual variance\n(patient median, 95% CI)", labelpad=2)
    hgrid(ax)


def hr_b4(ax, rng):
    """旧 F5c：B4 逐患者。"""
    w212 = _wide(P212)
    gq = pd.read_csv(P212 / "group.tsv", sep="\t")
    gq = gq[gq["metric"] == MET].set_index("compare")
    items = [("B0+B2", "B0", "Connectivity\nover distance", S.C["classical"], None),
             ("B0+B4", "B0", "Linear resp.\nover distance", S.C["linresp"], "B0+B4 − B0"),
             ("B3+B4", "B3", "Linear resp. over\nall baselines", S.C["linresp"], "B3+B4 − B3")]
    for k, (aa, bb, lab, col, key) in enumerate(items):
        d = (w212[aa] - w212[bb]).dropna()
        m = S.strip(ax, k, d, col, rng, size=7, alpha=0.6)
        txt = f"{m:+.3f}"
        if key is not None:
            q = gq.loc[key, "q"]
            txt += "\nq = " + f"{q:.0e}".replace("e-0", "e−").replace("e-", "e−")
        S.top_label(ax, k, txt)
    ax.axhline(0, color=S.INK2, lw=0.6, ls=(0, (2, 2)))
    ax.set_xticks(range(len(items)))
    ax.set_xticklabels([it[2] for it in items])
    ax.set_xlim(-0.6, len(items) - 0.4)
    ax.set_ylim(-0.12, 0.45)
    ax.set_ylabel("Δ Spearman ρ (per patient)")
    S.ygrid(ax)


def sim_h(ax):
    """旧 F5d：模拟，Δ 随 h。"""
    sg = pd.read_csv(P213 / "group.tsv", sep="\t")
    sg = sg[(sg["metric"] == MET) & (sg["amount"] == "real") & sg["sens"].isna()]
    for comp, mk in [("B0+B4 − B0", "o"), ("B3+B4 − B3", "s")]:
        for noise, ls, alpha in [("low", "-", 1.0), ("high", "--", 0.6)]:
            d = sg[(sg["compare"] == comp) & (sg["noise"] == noise)].sort_values("h")
            ax.plot(d["h"], d["median"], ls=ls, marker=mk, ms=4, lw=1.4, color=S.C["linresp"], alpha=alpha,
                    mec="white", mew=0.4)
    ax.axhline(0, color=S.INK2, lw=0.6, ls=(0, (2, 2)))
    yb = sg[(sg["compare"] == "B0+B4 − B0") & (sg["noise"] == "low") & (sg["h"] == 1.0)]["median"].iloc[0]
    ax.text(1.03, yb, "Linear resp.\nover distance", fontsize=S.ANN, va="center", ha="left")
    ax.text(1.03, -0.032, "Linear resp. over\nall baselines", fontsize=S.ANN, va="center", ha="left")
    ax.plot([], [], color=S.INK2, ls="-", label="Low obs. noise")
    ax.plot([], [], color=S.INK2, ls="--", label="High obs. noise")
    ax.legend(frameon=False, loc="upper right", handlelength=2.2, borderaxespad=0.1)
    ax.set_xlim(-0.05, 1.45)
    ax.spines["bottom"].set_bounds(0, 1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_ylim(-0.065, 0.36)
    ax.set_xlabel("Hidden-pathway fraction h", labelpad=2)
    ax.set_ylabel("Δ Spearman ρ (median, n = 20)")
    S.ygrid(ax)


def sim_bars(ax):
    """旧 F5e：h = 0 时 B0、估计 / 理论 B0 + B4、神谕。返回达成比例。"""
    pc = pd.read_csv(PC1, sep="\t")
    r = pc[(pc["cond"] == "h0.00_real_low") & (pc["metric"] == MET)].iloc[0]
    bars = [("Distance", r["B0"], S.C["trivial"]), ("+ linear resp.\n(estimated)", r["est"], S.C["linresp"]),
            ("+ linear resp.\n(theoretical)", r["theory"], S.C["linresp"]), ("Oracle", r["O"], S.C["ceiling"])]
    for k, (lab, v, col) in enumerate(bars):
        th = "theoretical" in lab
        ax.bar(k, v, width=0.62, color=col, alpha=0.55 if th else 1.0, hatch="////" if th else None,
               edgecolor="white", lw=0)
        ax.text(k, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=S.ANN)
    ax.set_xticks(range(len(bars)))
    ax.set_xticklabels([b[0] for b in bars])
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Spearman ρ (median, n = 20)")
    S.ygrid(ax)
    return r["ratio"]


# =====================================================================================================  方法学
def _cat_color(label):
    if label.startswith("random"):
        return S.C["random"]
    if label.startswith("classical"):
        return S.C["classical"]
    if label.startswith("prev"):
        return S.C["trivial"]
    return S.C["model"]


NICE = {"classical_W1": "Classical 1 s", "classical_W4": "Classical 4 s", "reve_W1": "REVE 1 s", "reve_W4": "REVE 4 s",
        "labram_W1": "LaBraM 1 s", "labram_W4": "LaBraM 4 s", "cbramod_W1": "CBraMod 1 s",
        "cbramod_W4": "CBraMod 4 s", "reve_c4_W4": "REVE 4 s (M1 pool)", "random_reve_W4": "Random REVE",
        "random_labram_W4": "Random LaBraM", "random_cbramod_W4": "Random CBraMod", "prev1": "Previous MEP",
        "classical_W4_prev1": "Classical + prev."}


def me_null(ax):
    """旧 F6a：置换零分布均值 vs 每 block 试验数。"""
    nm = pd.read_csv(SUM / "f7_t1_nullmean.csv")
    nm = nm[nm["target"] == "y_cont"]
    for ds, mk in [("D1", "o"), ("D4", "^")]:
        d = nm[nm["ds"] == ds]
        ax.scatter(d["tpb"], d["mean"], s=22, marker=mk, color=S.C["ceiling"], alpha=0.8, lw=0.4,
                   edgecolor="white", label=f"{ {'D1': 'TMS-1', 'D4': 'TMS-2'}[ds]} (n = {len(d)})")
    rho_all, p_all = spearmanr(nm["tpb"], nm["mean"])
    d4 = nm[nm["ds"] == "D4"]
    rho4, p4 = spearmanr(d4["tpb"], d4["mean"])
    ax.axhline(0, color=S.INK2, lw=0.6, ls=(0, (2, 2)))
    ax.text(0.03, 0.97, f"ρ = {rho_all:+.2f} (all, p = {p_all:.3f})\nρ = {rho4:+.2f} (TMS-2, p = {p4:.3f})",
            transform=ax.transAxes, fontsize=S.ANN, va="top")
    ax.set_xlabel("Trials per CV block", labelpad=2)
    ax.set_ylabel("Permutation-null mean ρ")
    ax.set_ylim(-0.1, 0.04)
    ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(1.0, 0.8), handletextpad=0.2, borderaxespad=0.1)
    S.ygrid(ax)


def me_q(ax):
    """旧 F6b：相对 0 vs 相对置换均值的 q。"""
    mb = pd.read_csv(SUM / "f7_t1_methods.csv")
    mb = mb[(mb["part"] == "2b") & (mb["target"] == "y_cont")].copy()
    mb = mb.iloc[::-1].reset_index(drop=True)
    for i, r in mb.iterrows():
        x0, x1 = -np.log10(r["q_raw"]), -np.log10(r["q_gain"])
        col = _cat_color(r["label"])
        ax.plot([x0, x1], [i, i], color=S.GRID, lw=2.0, zorder=1, solid_capstyle="round")
        ax.scatter(x0, i, s=24, facecolor="white", edgecolor=col, lw=1.1, zorder=3)
        ax.scatter(x1, i, s=24, color=col, lw=0, zorder=4)
    ax.axvline(-np.log10(0.05), color=S.INK2, lw=0.6, ls=(0, (2, 2)))
    ax.text(-np.log10(0.05) + 0.06, len(mb) - 0.3, "q = 0.05", fontsize=S.ANN, va="center")
    ax.set_yticks(range(len(mb)))
    ax.set_yticklabels([NICE[x] for x in mb["label"]])
    ax.set_ylim(-0.6, len(mb) + 0.3)
    ax.set_xlabel("−log10 q (TMS-1 + TMS-2 pooled)", labelpad=2)
    ax.scatter([], [], s=24, facecolor="white", edgecolor=S.INK2, lw=1.1, label="vs. 0")
    ax.scatter([], [], s=24, color=S.INK2, label="vs. permutation mean")
    ax.legend(frameon=False, loc="center right", bbox_to_anchor=(1.0, 0.3), handletextpad=0.2, borderaxespad=0.1)
    hgrid(ax)


def me_window(ax):
    """旧 F6c：窗口混杂（D1 逐被试计数）。"""
    m1 = pd.read_csv(SUM / "f7_t1_methods.csv")
    m1 = m1[(m1["part"] == "1a") & (m1["ds"] == "D1")]
    names = {"reve": "REVE", "labram": "LaBraM", "cbramod": "CBraMod"}
    x = np.arange(len(m1))
    ax.bar(x - 0.19, m1["cls_W1_not"], width=0.36, color=S.C["classical"], alpha=0.4, label="vs. classical 1 s")
    ax.bar(x + 0.19, m1["cls_W4_not"], width=0.36, color=S.C["classical"], label="vs. classical 4 s")
    for xi, (v1, v4) in enumerate(zip(m1["cls_W1_not"], m1["cls_W4_not"])):
        ax.text(xi - 0.19, v1 + 0.1, f"{int(v1)}", ha="center", va="bottom", fontsize=S.ANN)
        ax.text(xi + 0.19, v4 + 0.1, f"{int(v4)}", ha="center", va="bottom", fontsize=S.ANN)
    ax.set_xticks(x)
    ax.set_xticklabels([names[mm] for mm in m1["model"]])
    ax.set_ylim(0, 6.2)
    ax.set_ylabel("TMS-1 subjects: model (4 s)\nsignificant, classical not")
    ax.legend(frameon=False, loc="upper left", handlelength=1.2, borderaxespad=0.1)
    S.ygrid(ax)


def me_p117(fig, spec):
    """旧 F6d：P117 敏感性，2 × 2 个小格。返回左上的 ax。"""
    pc = pd.read_csv(SUM / "p117_compare.csv")
    pc = pc[pc["target"] == "y_cont"]
    variants = [("main", "Main"), ("nd", "No detrend"), ("ql", "Looser QC"), ("qt", "Stricter QC")]
    concl = [("①", "(1) Model ≤ classical", lambda r: r["kind"] == "paired" and "classical" in str(r["b"])
              and r["a"] != "reve_c4_W4"),
             ("②", "(2) Prev. MEP > classical", lambda r: True),
             ("③", "(3) EEG over history", lambda r: True),
             ("④", "(4) Pretrained > random", lambda r: True)]
    # 第一行留空，放整个小图的标题与说明（由调用方写）
    gd = spec.subgridspec(3, 2, wspace=0.12, hspace=0.62, height_ratios=[0.16, 1, 1])
    first = None
    for i, (c, title, keep) in enumerate(concl):
        ax = fig.add_subplot(gd[1 + i // 2, i % 2])
        d = pc[(pc["concl"] == c)]
        d = d[d.apply(keep, axis=1)]
        rng = np.random.default_rng(i)
        for k, (v, _) in enumerate(variants):
            dv = d[d["variant"] == v]
            for _, r in dv.iterrows():
                col = _cat_color(r["a"]) if c != "③" else S.C["classical"]
                jit = (rng.random() - 0.5) * 0.3
                sig = r["q"] < 0.05
                ax.scatter(k + jit, r["Z"], s=18, facecolor=col if sig else "white", edgecolor=col, lw=0.9,
                           zorder=3)
            nsig = int((dv["q"] < 0.05).sum())
            ax.text(k, 0.985, f"{nsig}/{len(dv)}", transform=ax.get_xaxis_transform(), ha="center", va="top",
                    fontsize=S.ANN)
        ax.axhline(0, color=S.INK2, lw=0.6, ls=(0, (2, 2)))
        ax.set_xticks(range(len(variants)))
        ax.set_xticklabels([v[1] for v in variants] if i >= 2 else [], rotation=35, ha="right",
                           rotation_mode="anchor")
        ax.set_xlim(-0.6, len(variants) - 0.4)
        ax.set_ylim(-4.2, 6.6)
        ax.set_yticks([-4, -2, 0, 2, 4])
        ax.set_title(title, loc="left", fontsize=S.ANN, pad=3)
        S.ygrid(ax)
        if i % 2 == 0:
            ax.set_ylabel("Pooled Z")
        else:
            ax.tick_params(labelleft=False)
        if first is None:
            first = ax
    return first


# =====================================================================================================  补充 T2
def _grid(ax, px, ref, suffix, show_y, show_x=True):
    READ = [("P206", "Main"), ("R1_tok", "Token conn."), ("R2_first", "Early layer"), ("R2_mid", "Mid layer"),
            ("R3_npc8", "PCA 8"), ("R3_npc16", "PCA 16"), ("R3_npc64", "PCA 64"), ("R3_npc128", "PCA 128"),
            ("R4_gbt", "GBT head")]
    mat = np.full((len(T2M), len(READ)), np.nan)
    qm = np.full_like(mat, np.nan)
    for i, (mk, _) in enumerate(T2M):
        for j, (chk, _) in enumerate(READ):
            if chk == "P206":
                r = ref[(ref["model"] == mk + suffix)]
                if len(r):
                    mat[i, j] = r["median"].iloc[0]
                    qm[i, j] = r["p"].iloc[0]
            else:
                r = px[(px["check"] == chk) & (px["model"] == mk + suffix)]
                if len(r):
                    mat[i, j] = r["median"].iloc[0]
                    qm[i, j] = r["q_all"].iloc[0]
    cmap = LinearSegmentedColormap.from_list("g", ["#4a4a4a", "#f4f4f4"])
    ax.imshow(mat, cmap=cmap, vmin=-0.16, vmax=0.0, aspect="auto")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            if np.isfinite(mat[i, j]):
                v = mat[i, j]
                ax.text(j, i, f"{v:.2f}".replace("-", "−"), ha="center", va="center", fontsize=S.ANN,
                        color="white" if v < -0.09 else S.INK, fontweight="bold" if qm[i, j] >= 0.05 else "normal")
            else:
                ax.text(j, i, "n/a", ha="center", va="center", fontsize=S.ANN, color=S.INK2)
    ax.set_xticks(range(len(READ)))
    ax.set_xticklabels([r[1] for r in READ] if show_x else [], rotation=30, ha="right", rotation_mode="anchor")
    ax.set_yticks(range(len(T2M)))
    ax.set_yticklabels([m[1] for m in T2M] if show_y else [])
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)


def s_readout_grid(fig, spec):
    """旧 S1a：P206x 读法网格（预训练 / 随机）。返回左边的 ax。"""
    px = pd.read_csv(SUM / "p206x_all.csv")
    px = px[(px["metric"] == MET) & (px["compare"] == "B0+M − B0+B2")]
    ref = pd.read_csv(SUM / "p206x_p206ref.csv")
    ref = ref[(ref["metric"] == MET) & (ref["compare"] == "B0+M − B0+B2")]
    # 上下叠放（双栏宽下每格够放 8 pt 数字）
    gd = spec.subgridspec(2, 1, hspace=0.18)
    ax0 = fig.add_subplot(gd[0])
    _grid(ax0, px, ref, "", True, show_x=False)
    ax0.set_title("Pretrained", loc="left", fontsize=9)
    ax1 = fig.add_subplot(gd[1])
    _grid(ax1, px, ref, "-rand", True)
    ax1.set_title("Random initialization", loc="left", fontsize=9)
    return ax0


def s_p208(ax):
    """旧 S1b：P208 细节。"""
    p8 = pd.read_csv(SUM / "p208_group.csv")
    p8 = p8[p8["metric"] == MET]
    rows = [("模型 − 同一头接经典", "mvpformer_s", "Fine-tuned − classical\n(same head)"),
            ("模型 − 同一头接经典", "mvpformer_s-frozen", "Frozen − classical\n(same head)"),
            ("模型 − 同一头接经典", "zero", "Distance only − classical\n(same head)"),
            ("微调 − frozen（微调在冻结表征之上）", "mvpformer_s", "Fine-tuned − frozen"),
            ("frozen − zero（冻结表征在距离之外）", "mvpformer_s-frozen", "Frozen − distance only"),
            ("同一头接经典 − B3（线性头）", "classical", "Classical: same head\n− linear model")]
    yt = []
    for y, (cmp, var, lab) in enumerate(rows):
        for mode, off, mk in [("A", 0.18, "o"), ("B", -0.18, "s")]:
            for rnd, col, dx in [("", S.C["model"], 0.0), ("-rand", S.C["random"], -0.1)]:
                if var in ("zero", "classical") and rnd:
                    continue
                v = var if var in ("zero", "classical") else var + rnd
                if var == "mvpformer_s-frozen":
                    v = "mvpformer_s-rand-frozen" if rnd else var
                r = p8[(p8["mode"] == mode) & (p8["variant"] == v) & (p8["compare"] == cmp)]
                if not len(r):
                    continue
                r = r.iloc[0]
                c = col if var not in ("zero", "classical") else (S.C["trivial"] if var == "zero" else S.C["classical"])
                yy = -y + off + dx
                ax.plot([r["ci_lo"], r["ci_hi"]], [yy, yy], color=c, lw=1.3)
                ax.plot(r["median"], yy, marker=mk, ms=4.2, color=c, mec="white", mew=0.4)
        yt.append(-y)
    ax.set_yticks(yt)
    ax.set_yticklabels([r[2] for r in rows])
    ax.axvline(0, color=S.INK2, lw=0.6, ls=(0, (2, 2)))
    ax.set_xlabel("Δ Spearman ρ (median, 95% CI)", labelpad=2)
    ax.plot([], [], marker="o", color=S.INK2, ls="none", ms=4.2, label="Cross-patient")
    ax.plot([], [], marker="s", color=S.INK2, ls="none", ms=4.2, label="Within-patient")
    ax.plot([], [], color=S.C["model"], lw=1.6, label="Pretrained")
    ax.plot([], [], color=S.C["random"], lw=1.6, label="Random init.")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=4, handlelength=1.2,
              borderaxespad=0.0, columnspacing=0.8, handletextpad=0.3)
    ax.set_ylim(-len(rows) + 0.4, 0.6)
    ax.set_xlim(-0.16, 0.16)
    hgrid(ax)


def s_p4(ax):
    """旧 S1c：P4 敏感性。"""
    g = pd.concat([pd.read_csv(r / "group.tsv", sep="\t") for r in P4RUNS])
    g = g[(g["family"] == True) & (g["metric"] == MET)]  # noqa: E712
    vars_ = [("n1tight", "N1 threshold +0.5 SD"), ("n1loose", "N1 threshold −0.5 SD"),
             ("distnear", "Nearest-contact distance"), ("tail25", "Obs. tail 2.5 s"), ("tail30", "Obs. tail 3.0 s")]
    rng = np.random.default_rng(3)
    for k, (v, lab) in enumerate(vars_):
        d = g[g["variant"] == v]
        mm = d[d["model"] != "baseline"]
        ax.scatter(mm["median"], np.full(len(mm), -k) + (rng.random(len(mm)) - 0.5) * 0.3, s=18,
                   color=S.C["model"], lw=0.3, edgecolor="white", zorder=3)
        bb = d[d["model"] == "baseline"]
        ax.scatter(bb["median"], np.full(len(bb), -k), s=22, marker="D", color=S.C["classical"], lw=0.3,
                   edgecolor="white", zorder=3)
        ax.text(1.02, -k, f"{int((d['q_family'] < 0.05).sum())}/{len(d)}", transform=ax.get_yaxis_transform(),
                fontsize=S.ANN, va="center", ha="left")
    ax.text(1.02, 0.6, "q < 0.05", transform=ax.get_yaxis_transform(), fontsize=S.ANN, va="center", ha="left")
    ax.set_yticks([-k for k in range(len(vars_))])
    ax.set_yticklabels([v[1] for v in vars_])
    ax.set_ylim(-len(vars_) + 0.5, 0.9)
    ax.axvline(0, color=S.INK2, lw=0.6, ls=(0, (2, 2)))
    ax.set_xlim(-0.15, 0.17)
    ax.set_xlabel("Δ Spearman ρ (median)", labelpad=2)
    ax.scatter([], [], s=18, color=S.C["model"], label="Model − connectivity")
    ax.scatter([], [], s=22, marker="D", color=S.C["classical"], label="All baselines − distance")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.17), ncol=2, handletextpad=0.2,
              borderaxespad=0.0, columnspacing=1.0)
    hgrid(ax)


def s_p215_readout(ax):
    """旧 S1d：P215-T2 读出 R²。"""
    ro = pd.read_csv(P215 / "readout.csv")
    per = ro.groupby(["model", "target", "subject"])["r2"].median().reset_index()
    for i, (mk, _) in enumerate(T2M):
        for tgt, col, off in [("B2", S.C["classical"], -0.17), ("B4", S.C["linresp"], 0.17)]:
            v = per[(per["model"] == mk) & (per["target"] == tgt)]["r2"]
            q1, md, q3 = np.percentile(v, [25, 50, 75])
            ax.plot([i + off, i + off], [q1, q3], color=col, lw=1.5)
            ax.plot(i + off, md, marker="o", ms=5, color=col, mec="white", mew=0.4)
    ax.set_xticks(range(len(T2M)))
    ax.set_xticklabels([m[1] for m in T2M], rotation=30, ha="right", rotation_mode="anchor")
    ax.axhline(0, color=S.INK2, lw=0.6, ls=(0, (2, 2)))
    ax.set_ylabel("Readout R² from embedding\n(patient median, IQR)")
    ax.plot([], [], marker="o", color=S.C["classical"], ms=5, lw=1.5, label="Connectivity")
    ax.plot([], [], marker="o", color=S.C["linresp"], ms=5, lw=1.5, label="Linear response")
    ax.legend(frameon=False, loc="upper left", handlelength=1.4, borderaxespad=0.1)
    ax.set_ylim(-0.05, 0.85)
    S.ygrid(ax)


def s_p215_partition(ax):
    """旧 S1e：P215-T2 距离之上的方差分解。"""
    pw = pd.read_csv(P215 / "partition_wide.csv")
    parts = [("共同", "Shared", S.C["ceiling"]), ("B2独有", "Connectivity unique", S.C["classical"]),
             ("M独有", "Model unique", S.C["model"])]
    w = 0.26
    for i, (mk, _) in enumerate(T2M):
        d = pw[pw["model"] == mk]
        for k, (col, lab, c) in enumerate(parts):
            ax.bar(i + (k - 1) * w, d[col].median(), width=w * 0.92, color=c, label=lab if i == 0 else None)
    ax.set_xticks(range(len(T2M)))
    ax.set_xticklabels([m[1] for m in T2M], rotation=30, ha="right", rotation_mode="anchor")
    ax.axhline(0, color=S.INK2, lw=0.6)
    ax.set_ylabel("Gain above distance, Δρ\n(patient median)")
    ax.set_ylim(-0.03, 0.125)
    ax.legend(frameon=False, loc="upper right", handlelength=1.0, borderaxespad=0.1)
    S.ygrid(ax)


# =====================================================================================================  补充 T1
BANDS = [("theta", "θ"), ("mu", "μ"), ("beta", "β"), ("gamma", "γ")]


def s_t1_readout(ax):
    """旧 S2a：P215-T1 嵌入读出局部功率（W4，D1 + D4 被试中位）。"""
    ro = pd.read_csv(SUM / "p215t1_readout.csv")
    ro = ro[ro["window"] == "W4"]
    w = 0.13
    for j, (mk, name, mkr) in enumerate(T1M):
        for pre, col, sgn in [(mk, S.C["model"], -1), (f"random_{mk}_s0", S.C["random"], 1)]:
            for b, (band, _) in enumerate(BANDS):
                v = ro[(ro["model"] == pre) & (ro["feature"] == f"loc_W4_{band}")]["r2"]
                x = b + (j - 1) * 2 * w + sgn * w / 2
                ax.plot(x, v.median(), marker=mkr, ms=5, color=col, mec="white", mew=0.4, ls="none")
    ax.axhline(0, color=S.INK2, lw=0.6, ls=(0, (2, 2)))
    ax.set_xticks(range(len(BANDS)))
    ax.set_xticklabels([f"{b[1]} power" for b in BANDS])
    ax.set_ylabel("Readout R² (subject median)")
    for mk, name, mkr in T1M:
        ax.plot([], [], marker=mkr, color=S.INK2, ls="none", ms=5, label=name)
    ax.plot([], [], marker="o", color=S.C["model"], ls="none", ms=5, label="Pretrained")
    ax.plot([], [], marker="o", color=S.C["random"], ls="none", ms=5, label="Random init.")
    ax.legend(frameon=False, ncol=2, loc="upper right", handletextpad=0.1, columnspacing=0.8, borderaxespad=0.0)
    ax.set_ylim(-0.2, 0.75)
    S.ygrid(ax)


def s_t1_varpart(ax):
    """旧 S2b：P215-T1 MEP 方差分解（W4）。"""
    vp = pd.read_csv(SUM / "p215t1_varpart.csv")
    vp = vp[vp["window"] == "W4"]
    parts = [("shared", "Shared", S.C["ceiling"]), ("unique_classical", "Classical unique", S.C["classical"]),
             ("unique_model", "Model unique", S.C["model"])]
    bw = 0.26
    for i, (mk, name, _) in enumerate(T1M):
        d = vp[vp["model"] == mk]
        for k, (col, lab, c) in enumerate(parts):
            ax.bar(i + (k - 1) * bw, d[col].median() * 1000, width=bw * 0.92, color=c, label=lab if i == 0 else None)
    ax.axhline(0, color=S.INK2, lw=0.6)
    ax.set_xticks(range(len(T1M)))
    ax.set_xticklabels([m[1] for m in T1M])
    ax.set_ylabel("MEP variance explained\n(R² × 10³, subject median)")
    ax.legend(frameon=False, loc="upper left", handlelength=1.0, borderaxespad=0.0)
    ax.set_ylim(-4.5, 10)
    S.ygrid(ax)


def s_p123(ax):
    """旧 S2e：P123 自相关。"""
    ac = pd.read_csv(SUM / "p123_autocorr.csv")
    for ds, mk in [("d1", "o"), ("d4", "^")]:
        d = ac[ac["dataset"] == ds].groupby("lag")[["yc", "lnraw"]].median()
        ax.plot(d.index, d["lnraw"], marker=mk, ms=4, lw=1.2, color=S.C["trivial"], mec="white", mew=0.4,
                label=f"{ {'d1': 'TMS-1', 'd4': 'TMS-2'}[ds]} raw ln MEP")
        ax.plot(d.index, d["yc"], marker=mk, ms=4, lw=1.4, color=S.C["ceiling"], mec="white", mew=0.4,
                label=f"{ {'d1': 'TMS-1', 'd4': 'TMS-2'}[ds]} detrended")
    ax.axhline(0, color=S.INK2, lw=0.6, ls=(0, (2, 2)))
    ax.set_xlabel("Lag (trials)", labelpad=2)
    ax.set_ylabel("Autocorrelation (subject median)")
    ax.legend(frameon=False, ncol=2, loc="upper right", handlelength=1.1, borderaxespad=0.1, columnspacing=0.6,
              handletextpad=0.3)
    ax.set_ylim(-0.1, 0.6)
    S.ygrid(ax)


def s_p120_all(ax):
    """旧 S2c：P120 全部层 × 池化 × 窗口的合并 Z。"""
    fx = pd.read_csv(SUM / "p120_fixed.csv")
    fx = fx[fx["target"] == "y_cont"]
    for mk, name, mkr in T1M:
        for win, pool, ls in [("W1", "meanpool", ":"), ("W4", "meanpool", "-"), ("W4", "c4", "--")]:
            d = fx[(fx["model"] == mk) & (fx["window"] == win) & (fx["pool"] == pool)].sort_values("layer")
            depth = d["layer"] / d["layer"].max()
            ax.plot(depth, d["diff_Z"], ls=ls, lw=0.9, color=S.C["model"], alpha=0.7)
            sig = d["diff_q"] < 0.05
            ax.scatter(depth[sig], d["diff_Z"][sig], s=11, marker=mkr, color=S.C["model"], lw=0, zorder=3)
    ax.axhline(0, color=S.INK2, lw=0.6, ls=(0, (2, 2)))
    n_all = len(fx)
    n_below = int(((fx["diff_q"] < 0.05) & (fx["diff_Z"] < 0)).sum())
    n_above = int(((fx["diff_q"] < 0.05) & (fx["diff_Z"] > 0)).sum())
    ax.text(0.02, 0.97, f"{n_above}/{n_all} > classical, {n_below}/{n_all} < classical (q < 0.05)",
            transform=ax.transAxes, fontsize=S.ANN, va="top")
    ax.set_ylim(-4.3, 1.6)
    ax.set_xlabel("Relative layer depth", labelpad=2)
    ax.set_ylabel("Model − classical, pooled Z")
    ax.plot([], [], ls=":", color=S.C["model"], label="1 s, mean pool")
    ax.plot([], [], ls="-", color=S.C["model"], label="4 s, mean pool")
    ax.plot([], [], ls="--", color=S.C["model"], label="4 s, M1 pool")
    for mk, name, mkr in T1M:
        ax.scatter([], [], marker=mkr, s=11, color=S.C["model"], label=name)
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.2), handlelength=2.0,
              borderaxespad=0.0, columnspacing=0.8, handletextpad=0.4)
    S.ygrid(ax)
