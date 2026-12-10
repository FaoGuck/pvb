"""F3：T1（TMS → MEP）。上一个 MEP、μ 相位与功率、经典 vs 模型、P120 层扫描、数据量曲线。

数据（本地 out/summary/，只读）：
  a  t1_ceiling_vs_predictors.csv（prev1、classical）+ runs/E119_state_d{1,4}/*/metrics.csv（P119 状态特征）；提升 = 值 − 置换零分布均值
  b  p119_desc_phase.csv（μ 高的一半试验，8 个相位分箱的 MEP 残差，被试中位数）
  c  t1_ceiling_vs_predictors.csv：同窗口“模型 − 经典”逐被试差；q 来自 t1m_main_tests.csv（kind = paired）
  d  p120_fixed.csv（固定层 × 池化，D1 中位提升），基准线 = 经典 W4 D1 中位
  e  p119_curve.csv（D1 中位提升随训练比例），Δ差距 q 来自 p119_tests.csv（P119b）
用法：D:/miniconda/envs/sleep_staging/python.exe -X utf8 pvb/figs/fig3_t1.py
"""
from __future__ import annotations

import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "out"
SUM = OUT / "summary"
MODELS = [("reve", "REVE", "o"), ("labram", "LaBraM", "s"), ("cbramod", "CBraMod", "^")]


def state_gains():
    rows = []
    for ds in ("d1", "d4"):
        f = sorted(glob.glob(str(OUT / f"runs/E119_state_{ds}/*/metrics.csv")))[-1]
        d = pd.read_csv(f)
        d = d[(d["target"] == "y_cont") & (d["frac"] == 1.0)]
        d = d.assign(gain=d["value"] - d["null_mean"])
        rows.append(d[["dataset", "subject", "predictor", "gain"]])
    return pd.concat(rows)


def main():
    S.setup()
    rng = np.random.default_rng(0)
    fig = plt.figure(figsize=(S.W2, 4.9))
    gs = fig.add_gridspec(2, 1, height_ratios=[1, 1], hspace=0.8)
    g0 = gs[0].subgridspec(1, 4, wspace=0.55)
    g1 = gs[1].subgridspec(1, 3, width_ratios=[1.75, 1.75, 1.0], wspace=0.42)
    ax_a = fig.add_subplot(g0[0, :3])
    ax_b = fig.add_subplot(g0[0, 3])
    ax_c = fig.add_subplot(g1[0])
    gd = g1[1].subgridspec(1, 3, wspace=0.12)
    ax_d = [fig.add_subplot(gd[i]) for i in range(3)]
    ax_e = fig.add_subplot(g1[2])

    tp = pd.read_csv(SUM / "t1_ceiling_vs_predictors.csv")
    tp = tp[tp["target"] == "y_cont"]
    st = state_gains()

    # ---- a：历史 vs 生理状态 vs 经典
    items = [("prev1", "Previous MEP", S.C["trivial"], "tp"),
             ("P2_phase_amp", "μ phase × amp.", S.C["linresp"], "st"),
             ("P4_state", "μ/β state", S.C["linresp"], "st"),
             ("classical_W1", "Classical EEG (1 s)", S.C["classical"], "tp"),
             ("P5_state_prev1", "State + prev. MEP", S.C["linresp"], "st")]
    ax = ax_a
    gap = 0.9
    for di, (ds, name) in enumerate([("d1", "D1 (n = 20)"), ("d4", "D4 (n = 12)")]):
        base = di * (len(items) + gap)
        for k, (pred, lab, col, src) in enumerate(items):
            src_df = tp if src == "tp" else st
            v = src_df[(src_df["dataset"] == ds) & (src_df["predictor"] == pred)]["gain"]
            m = S.strip(ax, base + k, v, col, rng, size=5)
            S.top_label(ax, base + k, f"{m:+.2f}")
        ax.text(base + (len(items) - 1) / 2, 1.0, name, transform=ax.get_xaxis_transform(), ha="center",
                va="bottom", fontsize=6.8)
    ticks = [di * (len(items) + gap) + k for di in range(2) for k in range(len(items))]
    ax.set_xticks(ticks)
    ax.set_xticklabels([it[1] for it in items] * 2, fontsize=5.8, rotation=30, ha="right", rotation_mode="anchor")
    ax.axhline(0, color=S.INK2, lw=0.6, ls=(0, (2, 2)))
    ax.set_ylim(-0.15, 0.48)
    ax.set_ylabel("Prediction gain (ρ − perm. mean)")
    ax.set_title("History vs. brain state vs. classical EEG", loc="left", pad=12)
    S.ygrid(ax)
    S.panel_label(ax, "a", x=-0.075)

    # ---- b：μ 相位（μ 高的一半）
    ph = pd.read_csv(SUM / "p119_desc_phase.csv")
    ph = ph[ph["subset"] == "mu_high"]
    centers = -np.pi + np.pi / 8 + np.arange(8) * np.pi / 4
    ax = ax_b
    for ds, ls, mk, lab in [("d1", "-", "o", "D1"), ("d4", "--", "^", "D4")]:
        med = ph[ph["dataset"] == ds][[f"bin{i}" for i in range(8)]].median().values
        ax.plot(np.degrees(centers), med, ls=ls, marker=mk, ms=3.2, lw=1.2, color=S.C["linresp"],
                mec="white", mew=0.4, label=lab)
    ax.axhline(0, color=S.INK2, lw=0.6, ls=(0, (2, 2)))
    ax.set_xticks([-180, -90, 0, 90, 180])
    ax.set_xticklabels(["−180\ntrough", "−90", "0\npeak", "90", "180\ntrough"], fontsize=5.8)
    ax.set_xlabel("μ phase at TMS (deg)", labelpad=1)
    ax.set_ylabel("MEP residual (ln, median)")
    ax.set_title("μ phase, high-μ trials", loc="left", pad=12)
    ax.legend(frameon=False, loc="upper center", ncol=2, handlelength=1.8, borderaxespad=0.1)
    ax.set_ylim(-0.3, 0.42)
    S.ygrid(ax)
    S.panel_label(ax, "b", x=-0.42)

    # ---- c：模型 − 同窗口经典
    tm = pd.read_csv(SUM / "t1m_main_tests.csv")
    tm = tm[(tm["kind"] == "paired") & (tm["target"] == "y_cont")]
    ax = ax_c
    labs = []
    k = 0
    for mkey, mname, _ in MODELS:
        for w in ("W1", "W4"):
            for ds, mk, off in [("d1", "o", -0.17), ("d4", "^", 0.17)]:
                a = tp[(tp["dataset"] == ds) & (tp["predictor"] == f"{mkey}_{w}")].set_index("subject")["gain"]
                b = tp[(tp["dataset"] == ds) & (tp["predictor"] == f"classical_{w}")].set_index("subject")["gain"]
                dv = (a - b.reindex(a.index)).dropna().values
                jit = (rng.random(len(dv)) - 0.5) * 0.18
                ax.scatter(k + off + jit, dv, s=6, marker=mk, color=S.C["model"], alpha=0.75, lw=0.3,
                           edgecolor="white", zorder=3)
                ax.plot([k + off - 0.12, k + off + 0.12], [np.median(dv)] * 2, color=S.INK, lw=1.4, zorder=5,
                        solid_capstyle="round")
            q = tm[(tm["a"] == f"{mkey}_{w}") & (tm["b"] == f"classical_{w}")]["q"].iloc[0]
            S.top_label(ax, k, f"{q:.3f}")
            labs.append(f"{mname} {'1 s' if w == 'W1' else '4 s'}")
            k += 1
    ax.axhline(0, color=S.INK2, lw=0.6, ls=(0, (2, 2)))
    ax.set_xticks(range(len(labs)))
    ax.set_xticklabels(labs, fontsize=5.8, rotation=25, ha="right", rotation_mode="anchor")
    ax.set_xlim(-0.6, len(labs) - 0.4)
    ax.set_ylim(-0.32, 0.4)
    ax.set_yticks([-0.2, -0.1, 0, 0.1, 0.2])
    ax.text(-0.02, 0.985, "q", transform=ax.transAxes, ha="right", va="top", fontsize=6, style="italic")
    ax.set_ylabel("Model − classical gain\n(same window)")
    ax.set_title("Frozen models vs. classical EEG", loc="left", pad=12)
    ax.scatter([], [], marker="o", s=8, color=S.C["model"], label="D1")
    ax.scatter([], [], marker="^", s=8, color=S.C["model"], label="D4")
    ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(1.0, 0.9), ncol=2, handletextpad=0.1, borderaxespad=0.1,
              columnspacing=0.8)
    S.ygrid(ax)
    S.panel_label(ax, "c", x=-0.2)

    # ---- d：P120 层扫描（D1，W4 meanpool），每个模型一个小格
    fx = pd.read_csv(SUM / "p120_fixed.csv")
    fx = fx[(fx["target"] == "y_cont") & (fx["window"] == "W4") & (fx["pool"] == "meanpool")]
    cls = tp[(tp["dataset"] == "d1") & (tp["predictor"] == "classical_W4")]["gain"].median()
    for i, (mkey, mname, mk) in enumerate(MODELS):
        ax = ax_d[i]
        d = fx[fx["model"] == mkey].sort_values("layer")
        ax.plot(d["layer"], d["gain_med_d1"], marker="o", ms=2.0, lw=0.9, color=S.C["model"], mec="white", mew=0.2)
        ax.axhline(cls, color=S.C["classical"], lw=1.1)
        ax.axhline(0, color=S.INK2, lw=0.6, ls=(0, (2, 2)))
        ax.set_ylim(-0.03, 0.17)
        ax.set_xlim(-1, d["layer"].max() + 1)
        ax.set_xticks([0, d["layer"].max()])
        ax.text(0.5, 0.97, mname, transform=ax.transAxes, ha="center", va="top", fontsize=6)
        S.ygrid(ax)
        if i == 1:
            ax.text(0.5, cls + 0.004, "Classical (4 s)", color=S.INK, fontsize=5.6, va="bottom", ha="center",
                    transform=ax.get_yaxis_transform())
        if i == 0:
            ax.set_ylabel("Gain, D1 median")
            ax.set_title("Layer sweep (4 s, mean-pool)", loc="left", pad=12)
            S.panel_label(ax, "d", x=-0.95)
        else:
            ax.tick_params(labelleft=False)
        if i == 1:
            ax.set_xlabel("Layer", labelpad=1)

    # ---- e：数据量曲线（D1）
    cu = pd.read_csv(SUM / "p119_curve.csv")
    cu = cu[(cu["dataset"] == "d1") & (cu["target"] == "y_cont")]
    ax = ax_e
    for pred, col, mk, lab in [("prev1", S.C["trivial"], "D", "Prev. MEP"), ("classical_W4", S.C["classical"], "o",
                                                                           "Classical")]:
        d = cu[cu["predictor"] == pred].sort_values("frac")
        ax.plot(d["frac"] * 100, d["median_gain"], marker=mk, ms=2.8, lw=1.2, color=col, mec="white", mew=0.3,
                label=lab)
    for mkey, mname, mk in MODELS:
        d = cu[cu["predictor"] == f"{mkey}_W4"].sort_values("frac")
        ax.plot(d["frac"] * 100, d["median_gain"], marker=mk, ms=2.6, lw=1.0, color=S.C["model"], mec="white",
                mew=0.3, label=mname)
    ax.set_xticks([25, 50, 75, 100])
    ax.set_xlabel("Training data (%)", labelpad=1)
    ax.set_ylabel("Gain, D1 median")
    ax.set_title("Data-size curve (4 s)", loc="left", pad=12)
    ax.set_ylim(-0.01, 0.31)
    ax.set_yticks([0, 0.1, 0.2])
    ax.legend(frameon=False, loc="upper left", fontsize=5.2, ncol=2, handlelength=1.3, borderaxespad=0.05,
              labelspacing=0.2, columnspacing=0.6, handletextpad=0.3)
    S.ygrid(ax)
    S.panel_label(ax, "e", x=-0.5)

    S.save(fig, "F3_t1")


if __name__ == "__main__":
    main()
