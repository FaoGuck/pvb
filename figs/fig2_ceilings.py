"""F2：两条轨道的可预测上限与平凡基线（题 A 几乎被距离吃满）。

数据（本地 out/）：
  a  T1：summary/t1_ceiling_vs_predictors.csv（y_cont，提升 = 指标 − 置换零分布均值；D1 20 人、D4 12 人，CON015 已排除）
  b  T2 题 A：runs/P205_baselines_d5/20261127-0807_b0df3a4/auroc.tsv（73 名可评估患者）
  c  T2 题 B：runs/P205b_amplitude_d5/20261127-0808_b0df3a4/amp.tsv
用法：D:/miniconda/envs/sleep_staging/python.exe -X utf8 pvb/figs/fig2_ceilings.py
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


def main():
    S.setup()
    rng = np.random.default_rng(0)
    fig, axs = plt.subplots(1, 3, figsize=(S.W2, 2.35), gridspec_kw={"width_ratios": [1.35, 1, 1], "wspace": 0.38})

    # ---- a：T1
    t1 = pd.read_csv(OUT / "summary/t1_ceiling_vs_predictors.csv")
    t1 = t1[t1["target"] == "y_cont"]
    items = [("ceiling_B_k5", "Shared-state ref.", S.C["ceiling"]), ("prev1", "Previous MEP", S.C["trivial"]),
             ("classical_W4", "Classical EEG (4 s)", S.C["classical"]),
             ("classical_W4_prev1", "Classical (4 s) + prev.", S.C["classical"])]
    ax = axs[0]
    for di, (ds, name) in enumerate([("d1", "D1 (n = 20)"), ("d4", "D4 (n = 12)")]):
        base = di * (len(items) + 0.8)
        for k, (pred, lab, col) in enumerate(items):
            v = t1[(t1["dataset"] == ds) & (t1["predictor"] == pred)]["gain"]
            m = S.strip(ax, base + k, v, col, rng, size=5)
            S.top_label(ax, base + k, f"{m:.2f}")
        ax.text(base + (len(items) - 1) / 2, 1.0, name, transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                fontsize=6.8, color=S.INK)
    ticks = [di * (len(items) + 0.8) + k for di in range(2) for k in range(len(items))]
    ax.set_xticks(ticks)
    ax.set_xticklabels([it[1] for it in items] * 2, fontsize=5.6, rotation=40, ha="right", rotation_mode="anchor")
    ax.set_ylim(-0.13, 0.46)
    ax.axhline(0, color=S.INK2, lw=0.6, ls=(0, (2, 2)))
    ax.set_ylabel("MEP prediction gain\n(Spearman ρ − permutation mean)")
    ax.set_title("T1: TMS → MEP", loc="left", pad=12)
    S.ygrid(ax)
    S.panel_label(ax, "a", x=-0.2)

    # ---- b、c：T2
    au = pd.read_csv(OUT / "runs/P205_baselines_d5/20261127-0807_b0df3a4/auroc.tsv", sep="\t")
    am = pd.read_csv(OUT / "runs/P205b_amplitude_d5/20261127-0808_b0df3a4/amp.tsv", sep="\t")
    labs = ["Ceiling", "Distance (B0)", "B0 + prior", "B0 + conn.", "B0 + prior + conn."]
    cols = [S.C["ceiling"], S.C["trivial"], S.C["trivial"], S.C["classical"], S.C["classical"]]
    for ax, df, keys, ttl, yl, lab in [
        (axs[1], au, ["ceiling_auroc", "auc_B0", "auc_B0+B1", "auc_B0+B2", "auc_B3"], "T2 task A: N1 present?",
         "AUROC", "b"),
        (axs[2], am, ["ceiling_rho", "rho_B0", "rho_B0+B1", "rho_B0+B2", "rho_B3"], "T2 task B: N1 amplitude rank",
         "Spearman ρ", "c")]:
        d = df.dropna(subset=keys)
        for k, (key, col) in enumerate(zip(keys, cols)):
            m = S.strip(ax, k, d[key], col, rng, size=4, alpha=0.6)
            S.top_label(ax, k, f"{m:.2f}")
        ax.set_xticks(range(len(keys)))
        ax.set_xticklabels(labs, fontsize=5.6, rotation=40, ha="right", rotation_mode="anchor")
        ax.set_ylabel(yl)
        ax.set_title(f"{ttl} (n = {len(d)})", loc="left", pad=12)
        S.ygrid(ax)
        S.panel_label(ax, lab)
    axs[1].axhline(0.5, color=S.INK2, lw=0.6, ls=(0, (2, 2)))
    axs[1].set_ylim(0.45, 1.06)
    axs[2].axhline(0, color=S.INK2, lw=0.6, ls=(0, (2, 2)))
    axs[2].set_ylim(-0.25, 1.1)
    S.save(fig, "F2_ceilings_baselines")


if __name__ == "__main__":
    main()
