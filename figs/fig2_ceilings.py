"""F2：两条轨道的可预测上限与平凡基线（N1 有无几乎被距离吃满）。

12-10 重排：上 1 下 2（a 占满宽，b、c 并排），字号 ≥ 7 pt，图里不用内部编号。数据与计算与原版相同。
数据（本地 out/）：
  a  TMS → MEP：summary/t1_ceiling_vs_predictors.csv（y_cont，提升 = 指标 − 置换零分布均值；TMS-1 20 人、TMS-2 12 人，CON015 已排除）
  b  SPES → CCEP，N1 有无：runs/P205_baselines_d5/20261127-0807_b0df3a4/auroc.tsv（UMCU 73 名可评估患者）
  c  SPES → CCEP，N1 幅度排序：runs/P205b_amplitude_d5/20261127-0808_b0df3a4/amp.tsv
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
from build_v2 import letters, title  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "out"


def main():
    S.setup_large()
    rng = np.random.default_rng(0)
    fig = plt.figure(figsize=(S.W2, 5.6))
    g0 = fig.add_gridspec(1, 1, left=0.1, right=0.98, top=0.9, bottom=0.6)
    g1 = fig.add_gridspec(1, 2, left=0.1, right=0.98, top=0.42, bottom=0.12, wspace=0.32)

    # ---- a：TMS → MEP
    ax = fig.add_subplot(g0[0])
    t1 = pd.read_csv(OUT / "summary/t1_ceiling_vs_predictors.csv")
    t1 = t1[t1["target"] == "y_cont"]
    items = [("ceiling_B_k5", "Shared-state\nreference", S.C["ceiling"]), ("prev1", "Previous\nMEP", S.C["trivial"]),
             ("classical_W4", "Classical\nEEG (4 s)", S.C["classical"]),
             ("classical_W4_prev1", "Classical (4 s)\n+ prev. MEP", S.C["classical"])]
    for di, (ds, name) in enumerate([("d1", "TMS-1 (n = 20)"), ("d4", "TMS-2 (n = 12)")]):
        base = di * (len(items) + 0.8)
        for k, (pred, lab, col) in enumerate(items):
            v = t1[(t1["dataset"] == ds) & (t1["predictor"] == pred)]["gain"]
            m = S.strip(ax, base + k, v, col, rng, size=9)
            S.top_label(ax, base + k, f"{m:.2f}")
        ax.text(base + (len(items) - 1) / 2, 1.0, name, transform=ax.get_xaxis_transform(), ha="center",
                va="bottom", fontsize=8)
    ticks = [di * (len(items) + 0.8) + k for di in range(2) for k in range(len(items))]
    ax.set_xticks(ticks)
    ax.set_xticklabels([it[1] for it in items] * 2)
    ax.set_ylim(-0.13, 0.46)
    ax.axhline(0, color=S.INK2, lw=0.6, ls=(0, (2, 2)))
    ax.set_ylabel("MEP prediction gain\n(Spearman ρ − permutation mean)")
    title(ax, "TMS → MEP", pad=16)
    S.ygrid(ax)

    # ---- b、c：SPES → CCEP
    au = pd.read_csv(OUT / "runs/P205_baselines_d5/20261127-0807_b0df3a4/auroc.tsv", sep="\t")
    am = pd.read_csv(OUT / "runs/P205b_amplitude_d5/20261127-0808_b0df3a4/amp.tsv", sep="\t")
    labs = ["Ceiling", "Distance", "+ receiver\nprior", "+ connec-\ntivity", "+ prior +\nconn."]
    cols = [S.C["ceiling"], S.C["trivial"], S.C["trivial"], S.C["classical"], S.C["classical"]]
    axs = [fig.add_subplot(g1[i]) for i in range(2)]
    for ax2, df, keys, ttl, yl in [
        (axs[0], au, ["ceiling_auroc", "auc_B0", "auc_B0+B1", "auc_B0+B2", "auc_B3"], "SPES → CCEP: N1 presence",
         "AUROC"),
        (axs[1], am, ["ceiling_rho", "rho_B0", "rho_B0+B1", "rho_B0+B2", "rho_B3"],
         "SPES → CCEP: N1 amplitude ranking", "Spearman ρ")]:
        d = df.dropna(subset=keys)
        for k, (key, col) in enumerate(zip(keys, cols)):
            m = S.strip(ax2, k, d[key], col, rng, size=6, alpha=0.6)
            S.top_label(ax2, k, f"{m:.2f}")
        ax2.set_xticks(range(len(keys)))
        ax2.set_xticklabels(labs)
        ax2.set_ylabel(yl)
        title(ax2, f"{ttl} (n = {len(d)})", pad=6)
        S.ygrid(ax2)
    axs[0].axhline(0.5, color=S.INK2, lw=0.6, ls=(0, (2, 2)))
    axs[0].set_ylim(0.45, 1.08)
    axs[1].axhline(0, color=S.INK2, lw=0.6, ls=(0, (2, 2)))
    axs[1].set_ylim(-0.25, 1.12)
    letters(fig, [(ax, "a"), (axs[0], "b"), (axs[1], "c")])
    S.save(fig, "F2_ceilings_baselines")


if __name__ == "__main__":
    main()
