"""S1：T2 稳健性（补充材料）。P206x 读法网格、P208 微调细节、P4 敏感性、P215-T2 表征内容。

数据（本地 out/，只读）：
  a  summary/p206x_all.csv + summary/p206x_p206ref.csv（B0+M − (B0+B2)，题 B，患者中位；格内数字 = 中位，粗体边框 = q_all ≥ 0.05）
  b  summary/p208_group.csv（题 B；中位 + 95% CI）
  c  runs/P4_t2sens_d5/20261208-0417_b84136c/group.tsv、runs/P4_t2sens_d5/20261208-1110_7560f89/group.tsv（family = True，27 个比较）
  d  runs/P215_t2_overlap_d5/20261208-0416_b84136c/readout.csv（每患者各维 R² 的中位 → 患者中位与四分位）
  e  同目录 partition_wide.csv（距离之上的方差分解：共同 / B2 独有 / M 独有，患者中位）
用法：D:/miniconda/envs/sleep_staging/python.exe -X utf8 pvb/figs/figS1_t2_robustness.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "out"
MET = "spearman_amp_resp"
MODELS = [("brainbert", "BrainBERT"), ("popt", "PopT"), ("mvpformer_s", "MVPFormer-S"), ("mvpformer_m", "MVPFormer-M"),
          ("chronos", "Chronos"), ("moment", "MOMENT")]
READ = [("P206", "Main"), ("R1_tok", "Token conn."), ("R2_first", "Early layer"), ("R2_mid", "Mid layer"),
        ("R3_npc8", "PCA 8"), ("R3_npc16", "PCA 16"), ("R3_npc64", "PCA 64"), ("R3_npc128", "PCA 128"),
        ("R4_gbt", "GBT head")]
P4RUNS = ["runs/P4_t2sens_d5/20261208-0417_b84136c", "runs/P4_t2sens_d5/20261208-1110_7560f89"]
P215 = OUT / "runs/P215_t2_overlap_d5/20261208-0416_b84136c"


def grid(ax, px, ref, suffix, title, show_y):
    mat = np.full((len(MODELS), len(READ)), np.nan)
    qm = np.full_like(mat, np.nan)
    for i, (mk, _) in enumerate(MODELS):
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
                col = "white" if v < -0.09 else S.INK
                ax.text(j, i, f"{v:.2f}".replace("-", "−"), ha="center", va="center", fontsize=5.2, color=col,
                        fontweight="bold" if qm[i, j] >= 0.05 else "normal")
            else:
                ax.text(j, i, "n/a", ha="center", va="center", fontsize=5, color=S.INK2)
    ax.set_xticks(range(len(READ)))
    ax.set_xticklabels([r[1] for r in READ], fontsize=5.6, rotation=40, ha="right", rotation_mode="anchor")
    ax.set_yticks(range(len(MODELS)))
    ax.set_yticklabels([m[1] for m in MODELS] if show_y else [], fontsize=6)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title(title, loc="left", fontsize=6.8)


def main():
    S.setup()
    fig = plt.figure(figsize=(S.W2, 6.6))
    gs = fig.add_gridspec(3, 1, hspace=0.75, height_ratios=[1, 1.05, 0.95])
    g0 = gs[0].subgridspec(1, 2, wspace=0.06)
    g1 = gs[1].subgridspec(1, 2, width_ratios=[1.1, 1.0], wspace=0.75)
    g2 = gs[2].subgridspec(1, 2, width_ratios=[1.0, 1.0], wspace=0.45)

    # ---- a：P206x 读法网格
    px = pd.read_csv(OUT / "summary/p206x_all.csv")
    px = px[(px["metric"] == MET) & (px["compare"] == "B0+M − B0+B2")]
    ref = pd.read_csv(OUT / "summary/p206x_p206ref.csv")
    ref = ref[(ref["metric"] == MET) & (ref["compare"] == "B0+M − B0+B2")]
    ax = fig.add_subplot(g0[0])
    grid(ax, px, ref, "", "Pretrained: (B0 + M) − (B0 + B2), patient median", True)
    S.panel_label(ax, "a", x=-0.3, y=1.06)
    ax = fig.add_subplot(g0[1])
    grid(ax, px, ref, "-rand", "Random init.: same comparison", False)

    # ---- b：P208
    ax = fig.add_subplot(g1[0])
    p8 = pd.read_csv(OUT / "summary/p208_group.csv")
    p8 = p8[p8["metric"] == MET]
    rows = [("模型 − 同一头接经典", "mvpformer_s", "Fine-tuned − classical (same head)"),
            ("模型 − 同一头接经典", "mvpformer_s-frozen", "Frozen − classical (same head)"),
            ("模型 − 同一头接经典", "zero", "Distance only − classical (same head)"),
            ("微调 − frozen（微调在冻结表征之上）", "mvpformer_s", "Fine-tuned − frozen"),
            ("frozen − zero（冻结表征在距离之外）", "mvpformer_s-frozen", "Frozen − distance only"),
            ("同一头接经典 − B3（线性头）", "classical", "Classical: same head − linear B3")]
    y = 0
    ylab, yt = [], []
    for cmp, var, lab in rows:
        for mode, off, mk in [("A", 0.17, "o"), ("B", -0.17, "s")]:
            for rnd, col, dx in [("", S.C["model"], 0.0), ("-rand", S.C["random"], -0.09)]:
                v = var + rnd if var not in ("zero", "classical") else var
                if var in ("zero", "classical") and rnd:
                    continue
                if var == "mvpformer_s-frozen":
                    v = "mvpformer_s-rand-frozen" if rnd else var
                r = p8[(p8["mode"] == mode) & (p8["variant"] == v) & (p8["compare"] == cmp)]
                if not len(r):
                    continue
                r = r.iloc[0]
                c = col if var not in ("zero", "classical") else (S.C["trivial"] if var == "zero" else S.C["classical"])
                yy = -y + off + dx
                ax.plot([r["ci_lo"], r["ci_hi"]], [yy, yy], color=c, lw=1.0)
                ax.plot(r["median"], yy, marker=mk, ms=3.0, color=c, mec="white", mew=0.3)
        ylab.append(lab)
        yt.append(-y)
        y += 1
    ax.set_yticks(yt)
    ax.set_yticklabels(ylab, fontsize=5.8)
    ax.axvline(0, color=S.INK2, lw=0.6, ls=(0, (2, 2)))
    ax.set_xlabel("Δ Spearman ρ (median, 95% CI)", labelpad=1)
    ax.set_title("Perturbation-conditioned fine-tuning (P208)", loc="left", fontsize=6.8)
    ax.plot([], [], marker="o", color=S.INK2, ls="none", ms=3, label="Mode A")
    ax.plot([], [], marker="s", color=S.INK2, ls="none", ms=3, label="Mode B")
    ax.plot([], [], color=S.C["model"], lw=1.2, label="Pretrained")
    ax.plot([], [], color=S.C["random"], lw=1.2, label="Random init.")
    ax.legend(frameon=False, loc="upper right", fontsize=5.4, ncol=2, handlelength=1.2, borderaxespad=0.1,
              columnspacing=0.6)
    ax.set_ylim(-y + 0.4, 0.5)
    ax.set_xlim(-0.16, 0.14)
    ax.xaxis.grid(True, color=S.GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    S.panel_label(ax, "b", x=-1.05, y=1.04)

    # ---- c：P4
    ax = fig.add_subplot(g1[1])
    g = pd.concat([pd.read_csv(OUT / r / "group.tsv", sep="\t") for r in P4RUNS])
    g = g[(g["family"] == True) & (g["metric"] == MET)]  # noqa: E712
    vars_ = [("n1tight", "N1 threshold +0.5 SD"), ("n1loose", "N1 threshold −0.5 SD"),
             ("distnear", "Nearest-contact distance"), ("tail25", "Obs. tail 2.5 s"), ("tail30", "Obs. tail 3.0 s")]
    rng = np.random.default_rng(3)
    for k, (v, lab) in enumerate(vars_):
        d = g[g["variant"] == v]
        mm = d[d["model"] != "baseline"]
        ax.scatter(mm["median"], np.full(len(mm), -k) + (rng.random(len(mm)) - 0.5) * 0.3, s=10, color=S.C["model"],
                   lw=0.3, edgecolor="white", zorder=3)
        bb = d[d["model"] == "baseline"]
        ax.scatter(bb["median"], np.full(len(bb), -k), s=12, marker="D", color=S.C["classical"], lw=0.3,
                   edgecolor="white", zorder=3)
        ax.text(1.0, -k, f"{int((d['q_family'] < 0.05).sum())}/{len(d)}", transform=ax.get_yaxis_transform(),
                fontsize=5.6, va="center", ha="left")
    ax.text(1.0, 0.75, "q < 0.05", transform=ax.get_yaxis_transform(), fontsize=5.6, va="center", ha="left")
    ax.set_yticks([-k for k in range(len(vars_))])
    ax.set_yticklabels([v[1] for v in vars_], fontsize=5.8)
    ax.set_ylim(-len(vars_) + 0.4, 1.1)
    ax.axvline(0, color=S.INK2, lw=0.6, ls=(0, (2, 2)))
    ax.set_xlim(-0.15, 0.17)
    ax.set_xlabel("Δ Spearman ρ (median)", labelpad=1)
    ax.set_title("Sensitivity of T2 conclusions (P4)", loc="left", fontsize=6.8)
    ax.scatter([], [], s=10, color=S.C["model"], label="(B0 + M) − (B0 + B2)")
    ax.scatter([], [], s=12, marker="D", color=S.C["classical"], label="B3 − B0")
    ax.legend(frameon=False, loc="upper center", ncol=2, fontsize=5.4, handletextpad=0.2, borderaxespad=0.0,
              columnspacing=0.8)
    ax.xaxis.grid(True, color=S.GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    S.panel_label(ax, "c", x=-0.75, y=1.04)

    # ---- d：P215 读出 R²
    ax = fig.add_subplot(g2[0])
    ro = pd.read_csv(P215 / "readout.csv")
    per = ro.groupby(["model", "target", "subject"])["r2"].median().reset_index()
    for i, (mk, _) in enumerate(MODELS):
        for tgt, col, off in [("B2", S.C["classical"], -0.17), ("B4", S.C["linresp"], 0.17)]:
            v = per[(per["model"] == mk) & (per["target"] == tgt)]["r2"]
            q1, md, q3 = np.percentile(v, [25, 50, 75])
            ax.plot([i + off, i + off], [q1, q3], color=col, lw=1.1)
            ax.plot(i + off, md, marker="o", ms=3.4, color=col, mec="white", mew=0.3)
    ax.set_xticks(range(len(MODELS)))
    ax.set_xticklabels([m[1] for m in MODELS], fontsize=5.8, rotation=25, ha="right", rotation_mode="anchor")
    ax.axhline(0, color=S.INK2, lw=0.6, ls=(0, (2, 2)))
    ax.set_ylabel("Readout R² from embedding\n(patient median, IQR)")
    ax.set_title("What the embeddings encode (P215)", loc="left", fontsize=6.8)
    ax.plot([], [], marker="o", color=S.C["classical"], ms=3.4, lw=1.1, label="Connectivity B2")
    ax.plot([], [], marker="o", color=S.C["linresp"], ms=3.4, lw=1.1, label="Linear response B4")
    ax.legend(frameon=False, loc="upper left", fontsize=5.6, handlelength=1.2, borderaxespad=0.1)
    ax.set_ylim(-0.05, 0.85)
    S.ygrid(ax)
    S.panel_label(ax, "d", x=-0.3, y=1.04)

    # ---- e：方差分解
    ax = fig.add_subplot(g2[1])
    pw = pd.read_csv(P215 / "partition_wide.csv")
    parts = [("共同", "Shared (B2 ∩ M)", S.C["ceiling"]), ("B2独有", "B2 unique", S.C["classical"]),
             ("M独有", "Model unique", S.C["model"])]
    w = 0.26
    for i, (mk, _) in enumerate(MODELS):
        d = pw[pw["model"] == mk]
        for k, (col, lab, c) in enumerate(parts):
            ax.bar(i + (k - 1) * w, d[col].median(), width=w * 0.92, color=c, label=lab if i == 0 else None)
    ax.set_xticks(range(len(MODELS)))
    ax.set_xticklabels([m[1] for m in MODELS], fontsize=5.8, rotation=25, ha="right", rotation_mode="anchor")
    ax.axhline(0, color=S.INK2, lw=0.6)
    ax.set_ylabel("Gain above distance, Δρ\n(patient median)")
    ax.set_title("Variance partition above distance (P215)", loc="left", fontsize=6.8)
    ax.legend(frameon=False, loc="upper right", fontsize=5.6, handlelength=1.0, borderaxespad=0.1)
    S.ygrid(ax)
    S.panel_label(ax, "e", x=-0.3, y=1.04)

    S.save(fig, "S1_t2_robustness")


if __name__ == "__main__":
    main()
