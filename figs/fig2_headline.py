"""新 Fig 2（12-14，E 组）：头条结论——基础模型没有超过经典特征。原 Fig 1 的 D 与底部参照条移到这里（Yunkai 12-14 同意拆分）。

  A  18 个检验的森林图：模型 − 经典 Δρ（中位 + 95 % 自助 CI + 逐被试点），三类检验分开标：
       TMS（TMS-1 + TMS-2 合并，n = 32；t1m_main_tests.csv 的锁定合并检验）
       UMCU（n = 73；模型 − 经典是探索性比较，00 第 14 节 12-02；p 双侧，6 个内 BH）
       Mayo（n = 11；docs/17 第 5 节锁定的外部复验主判据，p216_tests.csv 的 q）
  B  这些差值落在什么水平：UMCU 绝对 Spearman ρ（患者中位）——距离、距离 + 6 个模型、经典（距离 + 连接度）、split-half 上限
用法：D:/miniconda/envs/sleep_staging/python.exe -X utf8 pvb/figs/fig2_headline.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import style as S  # noqa: E402
from pvb.stats.group import boot_median_ci, bh_fdr  # noqa: E402

OUT = HERE.parents[1] / "out"
FW, FH = 190, 128
HL = "#a8461a"          # 头条副标题的深橙
T1M = [("reve", "REVE"), ("labram", "LaBraM"), ("cbramod", "CBraMod")]
T2M = [("brainbert", "BrainBERT"), ("popt", "PopT"), ("mvpformer_s", "MVPFormer-S"), ("mvpformer_m", "MVPFormer-M"),
       ("chronos", "Chronos"), ("moment", "MOMENT")]
GROUPS = {"TMS": ("TMS (n = 32)", "prespecified"), "UMCU": ("UMCU (n = 73)", "exploratory"),
          "Mayo": ("Mayo (n = 11)", "prespecified replication")}


def txt(ax, x, y, s, size=8, color=S.INK, **kw):
    kw.setdefault("va", "center"); kw.setdefault("ha", "left"); kw.setdefault("zorder", 9)
    ax.text(x, y, s, fontsize=size, color=color, **kw)


def forest_rows():
    """18 行 = 18 个检验。每行：逐被试差值（模型 − 经典）、中位、95 % 自助 CI、q。"""
    rows = []
    tp = pd.read_csv(OUT / "summary/t1_ceiling_vs_predictors.csv")
    tp = tp[tp["target"] == "y_cont"]
    tm = pd.read_csv(OUT / "summary/t1m_main_tests.csv")
    tm = tm[(tm["kind"] == "paired") & (tm["target"] == "y_cont")]
    for mk, mn in T1M:
        for w, wl in (("W1", "1 s"), ("W4", "4 s")):
            dd = {}
            for ds in ("d1", "d4"):
                a = tp[(tp["dataset"] == ds) & (tp["predictor"] == f"{mk}_{w}")].set_index("subject")["gain"]
                b = tp[(tp["dataset"] == ds) & (tp["predictor"] == f"classical_{w}")].set_index("subject")["gain"]
                dd[ds] = (a - b.reindex(a.index)).dropna().values
            d = np.concatenate([dd["d1"], dd["d4"]])
            q = tm[(tm["a"] == f"{mk}_{w}") & (tm["b"] == f"classical_{w}")].iloc[0]
            assert int(q["n_total"]) == len(d) and abs(q["median_d1"] - np.median(dd["d1"])) < 1e-6
            lo, hi = boot_median_ci(d, seed=0)
            rows.append(dict(group="TMS", label=f"{mn} {wl}", med=float(np.median(d)), lo=lo, hi=hi, q=float(q["q"]),
                             d=d, d1=dd["d1"], d4=dd["d4"]))
    ref = pd.read_csv(OUT / "summary/p206x_p206ref.csv")
    ref = ref[(ref["metric"] == "spearman_amp_resp") & (ref["compare"] == "B0+M − B0+B2")].set_index("model")
    qs = dict(zip([m for m, _ in T2M], bh_fdr(ref.loc[[m for m, _ in T2M], "p"].values)))
    m = pd.read_csv(OUT / "runs/P206_eval_d5/20261202-0921_4479dca/metrics.csv")
    m = m[m["metric"] == "spearman_amp_resp"].pivot_table(index="subject", columns=["model", "feature_set"],
                                                          values="value")
    for mk, mn in T2M:
        q = ref.loc[mk]
        d = (m[(mk, "B0+M")] - m[("baseline", "B0+B2")]).dropna().values
        assert abs(np.median(d) - q["median"]) < 1e-6
        rows.append(dict(group="UMCU", label=mn, med=q["median"], lo=q["ci_lo"], hi=q["ci_hi"], q=qs[mk], d=d))
    mt = pd.read_csv(OUT / "p216/summary/p216_tests.csv")
    mt = mt[(mt["metric"] == "spearman_amp_resp") & (mt["comp"] == "B0+M − B0+B2") & (mt["group"] == "全部")]
    sd = pd.read_csv(OUT / "p216/summary/p216_subject_diffs.csv")
    sd = sd[(sd["metric"] == "spearman_amp_resp") & (sd["comp"] == "B0+M − B0+B2")]
    for mk, mn in T2M:
        q = mt[mt["model"] == mk].iloc[0]
        d = sd[sd["model"] == mk]["diff"].values
        rows.append(dict(group="Mayo", label=mn, med=q["median"], lo=q["ci_lo"], hi=q["ci_hi"], q=float(q["q"]), d=d))
    return rows, m


def stars(q):
    return "***" if q < 0.001 else "**" if q < 0.01 else "*" if q < 0.05 else ""


def panel_a(fig, ax0, rows):
    from matplotlib.colors import to_rgba  # noqa: F401
    fav_m = sum(r["q"] < 0.05 and r["med"] > 0 for r in rows)
    by = {g: sum(r["q"] < 0.05 and r["med"] < 0 for r in rows if r["group"] == g) for g in GROUPS}
    txt(ax0, 1, FH - 1, "A", size=S.PL, fontweight="bold", va="top")
    txt(ax0, 6, FH - 1.1, "Foundation models do not surpass classical features", size=10, fontweight="bold", va="top")
    txt(ax0, 6, FH - 7.0, f"No comparison favors the model ({fav_m} of {len(rows)}).\n"
                          f"Classical better: TMS {by['TMS']}/6 (prespecified), UMCU {by['UMCU']}/6 (exploratory),\n"
                          f"Mayo {by['Mayo']}/6 (prespecified replication); q < 0.05.", va="top", color=HL,
        fontweight="bold", linespacing=1.2)
    XL = (-0.33, 0.22)
    ax = fig.add_axes([30 / FW, 16 / FH, 70 / FW, (FH - 32 - 16) / FH])
    y, yy, gpos = 0.0, [], {}
    for i, r in enumerate(rows):
        if i == 0 or r["group"] != rows[i - 1]["group"]:
            y += 1.3
        yy.append(y); gpos.setdefault(r["group"], []).append(y)
        y += 1
    yy = np.array(yy)
    for k, (g, ys) in enumerate(gpos.items()):
        if k % 2 == 0:
            ax.axhspan(ys[0] - 1.2, ys[-1] + 0.5, color="#f3f4f6", lw=0, zorder=0)
    rng = np.random.default_rng(11)
    for r, yv in zip(rows, yy):
        if r["group"] == "TMS":
            for dd, mk_ in ((r["d1"], "o"), (r["d4"], "^")):
                dd = np.clip(dd, XL[0] + 0.004, XL[1] - 0.004)
                ax.scatter(dd, yv + (rng.random(len(dd)) - 0.5) * 0.5, s=3.2, marker=mk_, color=S.C["model"],
                           alpha=0.35, lw=0, zorder=2)
        else:
            dd = np.clip(r["d"], XL[0] + 0.004, XL[1] - 0.004)
            ax.scatter(dd, yv + (rng.random(len(dd)) - 0.5) * 0.5, s=2.6, color=S.C["model"], alpha=0.3, lw=0,
                       zorder=2)
        ax.plot([r["lo"], r["hi"]], [yv, yv], color=S.C["model"], lw=1.5, solid_capstyle="round", zorder=4)
        ax.plot(r["med"], yv, "o", ms=4.3, color=S.C["model"], mec="white", mew=0.6, zorder=5)
        st = stars(r["q"])
        if st:
            ax.text(r["lo"] - 0.008, yv + 0.05, st, ha="right", va="center", fontsize=8, fontweight="bold",
                    color=S.C["classical"], zorder=6)
        ax.text(1.03, yv, f"{int((r['d'] > 0).sum())}/{len(r['d'])}", transform=ax.get_yaxis_transform(),
                ha="left", va="center", fontsize=8, color=S.INK)
    ax.text(1.03, -0.4, "Model\nbetter in", transform=ax.get_yaxis_transform(), ha="left", va="bottom", fontsize=8,
            color=S.INK, linespacing=1.05)
    for g, ys in gpos.items():
        name, kind = GROUPS[g]
        ax.text(-0.03, ys[0] - 0.95, name, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=8,
                fontweight="bold")
        ax.text(XL[1] - 0.006, ys[0] - 0.95, kind, ha="right", va="center", fontsize=8, color=S.INK2,
                style="italic", zorder=6)
    ax.set_yticks(yy)
    ax.set_yticklabels([r["label"] for r in rows])
    ax.set_ylim(yy[-1] + 0.8, -0.2)
    ax.axvline(0, color=S.INK, lw=1.2, zorder=3)
    ax.set_xlim(*XL)
    ax.set_xticks([-0.3, -0.2, -0.1, 0, 0.1, 0.2])
    ax.set_xticklabels(["−0.3", "−0.2", "−0.1", "0", "0.1", "0.2"])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.xaxis.grid(True, color=S.GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.set_xlabel("Model − classical, Δ Spearman ρ", labelpad=2)
    tr = ax.get_xaxis_transform()
    for x_from, x_to, col, lab, ha, xt in [(-0.012, XL[0], S.C["classical"], "Classical better", "left", XL[0]),
                                           (0.012, XL[1], S.C["model"], "Model better", "right", XL[1])]:
        ax.annotate("", xy=(x_to, 1.012), xytext=(x_from, 1.012), xycoords=tr, textcoords=tr,
                    arrowprops=dict(arrowstyle="-|>", color=col, lw=1.6, mutation_scale=7, shrinkA=0, shrinkB=0),
                    annotation_clip=False)
        ax.text(xt, 1.03, lab, transform=tr, ha=ha, va="bottom", fontsize=8, color=S.INK)
    leg = [plt.Line2D([], [], marker="o", ls="-", color=S.C["model"], ms=4.3, mec="white", lw=1.5,
                      label="median, 95% CI"),
           plt.Line2D([], [], marker="o", ls="none", color=S.C["model"], alpha=0.5, ms=2.5, label="TMS-1 / patient"),
           plt.Line2D([], [], marker="^", ls="none", color=S.C["model"], alpha=0.5, ms=2.8, label="TMS-2"),
           plt.Line2D([], [], marker="$*$", ls="none", color=S.C["classical"], ms=5,
                      label="classical better (q < 0.05, 0.01, 0.001)")]
    ax.legend(handles=leg, frameon=False, loc="upper left", bbox_to_anchor=(-0.4, -0.115), ncol=2,
              handletextpad=0.2, columnspacing=0.8, borderaxespad=0, handlelength=1.2)


def panel_b(ax0, m):
    """竖直参照尺：UMCU 绝对 Spearman ρ（患者中位）。"""
    med = lambda k: float(m[k].median())  # noqa: E731
    fm = {nm: med((mk, "B0+M")) for mk, nm in T2M}
    d0, cl, ce = med(("baseline", "B0")), med(("baseline", "B0+B2")), med(("ceiling", "split_half"))
    x = 124
    txt(ax0, x, FH - 1, "B", size=S.PL, fontweight="bold", va="top")
    txt(ax0, x + 5, FH - 1.1, "Where these differences sit", size=9, fontweight="bold", va="top")
    txt(ax0, x + 5, FH - 6.0, "UMCU, absolute Spearman ρ\n(patient median, n = 73)", va="top", color=S.INK2,
        linespacing=1.15)
    xa, y0, L = 140.0, 14.0, FH - 36.0
    Y = lambda v: y0 + v * L  # noqa: E731
    ax0.plot([xa, xa], [Y(0), Y(1)], color=S.GRID, lw=6, solid_capstyle="butt", zorder=1)
    ax0.plot([xa, xa], [Y(d0), Y(ce)], color="#d9d9d9", lw=6, solid_capstyle="butt", zorder=2)
    lo, hi = min(fm.values()), max(fm.values())
    ax0.plot([xa, xa], [Y(lo), Y(hi)], color=S.C["model"], lw=6, solid_capstyle="butt", zorder=3)
    for v in fm.values():
        ax0.plot([xa - 1.3, xa + 1.3], [Y(v), Y(v)], color="white", lw=0.5, zorder=4)
    ax0.plot(xa, Y(d0), "D", ms=6, color=S.C["trivial"], mec="white", mew=0.6, zorder=5)
    ax0.plot(xa, Y(cl), "D", ms=6.5, color=S.C["classical"], mec="white", mew=0.6, zorder=5)
    ax0.plot([xa - 2.6, xa + 2.6], [Y(ce), Y(ce)], color=S.C["ceiling"], lw=2.0, zorder=5)
    for v in (0, 0.25, 0.5, 0.75, 1.0):
        ax0.plot([xa - 3.0, xa - 3.8], [Y(v), Y(v)], color=S.INK2, lw=0.5)
        txt(ax0, xa - 4.4, Y(v), f"{v:g}", ha="right", color=S.INK2)
    best, worst = max(fm, key=fm.get), min(fm, key=fm.get)
    tx = xa + 4.5
    txt(ax0, tx, Y(ce), f"Split-half ceiling {ce:.2f}", va="center")
    txt(ax0, tx, Y(cl) + 1.2, f"Classical: distance\n+ connectivity {cl:.2f}", va="bottom", linespacing=1.1)
    txt(ax0, tx, (Y(lo) + Y(hi)) / 2 - 0.6, f"Distance + model:\n6 models {lo:.2f}–{hi:.2f}\n(best {best},\n"
                                             f"worst {worst})", va="center", linespacing=1.1)
    txt(ax0, tx, Y(d0) - 3.2, f"Distance only {d0:.2f}", va="top")
    xb = xa + 3.4
    ax0.annotate("", xy=(xb, Y(ce) - 1.2), xytext=(xb, Y(cl) + 7.5), arrowprops=dict(arrowstyle="<->", color=S.INK2,
                                                                                    lw=0.6, mutation_scale=5,
                                                                                    shrinkA=0, shrinkB=0))
    txt(ax0, tx, (Y(cl) + 7.5 + Y(ce) - 1.2) / 2, f"headroom {ce - cl:.2f}", color=S.INK2)


def main():
    S.setup_large()
    rows, m = forest_rows()
    fig = plt.figure(figsize=(FW * S.MM, FH * S.MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, FW); ax.set_ylim(0, FH); ax.axis("off")
    panel_a(fig, ax, rows)
    ax.plot([121, 121], [8, FH - 4], color=S.GRID, lw=0.8)
    panel_b(ax, m)
    S.save(fig, "F2_headline")


if __name__ == "__main__":
    main()
