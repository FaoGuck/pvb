#!/usr/bin/env python
"""F7 / C5（探索性）：在 D4 上复验 S2R 的两个方法学陷阱，与 D1 并列。只读已有的 metrics.csv / preds.parquet。

用法（本地，约 1 分钟）:
    PRJ_OUT=D:/proj_LLM/proj/proj_PVB/out python scripts/f7_t1_methods.py --cfg configs/stats/s09_t1_merged.yaml
输出: $PRJ_OUT/summary/f7_t1_methods.{md,csv}、f7_t1_nullmean.csv

①窗口混杂（S2R：“模型显著而经典不显著的被试”在给经典同样 4 s 窗口后全部消失）
   a. 逐被试计数（y_cont，置换 p < 0.05）：模型 W4 显著且经典 W1 不显著 → 其中换成经典 W4 后仍“模型显著、经典不显著”的人数
   b. 组水平：模型 W4 − 经典 W1（跨窗口）与 模型 W4 − 经典 W4（同窗口）的提升差中位数；分层符号秩（同 s09m），本文件内 BH-FDR
   c. 经典特征本身随窗口（W05 / W1 / W2 / W4）的提升中位数
②置换均值偏置（S2R：无信号时留一 block 的 Spearman 置换均值 ≈ −0.03，不是 0）
   a. 每个数据集、目标的置换均值分布；与每人 block 数的关系（Spearman ρ；线性拟合 null ~ 1/(K − 1)）
   b. 后果：若把随机水平当成 0（看指标本身）而不是置换均值，14 个主表预测器里有多少个“组中位数 > 0”、分层检验 q < 0.05 的结论会变
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import stats as sst

CODE = Path(os.environ.get("PRJ_CODE", Path(__file__).resolve().parents[1]))
OUT = Path(os.environ.get("PRJ_OUT", CODE.parent / "out"))
sys.path.insert(0, str(CODE))
from pvb.stats import group as gs  # noqa: E402


def _load(name, path):
    sp = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


s09 = _load("s09_stats", CODE / "scripts" / "s09_stats.py")
s09m = _load("s09m_merged", CODE / "scripts" / "s09m_merged.py")
MODELS = ["reve", "labram", "cbramod"]


def strip(s):
    return s.astype(str).str.removeprefix("sub-")


def per_subj(M, exp, pred, t):
    r = M[(M["exp"] == exp) & (M["predictor"] == pred) & (M["target"] == t)].copy()
    r["subject"] = strip(r["subject"])
    return r.groupby("subject").agg(value=("value", "mean"), gain=("gain", "mean"), p=("p_perm", "median"),
                                    null=("null_mean", "mean"))


def n_blocks(runs):
    p = pd.read_parquet(OUT / "runs" / runs["E106b"] / "preds.parquet", columns=["subject", "block", "predictor", "target", "pca"])
    p = p[p["pca"].astype(str) == "none"]
    p = p[(p["predictor"] == "classical_W4") & (p["target"] == "y_cont")]
    g = p.groupby(strip(p["subject"]))["block"]
    return pd.DataFrame({"K": g.nunique(), "n": g.size()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", default=str(CODE / "configs/stats/s09_t1_merged.yaml"))
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.cfg, encoding="utf-8"))
    excl4 = {str(x).removeprefix("sub-") for x in cfg["exclude"]["d4"]}
    keys = {"D1": "d1_tie", "D4": "d4_main"}
    M, K = {}, {}
    for d, k in keys.items():
        m = s09.load_metrics(OUT, cfg["datasets"][k]["runs"], cfg["pca"])
        m = m[~strip(m["subject"]).isin(excl4)] if d == "D4" else m
        M[d] = m
        K[d] = n_blocks(cfg["datasets"][k]["runs"])
        K[d] = K[d][~K[d].index.isin(excl4)]
    L = ["# F7 / C5：T1 方法学陷阱在 D4 上的复验（探索性）", "",
         "- 同一批运行（`configs/stats/s09_t1_merged.yaml`）；D1 20 人、D4 主分析 12 人；逐被试“显著” = 置换 p < 0.05（y_cont）",
         "- 本文件的检验都是探索性的，只在本文件内 BH-FDR；不改 T1 合并主检验的判定", ""]
    rows = []

    # ①a 逐被试计数
    L += ["## ① 窗口混杂", "", "### a. 逐被试：模型 W4 显著而经典不显著", "",
          "| 数据集 | 模型 | 模型 W4 显著 | 其中经典 W1 不显著 | 其中经典 W4 也不显著（混杂后仍剩） | 被试 |", "|---|---|---|---|---|---|"]
    for d in M:
        cw1 = per_subj(M[d], "E106b", "classical_W1", "y_cont")
        cw4 = per_subj(M[d], "E106b", "classical_W4", "y_cont")
        for mo in MODELS:
            mw4 = per_subj(M[d], "E106", f"{mo}_W4", "y_cont")
            sig = mw4.index[mw4["p"] < 0.05]
            a1 = [s for s in sig if cw1.loc[s, "p"] >= 0.05]
            a4 = [s for s in a1 if cw4.loc[s, "p"] >= 0.05]
            L.append(f"| {d} | {mo} | {len(sig)} | {len(a1)} | {len(a4)} | {', '.join(a1)} → {', '.join(a4) or '—'} |")
            rows.append({"part": "1a", "ds": d, "model": mo, "sig_W4": len(sig), "cls_W1_not": len(a1), "cls_W4_not": len(a4)})
    L.append("")

    # ①b 组水平
    tests = []
    for t in ("y_cont", "y_bin"):
        for mo in MODELS:
            for cmpw in ("W1", "W4"):
                parts, meds = [], {}
                for d in M:
                    mw = per_subj(M[d], "E106", f"{mo}_W4", t)["gain"]
                    cw = per_subj(M[d], "E106b", f"classical_{cmpw}", t)["gain"]
                    j = mw.index.intersection(cw.index)
                    v = (mw[j] - cw[j]).to_numpy()
                    parts.append(v)
                    meds[d] = np.median(v)
                st = s09m.stratified_signed_rank(parts, "two-sided", 100_000, 0)
                tests.append({"target": t, "model": mo, "vs": f"classical_{cmpw}", "med_D1": meds["D1"], "med_D4": meds["D4"], **st})
    T = pd.DataFrame(tests)
    T["q"] = gs.bh_fdr(T["p"].to_numpy())
    L += ["### b. 组水平：模型 W4 − 经典（跨窗口 W1 vs 同窗口 W4）的提升差", "",
          "| 目标 | 模型 | 对照 | 中位 D1 | 中位 D4 | Z | p | q（本表 12 个） |", "|---|---|---|---|---|---|---|---|"]
    for _, r in T.iterrows():
        L.append(f"| {r['target']} | {r['model']} | {r['vs']} | {r['med_D1']:+.3f} | {r['med_D4']:+.3f} | {r['Z']:.2f} | {r['p']:.3g} | {r['q']:.3g} |")
    L.append("")

    # ①c 经典特征随窗口
    L += ["### c. 经典特征的提升随窗口（中位数 [四分位]）", "", "| 目标 | 数据集 | W05 | W1 | W2 | W4 |", "|---|---|---|---|---|---|"]
    for t in ("y_cont", "y_bin"):
        for d in M:
            cells = []
            for w in ("W05", "W1", "W2", "W4"):
                g = per_subj(M[d], "E106b", f"classical_{w}", t)["gain"]
                cells.append(f"{g.median():+.3f} [{g.quantile(.25):+.3f}, {g.quantile(.75):+.3f}]")
            L.append(f"| {t} | {d} | " + " | ".join(cells) + " |")
    L.append("")

    # ②a 置换均值
    NL = []
    for d in M:
        m = M[d].copy()
        m["subject"] = strip(m["subject"])
        for t in ("y_cont", "y_bin"):
            g = m[m["target"] == t]
            per = g.groupby("subject")["null_mean"].agg(["mean", "std", "min", "max", "count"])
            per["K"] = K[d]["K"].reindex(per.index)
            per["tpb"] = (K[d]["n"] / K[d]["K"]).reindex(per.index)
            per["ds"], per["target"] = d, t
            NL.append(per.reset_index())
    N = pd.concat(NL, ignore_index=True)
    N.to_csv(OUT / "summary/f7_t1_nullmean.csv", index=False)
    L += ["## ② 置换均值偏置", "", "### a. 置换均值（每人对全部预测器取平均）与 block 数 K", "",
          "| 数据集 | 目标 | 人数 | K 范围 | 每 block 试验数中位 | 置换均值中位 [范围] | 同一被试跨预测器 SD 中位 | ρ(K, 置换均值) | ρ(每 block 试验数, 置换均值) |",
          "|---|---|---|---|---|---|---|---|---|"]
    for (d, t), g in N.groupby(["ds", "target"], sort=False):
        def rho(x):
            if x.nunique() < 2:
                return "—（K 全相同）"
            r = sst.spearmanr(x, g["mean"])
            return f"{r.statistic:+.2f}（p = {r.pvalue:.2g}）"
        L.append(f"| {d} | {t} | {len(g)} | {int(g['K'].min())}–{int(g['K'].max())} | {g['tpb'].median():.0f} | {g['mean'].median():+.4f} [{g['mean'].min():+.4f}, {g['mean'].max():+.4f}] | "
                 f"{g['std'].median():.4f} | {rho(g['K'])} | {rho(g['tpb'])} |")
    for t in ("y_cont", "y_bin"):
        g = N[N["target"] == t]
        r = sst.spearmanr(g["tpb"], g["mean"])
        L.append(f"| D1 + D4 | {t} | {len(g)} | | | | | | {r.statistic:+.2f}（p = {r.pvalue:.2g}） |")
    L += ["", "逐被试（y_cont）：", "", "| 数据集 | 被试 | K | 每 block 试验数 | 置换均值 |", "|---|---|---|---|---|"]
    for _, r in N[N["target"] == "y_cont"].sort_values(["ds", "K"]).iterrows():
        L.append(f"| {r['ds']} | {r['subject']} | {int(r['K'])} | {r['tpb']:.0f} | {r['mean']:+.4f} |")
    L.append("")

    # ②b 后果：随机水平当成 0 vs 置换均值
    L += ["### b. 后果：把随机水平当成 0（指标本身）vs 置换均值（提升），14 个主表预测器", "",
          "单侧分层符号秩（D1 + D4，同 s09m），各自在 14 × 2 目标内 BH-FDR；D4 单独另列中位数", "",
          "| 目标 | 预测器 | D1 指标中位 / 提升中位 | D4 指标中位 / 提升中位 | q（相对 0） | q（相对置换均值） | 结论变了 |", "|---|---|---|---|---|---|---|"]
    chance = {"y_cont": 0.0, "y_bin": 0.5}
    R = []
    for t in ("y_cont", "y_bin"):
        for lab, spec in cfg["main"].items():
            pv, pg, md = [], [], {}
            for d in M:
                s = per_subj(M[d], spec["exp"], spec["predictor"], t)
                pv.append((s["value"] - chance[t]).to_numpy())
                pg.append(s["gain"].to_numpy())
                md[d] = (s["value"].median(), s["gain"].median())
            R.append({"target": t, "label": lab, "md": md,
                      "p_raw": s09m.stratified_signed_rank(pv, "greater", 100_000, 0)["p"],
                      "p_gain": s09m.stratified_signed_rank(pg, "greater", 100_000, 0)["p"]})
    R = pd.DataFrame(R)
    for t in ("y_cont", "y_bin"):
        i = R["target"] == t
        R.loc[i, "q_raw"] = gs.bh_fdr(R.loc[i, "p_raw"].to_numpy())
        R.loc[i, "q_gain"] = gs.bh_fdr(R.loc[i, "p_gain"].to_numpy())
    for _, r in R.iterrows():
        ch = (r["q_raw"] < 0.05) != (r["q_gain"] < 0.05)
        L.append(f"| {r['target']} | {r['label']} | {r['md']['D1'][0]:+.3f} / {r['md']['D1'][1]:+.3f} | {r['md']['D4'][0]:+.3f} / {r['md']['D4'][1]:+.3f} | "
                 f"{r['q_raw']:.3g} | {r['q_gain']:.3g} | {'是' if ch else ''} |")
    nchg = {t: int(((R["target"] == t) & ((R["q_raw"] < 0.05) != (R["q_gain"] < 0.05))).sum()) for t in ("y_cont", "y_bin")}
    pos4 = {t: (int((R[R["target"] == t]["md"].map(lambda x: x["D4"][0] - chance[t] > 0)).sum()),
                int((R[R["target"] == t]["md"].map(lambda x: x["D4"][1] > 0)).sum())) for t in ("y_cont", "y_bin")}
    L += ["", f"- 结论变了的个数：y_cont {nchg['y_cont']} / 14，y_bin {nchg['y_bin']} / 14",
          f"- D4 单独“中位数 > 随机水平”的预测器个数（相对 0 / 相对置换均值）：y_cont {pos4['y_cont'][0]} / {pos4['y_cont'][1]}，y_bin {pos4['y_bin'][0]} / {pos4['y_bin'][1]}"]
    (OUT / "summary/f7_t1_methods.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    pd.concat([pd.DataFrame(rows), T.assign(part="1b"), R.drop(columns="md").assign(part="2b")]).to_csv(
        OUT / "summary/f7_t1_methods.csv", index=False)
    print("SUMMARY_F7 OK", nchg, pos4)


if __name__ == "__main__":
    main()
