#!/usr/bin/env python
"""P118：统一协议下的 T1 排行表（D1 + D4）。只整理已有结果，不重新计算任何检验。

用法（本地，几十秒）:
    PRJ_OUT=D:/proj_LLM/proj/proj_PVB/out python scripts/p118_t1_board.py --cfg configs/stats/s09_t1_merged.yaml
输入: 配置里写死的各运行 metrics.csv（与 s09m_merged.py 同一批）；out/summary/t1m_{main,sval}_tests.csv（合并检验的 Z、q）
输出: $PRJ_OUT/summary/p118_t1_board.{csv,md}

主表 = 合并检验比较族里的 14 个预测器（判定族，不另做检验）：每个数据集的 绝对指标中位数、提升中位数（指标 − 置换均值）、
逐被试置换 p < 0.05 的人数；合并 Z / q 直接取 t1m_main_tests.csv；D4 S_val 的提升中位数并列。按合并 Z 排序。
附表 = 各运行里其余全部预测器（W05 / W2 窗口、末 1 s / meanpool / c4 池化、相位、prev3、prev1_resid…）：只给中位数，标“探索性”。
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

CODE = Path(os.environ.get("PRJ_CODE", Path(__file__).resolve().parents[1]))
OUT = Path(os.environ.get("PRJ_OUT", CODE.parent / "out"))
sys.path.insert(0, str(CODE))
_spec = importlib.util.spec_from_file_location("s09_stats", CODE / "scripts" / "s09_stats.py")
s09 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(s09)

TARGETS = ["y_cont", "y_bin"]
METRIC = {"y_cont": "Spearman", "y_bin": "AUC"}


def strip(s):
    return s.astype(str).str.removeprefix("sub-")


def load(cfg, key, excl):
    M = s09.load_metrics(OUT, cfg["datasets"][key]["runs"], cfg["pca"])
    return M[~strip(M["subject"]).isin(excl)]


def summ(rows):
    g = rows.groupby("subject").agg(value=("value", "mean"), gain=("gain", "mean"), p=("p_perm", "median"))
    return {"n": len(g), "value": g["value"].median(), "gain": g["gain"].median(),
            "gain_q1": g["gain"].quantile(.25), "gain_q3": g["gain"].quantile(.75), "n_sig": int((g["p"] < 0.05).sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", default=str(CODE / "configs/stats/s09_t1_merged.yaml"))
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.cfg, encoding="utf-8"))
    excl4 = {str(x).removeprefix("sub-") for x in cfg["exclude"]["d4"]}
    D = {"d1": load(cfg, "d1_tie", set()), "d4": load(cfg, "d4_main", excl4), "d4s": load(cfg, "d4_sval", excl4)}
    T = pd.read_csv(OUT / "summary/t1m_main_tests.csv")
    Ts = pd.read_csv(OUT / "summary/t1m_sval_tests.csv")
    rows = []
    for lab, spec in cfg["main"].items():
        for t in TARGETS:
            r = {"label": lab, "target": t}
            for k, M in D.items():
                s = summ(M[(M["exp"] == spec["exp"]) & (M["predictor"] == spec["predictor"]) & (M["target"] == t)])
                for f, v in s.items():
                    r[f"{k}_{f}"] = v
            tt = T[(T["kind"] == "main") & (T["a"] == lab) & (T["target"] == t)].iloc[0]
            ts = Ts[(Ts["kind"] == "main") & (Ts["a"] == lab) & (Ts["target"] == t)].iloc[0]
            r.update(Z=tt["Z"], q=tt["q"], q_sval=ts["q"])
            # 同窗口经典对照（模型类才有）
            cmp = T[(T["kind"] == "paired") & (T["a"] == lab) & (T["b"].astype(str).str.startswith("classical")) & (T["target"] == t)]
            r["vs_classical"] = "" if cmp.empty else f"{cmp.iloc[0]['b']}: D1 {cmp.iloc[0]['median_d1']:+.3f} / D4 {cmp.iloc[0]['median_d4']:+.3f}，q={cmp.iloc[0]['q']:.3g}"
            rows.append(r)
    B = pd.DataFrame(rows)
    # 附表：其余全部预测器
    used = {(v["exp"], v["predictor"]) for v in cfg["main"].values()}
    ext = []
    for k in ("d1", "d4"):
        M = D[k]
        for (e, p), g in M.groupby(["exp", "predictor"]):
            if (e, p) in used or g["layer"].nunique() > 1:
                continue
            for t in TARGETS:
                gg = g[g["target"] == t]
                if gg.empty:
                    continue
                s = summ(gg)
                ext.append({"ds": k, "exp": e, "predictor": p, "target": t, **s})
    X = pd.DataFrame(ext)
    # 合理性检查：主表的 D1 / D4 中位数提升应与 t1m_main_tests.csv 的 median_d1 / median_d4 相同
    for _, r in B.iterrows():
        tt = T[(T["kind"] == "main") & (T["a"] == r["label"]) & (T["target"] == r["target"])].iloc[0]
        assert abs(r["d1_gain"] - tt["median_d1"]) < 1e-9 and abs(r["d4_gain"] - tt["median_d4"]) < 1e-9, r["label"]
        assert r["d1_n"] == 20 and r["d4_n"] == 12, r["label"]
    out = OUT / "summary"
    B.to_csv(out / "p118_t1_board.csv", index=False)
    X.to_csv(out / "p118_t1_board_extra.csv", index=False)

    L = ["# P118：T1 排行表（D1 + D4，统一协议）", "",
         "- 数据：与 T1 合并主检验同一批运行（`configs/stats/s09_t1_merged.yaml`）；D1 20 人（`_tie`）、D4 主分析 12 人（CON015 不进）",
         "- 指标：y_cont = 去漂移 ln MEP 的 Spearman，y_bin = block 内高 / 低的 AUC；**提升 = 指标 − 同一被试 1 000 次 block 内置换的均值**；“显著人数” = 逐被试置换 p < 0.05",
         "- Z、q：合并主检验（分层符号秩，同一目标内全部比较一起 BH-FDR），直接取 `t1m_main_tests.csv`；S_val 的 q 取 `t1m_sval_tests.csv`；按 Z 排序",
         "- 表征都是**末层**（REVE 第 22 层、LaBraM / CBraMod 第 12 层）、meanpool（reve_c4 = C4 局部池化）；PVB 没有做全部层的扫描（S2R 88 个配置已经没有一个超过经典），00 第 5.1 节“层与池化由内层交叉验证选”未执行 → 写为偏离",
         ""]
    for t in TARGETS:
        L += [f"## {t}（{METRIC[t]}）", "",
              "| 排名 | 预测器 | D1 指标 | D1 提升 [四分位] | D1 显著 | D4 指标 | D4 提升 [四分位] | D4 显著 | D4 S_val 提升 | 合并 Z | q | q（S_val） | 对同窗口经典 |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        b = B[B["target"] == t].sort_values("Z", ascending=False)
        for i, (_, r) in enumerate(b.iterrows(), 1):
            L.append(f"| {i} | {r['label']} | {r['d1_value']:.3f} | {r['d1_gain']:+.3f} [{r['d1_gain_q1']:+.3f}, {r['d1_gain_q3']:+.3f}] | {r['d1_n_sig']}/20 | "
                     f"{r['d4_value']:.3f} | {r['d4_gain']:+.3f} [{r['d4_gain_q1']:+.3f}, {r['d4_gain_q3']:+.3f}] | {r['d4_n_sig']}/12 | {r['d4s_gain']:+.3f} | "
                     f"{r['Z']:.2f} | {r['q']:.3g} | {r['q_sval']:.3g} | {r['vs_classical']} |")
        L.append("")
    L += ["## 附表：其余预测器（探索性，只列中位数、不做检验）", "",
          "| 数据集 | 实验 | 预测器 | 目标 | n | 指标中位 | 提升中位 | 显著人数 |", "|---|---|---|---|---|---|---|---|"]
    for _, r in X.sort_values(["target", "ds", "exp", "predictor"]).iterrows():
        L.append(f"| {r['ds']} | {r['exp']} | {r['predictor']} | {r['target']} | {r['n']} | {r['value']:.3f} | {r['gain']:+.3f} | {r['n_sig']} |")
    (out / "p118_t1_board.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("SUMMARY_P118 OK rows", len(B), "extra", len(X))


if __name__ == "__main__":
    main()
