#!/usr/bin/env python
"""P127：关键差值的 95% 置信区间上界（docs/21 第 3 节 🔒 2026-12-14）。本地，几分钟。

用法:
    PRJ_OUT=D:/proj_LLM/proj/proj_PVB/out python scripts/p127_ci.py
输出: $PRJ_OUT/summary/p127_ci.{csv,md}

做法（与锁定原文一致）:
  - 逐被试数值直接调用已锁定分析的函数（不重算）：T1 合并主检验 = s09m_merged.per_dataset_values（variant main）；
    状态特征 = p119_stats.Gains（E119）；选层 = p120_stats 的同一构造（sel − 同窗口经典）
  - 统计量 = 合并中位数（D1、D4 逐被试值放在一起的中位数）；95% CI = 按数据集分层、被试有放回重抽 10 000 次，百分位
  - 分数据集的中位数与 CI 也给；只报告，不设最小有意义差值（docs/21 第 3 节）
"""
from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

CODE = Path(os.environ.get("PRJ_CODE", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(CODE))


def _load(name):
    spec = importlib.util.spec_from_file_location(name, CODE / "scripts" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


S9M, P119, P120 = _load("s09m_merged"), _load("p119_stats"), _load("p120_stats")
DS = ["d1", "d4"]
N_BOOT, SEED = 10_000, 0


def med(x) -> float:
    """排序后取中位数（本机 numpy 的中位数函数在这里会触发访问冲突，12-14 实测；结果等价）。"""
    x = np.sort(np.asarray(x, float))
    n = len(x)
    return float(x[n // 2]) if n % 2 else float(0.5 * (x[n // 2 - 1] + x[n // 2]))


def pct(x, q) -> float:
    """线性插值分位数（与 numpy 默认相同）。"""
    x = np.sort(np.asarray(x, float))
    pos = (len(x) - 1) * q / 100
    lo = int(np.floor(pos)); hi = min(lo + 1, len(x) - 1)
    return float(x[lo] + (x[hi] - x[lo]) * (pos - lo))


def boot(parts: dict) -> dict:
    """parts = {d1: array, d4: array}；合并中位数与分层自助 CI，外加各数据集的中位数与 CI。"""
    rng = np.random.default_rng(SEED)
    arrs = [np.asarray(parts[d], float) for d in DS]
    arrs = [a[np.isfinite(a)] for a in arrs]
    pooled = np.concatenate(arrs)
    bs = np.empty(N_BOOT)
    per = {d: np.empty(N_BOOT) for d in DS}
    for i in range(N_BOOT):
        smp = [a[rng.integers(0, len(a), len(a))] for a in arrs]
        bs[i] = med(np.concatenate(smp))
        for d, s in zip(DS, smp):
            per[d][i] = med(s)
    row = {"n": len(pooled), "median": med(pooled),
           "ci_lo": pct(bs, 2.5), "ci_hi": pct(bs, 97.5)}
    for d, a in zip(DS, arrs):
        row.update({f"n_{d}": len(a), f"median_{d}": med(a),
                    f"ci_lo_{d}": pct(per[d], 2.5), f"ci_hi_{d}": pct(per[d], 97.5)})
    return row


def main():
    out = Path(os.environ["PRJ_OUT"])
    rows = []

    # 1) T1 合并主检验（variant main）
    cfg = yaml.safe_load(open(CODE / "configs/stats/s09_t1_merged.yaml", encoding="utf-8"))
    vals = {}
    for name, key in cfg["variants"]["main"].items():
        rm = cfg["datasets"][key]["runs"]
        M = S9M.s09.load_metrics(out, rm, cfg["pca"])
        vals[name] = S9M.per_dataset_values(M, cfg, name, out, rm)
    prev1 = {d: vals[d][("main", "prev1", "", "y_cont")] for d in DS}
    keys = [k for k in vals["d1"] if k[0] == "paired" and k[3] == "y_cont"] + \
           [k for k in vals["d1"] if k[0] in ("partial",)] + [("main", "prev1", "", "y_cont")]
    for k in keys:
        r = boot({d: vals[d][k].to_numpy() for d in DS})
        rows.append({"source": "T1 合并主检验", "kind": k[0], "a": k[1], "b": k[2], "target": k[3], **r})

    # 2) P119 状态特征
    c119 = yaml.safe_load(open(CODE / "configs/stats/p119_t1sup.yaml", encoding="utf-8"))
    G = P119.Gains(out, c119)
    for a, b in [("P5_state_prev1", "prev1"), ("P2_phase_amp", None), ("P4_state", None)]:
        parts = {d: (G.g(d, "E119", a, "y_cont") - (G.g(d, "E119", b, "y_cont") if b else 0)).dropna().to_numpy() for d in DS}
        rows.append({"source": "P119 状态", "kind": "paired" if b else "gain", "a": a, "b": b or "", "target": "y_cont", **boot(parts)})

    # 3) P120 选层 − 同窗口经典
    c120 = yaml.safe_load(open(CODE / "configs/stats/s09_p120.yaml", encoding="utf-8"))
    excl = {d: {str(x).removeprefix("sub-") for x in c120.get("exclude", {}).get(d, [])} for d in DS}
    for w in c120["windows"]:
        for mo in c120["models"]:
            parts = {}
            for d in DS:
                p = pd.concat([P120.load(out, rd) for rd in c120["p120_runs"][d]], ignore_index=True)
                p = p[~p["subject"].str.removeprefix("sub-").isin(excl[d])]
                cl = P120.load(out, c120["ref_runs"][d]["E106b"])
                cl = cl[~cl["subject"].str.removeprefix("sub-").isin(excl[d])]
                se = p[(p["predictor"] == f"{mo}_sel_{w}") & (p["pool"].astype(str) == "sel") & (p["target"] == "y_cont")].set_index("subject")["gain"]
                c = cl[(cl["predictor"] == f"classical_{w}") & (cl["target"] == "y_cont")].set_index("subject")["gain"]
                j = se.index.intersection(c.index)
                parts[d] = (se[j] - c[j]).to_numpy()
            rows.append({"source": "P120 选层", "kind": "paired", "a": f"{mo}_sel_{w}", "b": f"classical_{w}", "target": "y_cont", **boot(parts)})

    T = pd.DataFrame(rows)
    pm = med(np.concatenate([prev1[d].to_numpy() for d in DS]))
    T["ci_hi_rel_prev1"] = T["ci_hi"] / pm
    sd = out / "summary"
    T.to_csv(sd / "p127_ci.csv", index=False)
    L = ["# P127：关键差值的 95% CI 上界（docs/21 第 3 节 🔒）", "",
         f"- 合并中位数（D1 + D4 逐被试值）；按数据集分层自助 {N_BOOT} 次；prev1 合并中位增益 = {pm:+.3f}（“上界 / prev1” 列用它）", "",
         "| 来源 | 比较 | n | 合并中位 [95% CI] | 上界 / prev1 | D1 中位 [CI] | D4 中位 [CI] |", "|---|---|---|---|---|---|---|"]
    for _, r in T.iterrows():
        lab = f"偏相关 {r.a} {r.b}" if r.kind == "partial" else (f"{r.a} − {r.b}" if r.b else r.a)
        L.append(f"| {r.source} | {lab} | {r.n} | {r['median']:+.3f} [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}] | {r.ci_hi_rel_prev1:.2f} | "
                 f"{r.median_d1:+.3f} [{r.ci_lo_d1:+.3f}, {r.ci_hi_d1:+.3f}] | {r.median_d4:+.3f} [{r.ci_lo_d4:+.3f}, {r.ci_hi_d4:+.3f}] |")
    (sd / "p127_ci.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"[P127] {len(T)} 行 → {sd / 'p127_ci.md'}")


if __name__ == "__main__":
    main()
