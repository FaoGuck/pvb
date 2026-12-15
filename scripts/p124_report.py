#!/usr/bin/env python
"""P124 / P125 汇总（docs/21 第 1、2 节 🔒 2026-12-14）。本地，几分钟。先跑 s09m_merged.py --variant cd / ld。

用法:
    PRJ_OUT=D:/proj_LLM/proj/proj_PVB/out python scripts/p124_report.py
输出: $PRJ_OUT/summary/p124_compare.{csv,md}、p125_tests.{csv,md}

P124：四个主结论（同 P117，docs/14 第 2 节）在 main / cd / ld 下并排；标签：
  同 = 合并 Z 同号且 q < 0.05 判定相同；边缘 = 只有主分析或变体 0.01 < q < 0.10 的那一项显著性变；显著性变 = 其他显著性变化；符号反 = Z 异号
P125：新族 3 检验（H1 classical_W4_prev5 − prev5、H2 classical_W1_prev5 − prev5、H3 prev5 − prev1），每个目标定义（main / cd / ld）
  与每个目标（y_cont / y_bin）各一族 BH-FDR；分层符号秩，H1 / H2 单侧 > 0（判据“显著 > 0 即推翻”），H3 双侧；合并中位数 + 分层自助 95% CI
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
from pvb.stats import group as gs  # noqa: E402


def _load(name):
    spec = importlib.util.spec_from_file_location(name, CODE / "scripts" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


S9M, P127 = _load("s09m_merged"), _load("p127_ci")
DS = ["d1", "d4"]
CONC = {("paired", "reve_W1", "classical_W1"): "①", ("paired", "labram_W1", "classical_W1"): "①",
        ("paired", "cbramod_W1", "classical_W1"): "①", ("paired", "reve_W4", "classical_W4"): "①",
        ("paired", "labram_W4", "classical_W4"): "①", ("paired", "cbramod_W4", "classical_W4"): "①",
        ("paired", "reve_c4_W4", "classical_W4"): "①", ("paired", "prev1", "classical_W4"): "②",
        ("paired", "classical_W4_prev1", "prev1"): "③", ("partial", "classical_W1", "| prev1"): "③",
        ("partial", "classical_W4", "| prev1"): "③", ("paired", "reve_W4", "random_reve_W4"): "④",
        ("paired", "labram_W4", "random_labram_W4"): "④", ("paired", "cbramod_W4", "random_cbramod_W4"): "④"}


def label(zm, qm, zv, qv) -> str:
    if np.sign(zm) != np.sign(zv):
        return "符号反"
    if (qm < 0.05) == (qv < 0.05):
        return "同"
    return "边缘" if (0.01 < qm < 0.10) or (0.01 < qv < 0.10) else "显著性变"


def compare(sd: Path) -> pd.DataFrame:
    T = {v: pd.read_csv(sd / f"t1m_{v}_tests.csv").fillna({"b": ""}) for v in ("main", "cd", "ld")}
    rows = []
    for (k, a, b), c in CONC.items():
        for t in ("y_cont", "y_bin"):
            r = {"结论": c, "类": k, "a": a, "b": b, "目标": t}
            ok = True
            for v, df in T.items():
                x = df[(df.kind == k) & (df.a == a) & (df.b == b) & (df.target == t)]
                if x.empty:
                    ok = False
                    break
                r[f"{v}_Z"], r[f"{v}_q"] = float(x.Z.iloc[0]), float(x.q.iloc[0])
                r[f"{v}_med_d1"], r[f"{v}_med_d4"] = float(x.median_d1.iloc[0]), float(x.median_d4.iloc[0])
            if not ok:
                continue
            for v in ("cd", "ld"):
                r[v] = label(r["main_Z"], r["main_q"], r[f"{v}_Z"], r[f"{v}_q"])
            rows.append(r)
    return pd.DataFrame(rows)


def p125(out: Path, cfg: dict) -> pd.DataFrame:
    runs = {"main": {d: f"E110_history_{d}_p125" for d in DS},
            "cd": {d: cfg["datasets"][f"{d}_p124cd"]["runs"]["E110"] for d in DS},
            "ld": {d: cfg["datasets"][f"{d}_p124ld"]["runs"]["E110"] for d in DS}}
    excl = {d: {str(x).removeprefix("sub-") for x in cfg.get("exclude", {}).get(d, [])} for d in DS}
    H = [("H1", "classical_W4_prev5", "prev5", "greater"), ("H2", "classical_W1_prev5", "prev5", "greater"),
         ("H3", "prev5", "prev1", "two-sided")]
    rows = []
    for v, rr in runs.items():
        G = {}
        for d in DS:
            p = out / "runs" / rr[d]
            if not (p / "metrics.csv").exists():
                p = sorted(x for x in p.iterdir() if (x / "DONE").exists())[-1]
            m = pd.read_csv(p / "metrics.csv")
            m = m[m["pca"].astype(str) == "none"]
            m = m[~m["subject"].astype(str).str.removeprefix("sub-").isin(excl[d])]
            m["gain"] = m["value"] - m["null_mean"]
            G[d] = m
        for t in ("y_cont", "y_bin"):
            fam = []
            for h, a, b, alt in H:
                parts = {}
                for d in DS:
                    ga = G[d][(G[d].predictor == a) & (G[d].target == t)].set_index("subject")["gain"]
                    gb = G[d][(G[d].predictor == b) & (G[d].target == t)].set_index("subject")["gain"]
                    j = ga.index.intersection(gb.index)
                    parts[d] = (ga[j] - gb[j]).to_numpy()
                st = S9M.stratified_signed_rank([parts[d] for d in DS], alt, 100_000, 0)
                fam.append({"target_def": v, "target": t, "H": h, "a": a, "b": b, "alt": alt, **st, **P127.boot(parts)})
            q = gs.bh_fdr(np.array([r["p"] for r in fam]))
            for r, qq in zip(fam, q):
                r["q"] = qq
            rows += fam
    return pd.DataFrame(rows)


def main():
    out = Path(os.environ["PRJ_OUT"])
    sd = out / "summary"
    cfg = yaml.safe_load(open(CODE / "configs/stats/s09_t1_merged.yaml", encoding="utf-8"))
    C = compare(sd)
    C.to_csv(sd / "p124_compare.csv", index=False)
    f = lambda z, q: f"{z:+.2f} / {q:.3f}"
    L = ["# P124 去漂移变体：四个主结论（docs/21 第 1.3 节，读法同 P117）", "",
         "同 = Z 同号且 q < 0.05 判定相同；边缘 = 只有 0.01 < q < 0.10 那一项变化；显著性变 = 其他；符号反 = Z 异号。中位数 = D1 / D4 逐被试差值中位", "",
         "| 结论 | 比较 | 目标 | main Z / q | CD Z / q | LD Z / q | CD | LD | 中位 main（D1 / D4） | 中位 CD | 中位 LD |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in C.sort_values(["结论", "目标", "a"]).iterrows():
        lab = f"偏相关 {r.a} {r.b}" if r["类"] == "partial" else f"{r.a} − {r.b}"
        L.append(f"| {r['结论']} | {lab} | {r['目标']} | {f(r.main_Z, r.main_q)} | {f(r.cd_Z, r.cd_q)} | {f(r.ld_Z, r.ld_q)} | {r.cd} | {r.ld} | "
                 f"{r.main_med_d1:+.3f} / {r.main_med_d4:+.3f} | {r.cd_med_d1:+.3f} / {r.cd_med_d4:+.3f} | {r.ld_med_d1:+.3f} / {r.ld_med_d4:+.3f} |")
    (sd / "p124_compare.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    P = p125(out, cfg)
    P.to_csv(sd / "p125_tests.csv", index=False)
    L = ["# P125 多阶历史（docs/21 第 2 节）：H1 / H2 显著 > 0 即推翻“脑电在历史之上无增量”；H3 只报告", "",
         "| 目标定义 | 目标 | 检验 | 比较 | Z | p | q | 合并中位 [95% CI] | D1 / D4 中位 |", "|---|---|---|---|---|---|---|---|---|"]
    for _, r in P.iterrows():
        L.append(f"| {r.target_def} | {r.target} | {r.H} | {r.a} − {r.b} | {r.Z:+.2f} | {r.p:.3g} | {r.q:.3g} | "
                 f"{r['median']:+.3f} [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}] | {r.median_d1:+.3f} / {r.median_d4:+.3f} |")
    (sd / "p125_tests.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("[P124/P125] →", sd / "p124_compare.md", sd / "p125_tests.md")


if __name__ == "__main__":
    main()
