#!/usr/bin/env python
"""P213 路径 F / E 验收的随机底线（12-07，事后 / 探索性；Yunkai “先测底线”）。

问题：第 3.1 节验收“F 与 E 逐被试 Spearman ≥ 0.95”里，两条路径的标签与观测段是独立随机抽取的。
底线 = 同一条路径 F 只换噪声种子（p213_sim_eval.py --noise-seeds）后，F 与 F′ 的逐被试相关。
比较：F–E 与 F–F′、F′–F″（同一套条件、同一批被试、两条件合算，与 p213_path_e.py 同一算法）。
用法：python scripts/p213_floor.py --f-run <P213_sim_d5 运行目录> --e-run <P213_path_e 运行目录> --floor-run <P213_floor 运行目录>
输出：写进 --floor-run 目录的 floor.md、floor.csv
"""
from __future__ import annotations

import argparse
import itertools
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CODE = Path(os.environ.get("PRJ_CODE", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(CODE))
from pvb.sim import patient as pt  # noqa: E402

CONDS = ["h0.00_real_low", "h1.00_real_low"]
SETS = ["B0", "B0+B2", "B3", "B0+B4", "B3+B4"]


def table(m: pd.DataFrame) -> pd.DataFrame:
    m = m[(m["model"] == "base") & (m["metric"] == pt.MAIN) & m["feature_set"].isin(SETS)]
    return m.set_index(["cond", "subject", "feature_set"])["value"]


def rho(a: pd.Series, b: pd.Series, s: str) -> tuple[float, float, int]:
    j = pd.concat([a.xs(s, level="feature_set"), b.xs(s, level="feature_set")], axis=1, join="inner").dropna()
    return float(j.iloc[:, 0].corr(j.iloc[:, 1], method="spearman")), float((j.iloc[:, 1] - j.iloc[:, 0]).std()), len(j)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--f-run", required=True)
    ap.add_argument("--e-run", required=True)
    ap.add_argument("--floor-run", required=True)
    a = ap.parse_args()
    F = pd.read_csv(Path(a.f_run) / "metrics.csv")
    F = table(F[F["cond"].isin(CONDS)])
    E = table(pd.read_csv(Path(a.e_run) / "metrics_E.csv"))
    G = pd.read_csv(Path(a.floor_run) / "metrics.csv")
    seeds = sorted(G["noise_seed"].unique())
    R = {0: F, "E": E}
    for ns in seeds:
        g = G[G["noise_seed"] == ns].assign(cond=lambda d: d["cond"].str.replace(f"_n{ns}$", "", regex=True))
        R[int(ns)] = table(g)
    subs = sorted(set(E.index.get_level_values("subject")))
    R = {k: v[v.index.get_level_values("subject").isin(subs)] for k, v in R.items()}
    rows = []
    for s in SETS:
        for x, y in itertools.combinations(R, 2):
            r, sd, n = rho(R[x], R[y], s)
            kind = "F–E" if (x == 0 and y == "E") else ("E–F′" if "E" in (x, y) else "F–F′")
            rows.append(dict(feature_set=s, a=str(x), b=str(y), kind=kind, rho=r, sd_diff=sd, n=n))
    T = pd.DataFrame(rows)
    T.to_csv(Path(a.floor_run) / "floor.csv", index=False)
    L = ["# P213 路径 F / E 验收的随机底线（事后 / 探索性）", "",
         f"- F：{a.f_run}", f"- E：{a.e_run}", f"- F′：{a.floor_run}（噪声种子 {seeds}；种子 0 = F）", f"- 被试 {len(subs)} 人 × {CONDS}，两条件合算",
         "", "| 集合 | F–E ρ | F–F′ ρ（中位，范围；{} 对） | E–F′ ρ（中位） | 差的 SD：F–E / F–F′ 中位 |".format(
             int((T.kind == 'F–F′').sum() / len(SETS))), "|---|---|---|---|---|"]
    for s in SETS:
        t = T[T.feature_set == s]
        fe, ff, ef = t[t.kind == "F–E"].iloc[0], t[t.kind == "F–F′"], t[t.kind == "E–F′"]
        L.append(f"| {s} | {fe.rho:.3f} | {ff.rho.median():.3f}（{ff.rho.min():.3f}–{ff.rho.max():.3f}） | {ef.rho.median():.3f} | "
                 f"{fe.sd_diff:.3f} / {ff.sd_diff.median():.3f} |")
    ff = T[T.kind == "F–F′"]
    L += ["", f"- F–F′ 达到 0.95 的比例：{(ff.rho >= 0.95).mean():.2f}（{len(ff)} 个 集合 × 种子对）"]
    (Path(a.floor_run) / "floor.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
