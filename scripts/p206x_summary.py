#!/usr/bin/env python
"""P206x 汇总：R1–R4 全部比较一起 BH-FDR（docs/08 第 2 节，🔒 2026-12-02；探索性）。本地运行，几秒。

读 $PRJ_OUT/runs/P206x_*/<最新>/group.tsv（每个运行内：每个模型 B0+M − B0、B0+M − (B0+B2)、B3+M − B3 × 题 B 主指标 / 逐刺激对内，
双侧 Wilcoxon），合在一起做 BH-FDR → $PRJ_OUT/summary/p206x_{all.csv,report.md}。另附 P206（锁定读法）的同一张表作参照（不进 FDR）。
用法：PRJ_OUT=D:/proj_LLM/proj/proj_PVB/out python scripts/p206x_summary.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CODE = Path(os.environ.get("PRJ_CODE", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(CODE))
from pvb.stats import group  # noqa: E402

MAIN, SECOND = "spearman_amp_resp", "spearman_amp_within_pair"
COMPS = ["B0+M − B0", "B0+M − B0+B2", "B3+M − B3"]


def latest(d: Path) -> Path | None:
    c = sorted(p for p in d.iterdir() if (p / "DONE").exists()) if d.exists() else []
    return c[-1] if c else None


def p206_reference(out: Path) -> pd.DataFrame:
    """P206（锁定读法）的同三个比较，从 metrics.csv 重算（B0+M − B0+B2 在 P206 的 group.tsv 里没有）。"""
    rd = latest(out / "runs" / "P206_eval_d5")
    if rd is None:
        return pd.DataFrame()
    m = pd.read_csv(rd / "metrics.csv")
    piv = m.pivot_table(index="subject", columns=["model", "feature_set", "metric"], values="value", aggfunc="first")
    rows = []
    for mo in sorted({c[0] for c in piv.columns} - {"baseline", "ceiling"}):
        for comp in COMPS:
            a_s, b_s = comp.split(" − ")
            for k in (MAIN, SECOND):
                a, b = (mo, a_s, k), ("baseline", b_s, k)
                if a in piv and b in piv:
                    rows.append(dict(check="P206", model=mo, compare=comp, metric=k,
                                     **group.summarize((piv[a] - piv[b]).to_numpy(float), "two-sided")))
    return pd.DataFrame(rows)


def main():
    out = Path(os.environ["PRJ_OUT"])
    parts, used = [], []
    for d in sorted((out / "runs").glob("P206x_R*")):
        rd = latest(d)
        if rd is None or not (rd / "group.tsv").exists() or (rd / "group.tsv").stat().st_size == 0:
            print(f"跳过 {d.name}：没有完整的 group.tsv（拉取不完整？）"); continue
        g = pd.read_csv(rd / "group.tsv", sep="\t")
        g.insert(0, "check", d.name.removeprefix("P206x_"))
        parts.append(g); used.append(f"{d.name}/{rd.name}")
    if not parts:
        print("没有 P206x 结果"); return
    A = pd.concat(parts, ignore_index=True)
    A["q_all"] = group.bh_fdr(A["p"].to_numpy(float))          # 锁定：R1–R4 全部一起
    ref = p206_reference(out)
    sd = out / "summary"; sd.mkdir(parents=True, exist_ok=True)
    A.to_csv(sd / "p206x_all.csv", index=False)
    ref.to_csv(sd / "p206x_p206ref.csv", index=False)
    L = ["# P206x 汇总（探索性，docs/08；R1–R4 全部比较一起 BH-FDR）", "", "- 运行：" + "；".join(used), "",
         "每格 = 患者中位差值（q_all）；P206 行 = 锁定读法的参照（不进 FDR）", ""]
    for k, lab in ((MAIN, "题 B 主指标"), (SECOND, "逐刺激对内")):
        for comp in COMPS:
            T = pd.concat([ref.assign(q_all=np.nan), A], ignore_index=True)
            T = T[(T["metric"] == k) & (T["compare"] == comp)]   # 不能写 T.compare：与 DataFrame.compare 方法同名
            if T.empty:
                continue
            T["cell"] = [f"{m:+.3f}" + ("" if np.isnan(q) else f"（{q:.3g}）") for m, q in zip(T["median"], T["q_all"])]
            W = T.pivot_table(index="model", columns="check", values="cell", aggfunc="first")
            W = W[[c for c in ["P206"] + sorted(set(W.columns) - {"P206"}) if c in W]]
            try:
                tab = W.to_markdown()
            except ImportError:              # 没装 tabulate
                tab = W.to_string()
            L += [f"## {lab}：{comp}", "", tab, ""]
    (sd / "p206x_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
