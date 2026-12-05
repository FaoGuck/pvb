#!/usr/bin/env python
"""P208 汇总（docs/09 第 5 节，🔒 2026-12-02）。本地运行。

输入：--runs 给的若干运行目录（scripts/p208_train.py 的 out/runs/P208_<A|B>_d5/<时间>_<git7>/，同一方式可分几个任务跑），
      各目录里的 preds_*.parquet；P206 的 metrics.csv（线性头的 B3 与上限，作“另报”）。
每名患者 × 方式 × 变体：外层预测拼接后与 log 幅度的 Spearman（题 B 主）与逐刺激对内 Spearman（次要，与 P206 同一函数）。
判据（锁定）：每名患者“微调模型 − 同一预测头接经典特征（classical）”的题 B Spearman 差值，组水平 Wilcoxon 双侧；
  两种方式 × 模型 × 预训练 / 随机 一起 BH-FDR。另报：微调模型 − B3（线性头，P206 的 baseline B3）、与上限之比、逐刺激对内的同一比较。
输出：$PRJ_OUT/summary/p208_{subjects.csv,group.csv,report.md}
用法：PRJ_OUT=… python scripts/p208_summary.py --runs out/runs/P208_A_d5/<…>,out/runs/P208_B_d5/<…>
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CODE = Path(os.environ.get("PRJ_CODE", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(CODE))
from pvb.stats import group  # noqa: E402
from pvb.t2 import baselines as bl, fm  # noqa: E402

MAIN, SECOND = "spearman_amp_resp", "spearman_amp_within_pair"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, help="逗号分隔的运行目录（相对 $PRJ_OUT 的上一级或绝对路径）")
    ap.add_argument("--p206", default="", help="P206 运行目录（默认 runs/P206_eval_d5 最新）")
    ap.add_argument("--within-min", type=int, default=8)
    ap.add_argument("--exclude", default="", help="逗号分隔的被试（docs/09：另报去掉闸门 5 人 = UMCU01–05）")
    ap.add_argument("--suffix", default="", help="输出文件名后缀（如 _excl_gate），不覆盖主结果")
    a = ap.parse_args()
    out = Path(os.environ["PRJ_OUT"])
    parts = []
    for r in [x for x in a.runs.split(",") if x]:
        rd = Path(r) if Path(r).is_absolute() else out.parent / r
        mode = "A" if "P208_A_" in str(rd) else "B"
        for f in sorted(glob.glob(str(rd / "**" / "preds_*.parquet"), recursive=True)):   # 全量时每个进程一个 tag 子目录
            parts.append(pd.read_parquet(f).assign(mode=mode))
    P = pd.concat(parts, ignore_index=True)
    if "seed" not in P:
        P["seed"] = 0
    # 同一 (方式, 变体, 种子, 单位) 只留一份；再对种子取平均（docs/09 第 6 节：便宜变体 3 个种子，微调 1 个）
    P = P.drop_duplicates(["mode", "variant", "seed", "subject", "unit"])
    nseed = P.groupby(["mode", "variant"]).seed.nunique()
    P = P.groupby(["mode", "variant", "subject", "unit"], as_index=False).agg(
        pred=("pred", "mean"), amp_log=("amp_log", "first"), stim_pair=("stim_pair", "first"), channel=("channel", "first"))
    print("各变体的种子数：", nseed.to_dict())
    rows = []
    for (mode, v, s), g in P.groupby(["mode", "variant", "subject"]):
        g = g[np.isfinite(g.pred)]
        if len(g) < 10:
            continue
        wp, n_wp = fm.within_pair_spearman(g, g.amp_log, g.pred, a.within_min)
        rows.append(dict(mode=mode, variant=v, subject=s, n=len(g), **{MAIN: bl.safe_spearman(g.amp_log, g.pred), SECOND: wp}))
    S = pd.DataFrame(rows)
    ex = {x for x in a.exclude.split(",") if x}
    if ex:
        S = S[~S.subject.isin(ex)].reset_index(drop=True)
        print(f"去掉 {len(ex)} 名被试：", sorted(ex), "→ 剩", S.subject.nunique(), "名")
    p6 = Path(a.p206) if a.p206 else sorted((out / "runs" / "P206_eval_d5").glob("*_*"))[-1]
    M6 = pd.read_csv(p6 / "metrics.csv")
    ref = M6[(M6.model.isin(["baseline", "ceiling"])) & (M6.feature_set.isin(["B3", "split_half"]))]
    ref = ref.pivot_table(index="subject", columns=["feature_set", "metric"], values="value", aggfunc="first")
    G = []
    for mode in sorted(S["mode"].unique()):
        Sm = S[S["mode"] == mode]
        cl = Sm[Sm.variant == "classical"].set_index("subject")
        for v in sorted(set(Sm.variant) - {"classical"}):
            x = Sm[Sm.variant == v].set_index("subject")
            for k in (MAIN, SECOND):
                j = x.index.intersection(cl.index)
                # 判据族（第 5 节锁定）= 微调模型；zero、frozen 是 gate-3 / gate-4 后加的对照，只作另报
                G.append(dict(mode=mode, variant=v, compare="模型 − 同一头接经典", metric=k,
                              family=(v != "zero" and not v.endswith("-frozen")),
                              **group.summarize((x.loc[j, k] - cl.loc[j, k]).to_numpy(float), "two-sided")))
                if ("B3", k) in ref:
                    j2 = x.index.intersection(ref.index)
                    G.append(dict(mode=mode, variant=v, compare="模型 − B3（线性头）", metric=k, family=False,
                                  **group.summarize((x.loc[j2, k] - ref.loc[j2, ("B3", k)]).to_numpy(float), "two-sided")))
        for a_, b_, lab in [(f"{m}-frozen", "zero", "frozen − zero（冻结表征在距离之外）") for m in ("mvpformer_s", "mvpformer_s-rand")] + \
                           [(m, f"{m}-frozen", "微调 − frozen（微调在冻结表征之上）") for m in ("mvpformer_s", "mvpformer_s-rand")]:
            xa, xb = Sm[Sm.variant == a_].set_index("subject"), Sm[Sm.variant == b_].set_index("subject")
            j = xa.index.intersection(xb.index)
            if len(j):
                G.append(dict(mode=mode, variant=a_, compare=lab, metric=MAIN, family=False,
                              **group.summarize((xa.loc[j, MAIN] - xb.loc[j, MAIN]).to_numpy(float), "two-sided")))
        if ("B3", MAIN) in ref:
            j3 = cl.index.intersection(ref.index)
            G.append(dict(mode=mode, variant="classical", compare="同一头接经典 − B3（线性头）", metric=MAIN, family=False,
                          **group.summarize((cl.loc[j3, MAIN] - ref.loc[j3, ("B3", MAIN)]).to_numpy(float), "two-sided")))
    G = pd.DataFrame(G)
    fam = G.family.to_numpy(bool) & (G.metric == MAIN).to_numpy()
    G["q_family"] = np.nan
    G.loc[fam, "q_family"] = group.bh_fdr(G.loc[fam, "p"].to_numpy(float))       # 锁定：主指标、两种方式 × 模型 × 预训练 / 随机
    sd = out / "summary"; sd.mkdir(parents=True, exist_ok=True)
    S.to_csv(sd / f"p208_subjects{a.suffix}.csv", index=False); G.to_csv(sd / f"p208_group{a.suffix}.csv", index=False)
    med = S.groupby(["mode", "variant"])[[MAIN, SECOND]].median().round(4)
    if ("split_half", MAIN) in ref:
        med["上限中位"] = float(ref[("split_half", MAIN)].median())
    L = ["# P208 汇总（docs/09）", "", "- 运行：" + a.runs, f"- P206 参照：{p6.name}", f"- 去掉的被试：{sorted(ex) if ex else '无'}（剩 {S.subject.nunique()} 名）", "", "## 患者中位数", "", med.to_string(), "",
         "## 组水平（判据 = 题 B 主指标的“微调 − 同一头接经典”，q_family 一起 BH-FDR；其余为另报）", "",
         G[["mode", "variant", "compare", "metric", "n", "median", "ci_lo", "ci_hi", "n_pos", "p", "q_family"]].round(4).to_string(index=False)]
    (sd / f"p208_report{a.suffix}.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
