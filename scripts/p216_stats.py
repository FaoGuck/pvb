#!/usr/bin/env python
"""P216 外部复验（Mayo）的组水平统计（设计锁定 00 第 14 节 2026-12-09、docs/17 第 5 节）。本地运行，几秒。

读 $PRJ_OUT/runs/P206_eval_d5/<最新>/metrics.csv（PRJ_OUT = out/p216：Mayo 的结果；目录名沿用脚本的 “_d5”）。
④ 主判据（题 B，spearman_amp_resp）：6 个预训练模型 (B0+M) − (B0+B2) 逐患者，患者间双侧 Wilcoxon，6 个一起 BH-FDR。
   任一 q < 0.05 且中位 > 0 → “模型不超过经典连接度”在外部数据上不成立。另报中位 < 0 的个数与自助 95 % CI。
⑤ 次要：B0+M − B0（12 个版本一起 BH-FDR）、B3+M − B3（12 个版本一起 BH-FDR）；上限与 B0 / B0+B2 / B3 中位。
   逐刺激对内指标（spearman_amp_within_pair）同样列出（与 D5 的 P206 报告一致，标次要）。
⑥ 探索性：SEEG（HAP / VTC / CAR）与 ECoG（MAYO）分组，不做 FDR。
D5 的同一张表作参照（D5_OUT，默认 ../out；不进 FDR）。
输出：$PRJ_OUT/summary/p216_{tests.csv,subject_diffs.csv,report.md}
用法：PRJ_OUT=D:/proj_LLM/proj/proj_PVB/out/p216 python scripts/p216_stats.py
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
from pvb.t2.suppl import PRETRAINED  # noqa: E402

MAIN, SECOND = "spearman_amp_resp", "spearman_amp_within_pair"
ALL12 = [m for p in PRETRAINED for m in (p, p + "-rand")]
FAMILIES = [("主判据", "B0+M − B0+B2", PRETRAINED), ("次要", "B0+M − B0", ALL12), ("次要", "B3+M − B3", ALL12)]


def latest(d: Path) -> Path | None:
    c = sorted(p for p in d.iterdir() if (p / "DONE").exists()) if d.exists() else []
    return c[-1] if c else None


def modality(sub: str) -> str:
    return "ECoG" if sub.removeprefix("sub-").startswith("MAYO") else "SEEG"


def diffs(m: pd.DataFrame, metric: str) -> pd.DataFrame:
    piv = m[m.metric == metric].pivot_table(index="subject", columns=["model", "feature_set"], values="value", aggfunc="first")
    rows = []
    for _, comp, models in FAMILIES:
        a_s, b_s = comp.split(" − ")
        for mo in models:
            a, b = (mo, a_s), ("baseline", b_s)
            if a in piv and b in piv:
                d = piv[a] - piv[b]
                rows += [dict(subject=s, model=mo, comp=comp, metric=metric, diff=v) for s, v in d.items()]
    return pd.DataFrame(rows)


def tests(D: pd.DataFrame, by_group: bool = False) -> pd.DataFrame:
    rows = []
    for fam, comp, models in FAMILIES:
        for metric in (MAIN, SECOND):
            sub = D[(D["comp"] == comp) & (D["metric"] == metric)]
            groups = [("全部", sub)] if not by_group else [(g, x) for g, x in sub.groupby(sub.subject.map(modality))]
            for gname, x in groups:
                part = []
                for mo in models:
                    v = x.loc[x.model == mo, "diff"].to_numpy(float)
                    part.append(dict(family=fam, comp=comp, metric=metric, group=gname, model=mo,
                                     **group.summarize(v, "two-sided"), n_neg=int((v[np.isfinite(v)] < 0).sum())))
                P = pd.DataFrame(part)
                P["q"] = group.bh_fdr(P["p"].to_numpy(float)) if not by_group else np.nan
                rows.append(P)
    return pd.concat(rows, ignore_index=True)


def fmt(T: pd.DataFrame) -> str:
    T = T.copy()
    for c in ("median", "ci_lo", "ci_hi", "r_rb"):
        T[c] = T[c].map(lambda v: f"{v:+.3f}")
    for c in ("p", "q"):
        T[c] = T[c].map(lambda v: "" if pd.isna(v) else f"{v:.3g}")
    cols = ["model", "n", "median", "ci_lo", "ci_hi", "n_pos", "n_neg", "p", "q", "r_rb"]
    try:
        return T[cols].to_markdown(index=False)
    except ImportError:
        return T[cols].to_string(index=False)


def main():
    out = Path(os.environ["PRJ_OUT"])
    rd = latest(out / "runs" / "P206_eval_d5")
    assert rd is not None, f"{out}/runs/P206_eval_d5 下没有完成的运行"
    m = pd.read_csv(rd / "metrics.csv")
    D = pd.concat([diffs(m, MAIN), diffs(m, SECOND)], ignore_index=True)
    T = tests(D)
    G = tests(D, by_group=True)
    sd = out / "summary"; sd.mkdir(parents=True, exist_ok=True)
    D.assign(modality=D.subject.map(modality)).to_csv(sd / "p216_subject_diffs.csv", index=False)
    pd.concat([T.assign(scope="判据"), G.assign(scope="探索性分组")]).to_csv(sd / "p216_tests.csv", index=False)

    # 上限与基线中位
    lvl = m[m.metric == MAIN].pivot_table(index="subject", columns=["model", "feature_set"], values="value", aggfunc="first")
    base = {f"{a}/{b}": lvl[(a, b)].median() for a, b in [("ceiling", "split_half"), ("baseline", "B0"), ("baseline", "B0+B2"),
                                                          ("baseline", "B3")] if (a, b) in lvl}
    nsub = lvl.shape[0]
    mods = pd.Series(lvl.index).map(modality).value_counts().to_dict()

    # D5 参照
    d5 = latest(Path(os.environ.get("D5_OUT", out.parent)) / "runs" / "P206_eval_d5")
    ref = tests(pd.concat([diffs(pd.read_csv(d5 / "metrics.csv"), MAIN)])) if d5 else pd.DataFrame()

    main_t = T[(T.family == "主判据") & (T.metric == MAIN)]
    sig_pos = main_t[(main_t.q < 0.05) & (main_t["median"] > 0)]
    sig_neg = main_t[(main_t.q < 0.05) & (main_t["median"] < 0)]
    verdict = ("**⚠ 复验不成立：有模型显著超过经典连接度（B0+B2）——论文结论要改**：" + "、".join(sig_pos.model)
               if len(sig_pos) else "**复验成立：6 个预训练模型都没有显著超过 B0+B2**")
    L = ["# P216 外部复验（Mayo）组水平统计", "",
         f"- 运行：`{rd.relative_to(out)}`；可评估患者 {nsub} 人（{mods}）", "- 判据（🔒 00 第 14 节 2026-12-09）：见 docs/17 第 5 节", "",
         "## 主判据：题 B Spearman，(B0+M) − (B0+B2)，6 个预训练模型一起 BH-FDR", "",
         verdict + f"；中位 < 0 的模型 {int((main_t['median'] < 0).sum())} / 6；显著 < 0 的 {len(sig_neg)} 个"
         + (f"（{'、'.join(sig_neg.model)}）" if len(sig_neg) else ""), "", fmt(main_t), "",
         "## 上限与基线（题 B Spearman 患者中位）", "", "；".join(f"{k} {v:.3f}" for k, v in base.items()), ""]
    for fam, comp, _ in FAMILIES:
        for metric, lab in ((MAIN, "题 B 主指标"), (SECOND, "逐刺激对内（次要）")):
            if fam == "主判据" and metric == MAIN:
                continue
            L += [f"## {fam}：{comp}，{lab}", "", fmt(T[(T["comp"] == comp) & (T.metric == metric)]), ""]
    L += ["## 探索性：SEEG / ECoG 分组（题 B 主指标，不做 FDR）", ""]
    for comp in ("B0+M − B0+B2", "B0+M − B0"):
        for g in ("SEEG", "ECoG"):
            x = G[(G["comp"] == comp) & (G.metric == MAIN) & (G.group == g)]
            if len(x):
                L += [f"### {comp}，{g}", "", fmt(x), ""]
    if len(ref):
        L += ["## 参照：D5（ds004080）同一张表（题 B 主指标，不进 FDR）", "", f"`{d5}`", ""]
        for _, comp, _ in FAMILIES:
            L += [f"### {comp}", "", fmt(ref[(ref["comp"] == comp) & (ref.metric == MAIN)]), ""]
    (sd / "p216_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
