#!/usr/bin/env python
"""P126（ccPAS 位置）与 P128（μ 状态与 MEP 变异，探索性）。docs/21 第 4、5 节 🔒 2026-12-14。本地，1–2 分钟。

用法:
    PRJ_OUT=D:/proj_LLM/proj/proj_PVB/out python scripts/p126_p128_local.py
输出: $PRJ_OUT/summary/p126_{position_desc,subset,tests}.csv、p128_{subjects,tests}.csv、p126_p128_report.md

P126（D4，12 人，去掉 CON015）:
  位置 = run 在会话中的序号：run 01/02 → 1（假定 = ccPAS 前），03/04 → 2（后 10 min），05/06 → 3（后 60 min）
  C0：每人每个位置的平均 ln MEP（keep_W3 试次、跨会话平均）；Friedman 检验（三个位置都有的被试）
  C1：已有交叉验证预测（训练用了全部 run）按 “前”（位置 1）/“后”（位置 2、3）分子集，每人每子集算 Spearman(y_true, y_pred)；
      差值：3 个预训练模型 W4 − classical_W4、classical_W4_prev1 − prev1、prev1 − classical_W4；
      报告每个子集的中位数、正号数、Wilcoxon（双侧，只看方向；“稳健” = 两个子集中位数符号与全体相同）
P128（D1 + D4，探索性）:
  每人每 block：μ 幅值 ≥ block 中位数 = 高；相位 |φ| > 3π/4 = 波谷、|φ| < π/4 = 波峰（与 p119_stats.desc_phase 同一约定）
  每组内 MEP 幅值（exp(ln MEP)）的变异系数 CV 与 ln MEP 的标准差；每组 ≥ 5 个试次的 block 才算，block 间平均
  检验：高 − 低、波谷 − 波峰的 CV 差，合并分层符号秩（双侧），2 个一族 BH-FDR；ln 标准差同法另列
"""
from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import stats as sst

CODE = Path(os.environ.get("PRJ_CODE", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(CODE))
from pvb.stats import group as gs  # noqa: E402

_spec = importlib.util.spec_from_file_location("s09m_merged", CODE / "scripts" / "s09m_merged.py")
S9M = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(S9M)
DS = ["d1", "d4"]
EXCL = {"d1": set(), "d4": {"CON015"}}


def med(x) -> float:
    """排序取中位数（本机 numpy 的中位数函数会触发访问冲突，12-14 实测）。"""
    x = np.sort(np.asarray(x, float))
    x = x[np.isfinite(x)]
    n = len(x)
    if n == 0:
        return np.nan
    return float(x[n // 2]) if n % 2 else float(0.5 * (x[n // 2 - 1] + x[n // 2]))


def sub_id(s) -> str:
    return str(s).removeprefix("sub-")


def load_qc(cfg119: dict, d: str) -> pd.DataFrame:
    fs = sorted(Path(cfg119["qc_dir"][d]).glob("sub-*_qc.parquet"))
    out = []
    for f in fs:
        if f.stat().st_size == 0:
            continue
        q = pd.read_parquet(f)
        q = q[q["keep_W3"].astype(bool)].copy()
        q["ln"] = q["mep_lnraw"] if d == "d1" else q["mep_log"]
        cols = ["subject", "aligned_idx", "block", "ln"] + (["session", "run"] if d == "d4" else [])
        out.append(q[cols])
    q = pd.concat(out, ignore_index=True)
    return q[~q["subject"].map(sub_id).isin(EXCL[d])]


# ---------------- P126 ----------------
def p126(out: Path, cfg_m: dict, q4: pd.DataFrame):
    q4 = q4.copy()
    q4["pos"] = q4["run"].astype(str).str.split("_").str[-1].astype(int).map(lambda r: (r + 1) // 2)
    # C0
    desc = q4.groupby(["subject", "session", "pos"])["ln"].mean().groupby(["subject", "pos"]).mean().unstack("pos")
    full = desc.dropna()
    fr = sst.friedmanchisquare(*[full[c] for c in full.columns]) if len(full) >= 3 and full.shape[1] == 3 else None
    # C1
    rm = cfg_m["datasets"]["d4_main"]["runs"]
    want = {"E110": ["prev1", "classical_W4_prev1"], "E106b": ["classical_W4"], "E106": ["reve_W4", "labram_W4", "cbramod_W4"]}
    P = []
    for e, preds in want.items():
        p = pd.read_parquet(out / "runs" / rm[e] / "preds.parquet")
        p = p[p["predictor"].isin(preds) & (p["target"] == "y_cont") & (p["pca"].astype(str) == "none")]
        P.append(p[["subject", "aligned_idx", "predictor", "y_true", "y_pred"]])
    P = pd.concat(P, ignore_index=True)
    P = P[~P["subject"].map(sub_id).isin(EXCL["d4"])]
    P = P.merge(q4[["subject", "aligned_idx", "pos"]], on=["subject", "aligned_idx"], how="left")
    assert P["pos"].notna().all(), "有预测试次在 qc 表里找不到 run"
    P["subset"] = np.where(P["pos"] == 1, "before", "after")
    rows = []
    for sub_lab, PP in (("all", P), ("before", P[P["subset"] == "before"]), ("after", P[P["subset"] == "after"])):
        for (s, pr), g in PP.groupby(["subject", "predictor"]):
            rows.append({"subset": sub_lab, "subject": s, "predictor": pr, "n": len(g),
                         "rho": sst.spearmanr(g["y_true"], g["y_pred"]).statistic})
    R = pd.DataFrame(rows).pivot_table(index=["subset", "subject"], columns="predictor", values="rho")
    N = pd.DataFrame(rows).pivot_table(index=["subset", "subject"], columns="predictor", values="n").min(axis=1)
    comps = [(f"{m}_W4", "classical_W4") for m in ("reve", "labram", "cbramod")] + \
            [("classical_W4_prev1", "prev1"), ("prev1", "classical_W4")]
    tests = []
    for a, b in comps:
        signs = {}
        for sub_lab in ("all", "before", "after"):
            d = (R.loc[sub_lab, a] - R.loc[sub_lab, b]).dropna()
            m = med(d)
            signs[sub_lab] = np.sign(m)
            w = sst.wilcoxon(d) if len(d) >= 5 and (d != 0).any() else None
            tests.append({"comparison": f"{a} − {b}", "subset": sub_lab, "n": len(d), "median": m, "n_pos": int((d > 0).sum()),
                          "p_wilcoxon": np.nan if w is None else float(w.pvalue),
                          "min_trials": float(N.loc[sub_lab].min())})
        for t in tests[-3:]:
            t["same_sign_as_all"] = bool(signs[t["subset"]] == signs["all"])
    return desc.reset_index(), fr, R.reset_index(), pd.DataFrame(tests)


# ---------------- P128 ----------------
def p128(out: Path, cfg119: dict, qc: dict):
    tr = pd.read_parquet(out / "summary" / "p119_trials_phase.parquet")
    rows = []
    for d in DS:
        x = tr[tr["dataset"] == d].merge(qc[d][["subject", "aligned_idx", "block", "ln"]], on=["subject", "aligned_idx"])
        x = x[~x["subject"].map(sub_id).isin(EXCL[d])]
        for s, gs_ in x.groupby("subject"):
            acc = {k: [] for k in ("cv_high", "cv_low", "cv_trough", "cv_peak", "sd_high", "sd_low", "sd_trough", "sd_peak")}
            for _, g in gs_.groupby("block"):
                hi = g["mu_amp"] >= med(g["mu_amp"])
                ph = g["mu_phase"].to_numpy()
                groups = {"high": hi.to_numpy(), "low": ~hi.to_numpy(),
                          "trough": np.abs(ph) > 3 * np.pi / 4, "peak": np.abs(ph) < np.pi / 4}
                ok = all(m.sum() >= 5 for m in groups.values())
                if not ok:
                    continue
                for k, m in groups.items():
                    amp = np.exp(g["ln"].to_numpy()[m])
                    acc[f"cv_{k}"].append(amp.std(ddof=1) / amp.mean())
                    acc[f"sd_{k}"].append(g["ln"].to_numpy()[m].std(ddof=1))
            if acc["cv_high"]:
                rows.append({"dataset": d, "subject": s, "n_blocks": len(acc["cv_high"]),
                             **{k: float(np.mean(v)) for k, v in acc.items()}})
    S = pd.DataFrame(rows)
    T = []
    for meas in ("cv", "sd"):
        for a, b in (("high", "low"), ("trough", "peak")):
            parts = [(S.loc[S.dataset == d, f"{meas}_{a}"] - S.loc[S.dataset == d, f"{meas}_{b}"]).to_numpy() for d in DS]
            st = S9M.stratified_signed_rank(parts, "two-sided", 100_000, 0)
            T.append({"measure": meas, "comparison": f"{a} − {b}", "n_d1": len(parts[0]), "n_d4": len(parts[1]),
                      "median_d1": med(parts[0]), "median_d4": med(parts[1]), "median_pooled": med(np.concatenate(parts)),
                      "n_neg": int((np.concatenate(parts) < 0).sum()), **st})
    T = pd.DataFrame(T)
    T["q"] = np.nan
    for meas in ("cv", "sd"):
        k = T["measure"] == meas
        T.loc[k, "q"] = gs.bh_fdr(T.loc[k, "p"].to_numpy())
    return S, T


def main():
    out = Path(os.environ["PRJ_OUT"])
    cfg_m = yaml.safe_load(open(CODE / "configs/stats/s09_t1_merged.yaml", encoding="utf-8"))
    cfg119 = yaml.safe_load(open(CODE / "configs/stats/p119_t1sup.yaml", encoding="utf-8"))
    qc = {d: load_qc(cfg119, d) for d in DS}
    desc, fr, R, T6 = p126(out, cfg_m, qc["d4"])
    S8, T8 = p128(out, cfg119, qc)
    sd = out / "summary"
    desc.to_csv(sd / "p126_position_desc.csv", index=False)
    R.to_csv(sd / "p126_subset.csv", index=False)
    T6.to_csv(sd / "p126_tests.csv", index=False)
    S8.to_csv(sd / "p128_subjects.csv", index=False)
    T8.to_csv(sd / "p128_tests.csv", index=False)
    f = lambda x, d=3: "—" if pd.isna(x) else f"{x:+.{d}f}"
    L = ["# P126 ccPAS 位置（D4）与 P128 μ 状态与 MEP 变异（探索性）— docs/21 第 4、5 节 🔒", "",
         "## P126 C0：各位置平均 ln MEP（跨会话平均；位置 1 假定 = ccPAS 前）", "",
         f"- 被试 {len(desc)}；三个位置都有的 {int(desc.drop(columns='subject').notna().all(axis=1).sum())} 人；"
         f"位置均值中位：1 {med(desc[1]):+.3f}、2 {med(desc[2]):+.3f}、3 {med(desc[3]):+.3f}；"
         + (f"Friedman χ² = {fr.statistic:.2f}，p = {fr.pvalue:.3g}" if fr is not None else "Friedman 不可算"), "",
         "## P126 C1：按 ccPAS 前 / 后分子集评估（差值 = 同一子集内两个预测器的 Spearman 之差）", "",
         "| 比较 | 子集 | n | 中位 | 正 | Wilcoxon p | 与全体同号 | 每人最少试次 |", "|---|---|---|---|---|---|---|---|"]
    for _, r in T6.iterrows():
        L.append(f"| {r.comparison} | {r.subset} | {r.n} | {f(r['median'])} | {r.n_pos}/{r.n} | {r.p_wilcoxon:.3g} | "
                 f"{'是' if r.same_sign_as_all else '否'} | {r.min_trials:.0f} |")
    L += ["", "## P128：μ 状态分组内的 MEP 变异（高 − 低、波谷 − 波峰；负 = 该组更稳定）", "",
          "| 量 | 比较 | n（D1 / D4） | 中位 D1 / D4 / 合并 | 负号数 | Z | p | q |", "|---|---|---|---|---|---|---|---|"]
    for _, r in T8.iterrows():
        L.append(f"| {r.measure} | {r.comparison} | {r.n_d1} / {r.n_d4} | {f(r.median_d1)} / {f(r.median_d4)} / {f(r.median_pooled)} | "
                 f"{r.n_neg}/{r.n_d1 + r.n_d4} | {r.Z:+.2f} | {r.p:.3g} | {r.q:.3g} |")
    (sd / "p126_p128_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"[P126/P128] → {sd / 'p126_p128_report.md'}")


if __name__ == "__main__":
    main()
