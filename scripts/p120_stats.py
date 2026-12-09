#!/usr/bin/env python
"""P120 统计（docs/15 第 7 节 P120 行，2026-12-08 锁定）。本地运行，几分钟。

用法: PRJ_OUT=D:/proj_LLM/proj/proj_PVB/out python scripts/p120_stats.py --cfg configs/stats/s09_p120.yaml
输入: P120 的运行（scripts/p120_layersel.py）+ 合并主检验的 E106b（经典 W1 / W4）、E106 / E108（核对用）
输出: $PRJ_OUT/summary/p120_{tests,d4alone,fixed,selfreq,consistency}.csv、p120_report.md

①主比较（锁定）：每个目标内 6 个比较 = <模型>_sel_<W> − classical_<W> 的逐被试提升差（提升 = 指标 − 置换均值），
  按数据集分层符号秩（s09m_merged.stratified_signed_rank，双侧），6 个一起 BH-FDR（y_cont、y_bin 各一族）
②探索性：选出的模型的提升 > 0（单侧）；选出的 − 固定末层 meanpool（= 合并主检验用的预测器，双侧）；D4 单独中位数与自助 CI
③探索性：每层固定选择（模型 × 窗口 × 池化 × 层）的提升与“− 同窗口经典”（分层符号秩，双侧），同一目标内全部一起 BH-FDR
④核对：固定选择的末层 meanpool 应与 E106 的 <模型>_<W> 逐被试完全相同；REVE c4 末层 W4 应与 E108 的 reve_c4 相同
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
sys.path.insert(0, str(CODE))
from pvb.stats import group as gs  # noqa: E402

_spec = importlib.util.spec_from_file_location("s09m", CODE / "scripts" / "s09m_merged.py")
s09m = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(s09m)
TARGETS = ["y_cont", "y_bin"]
DS = ["d1", "d4"]


def read_run(out: Path, rd: str, kind: str) -> pd.DataFrame:
    """P120 运行有 parts/ 时从 parts/*_{kind}.csv 合并（12-08 全量 D1 4 个任务撞进同一目录，顶层文件被最后一个任务覆盖，
    parts/ 完整）；没有 parts/（E106 等参照运行）就读顶层文件。"""
    d = out / "runs" / rd
    fs = sorted((d / "parts").glob(f"*_{kind}.csv")) if (d / "parts").is_dir() else []
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else pd.read_csv(d / f"{kind}.csv")


def load(out: Path, rd: str) -> pd.DataFrame:
    m = read_run(out, rd, "metrics")
    m = m[m["pca"].astype(str) == "none"].copy()
    m["layer"] = m["layer"].astype(str)
    m["gain"] = m["value"] - m["null_mean"]
    return m


def strat(vals: dict, key, alt, cfg):
    parts = [vals[d][key].to_numpy() for d in DS if key in vals[d]]
    st = s09m.stratified_signed_rank(parts, alt, cfg["n_flip"], cfg["seed"])
    row = {**st}
    for d in DS:
        v = vals[d].get(key)
        row[f"n_{d}"] = 0 if v is None else len(v)
        row[f"median_{d}"] = np.nan if v is None or not len(v) else float(np.median(v))
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cfg", default="configs/stats/s09_p120.yaml")
    ap.add_argument("--out-root")
    a = ap.parse_args()
    out = Path(a.out_root or os.environ["PRJ_OUT"])
    cfg = yaml.safe_load(open(CODE / a.cfg, encoding="utf-8"))
    gs.boot_median_ci.__defaults__ = (cfg["n_boot"], 0.95, cfg["seed"])
    excl = {d: {str(x).removeprefix("sub-") for x in cfg.get("exclude", {}).get(d, [])} for d in DS}

    P, R = {}, {}
    for d in DS:
        assert cfg["p120_runs"][d], f"配置里还没填 {d} 的 P120 运行"
        p = pd.concat([load(out, rd) for rd in cfg["p120_runs"][d]], ignore_index=True)
        dup = p.duplicated(["subject", "predictor", "pool", "layer", "target"])
        assert not dup.any(), f"{d}：几次运行有重复的单元 {p[dup].head()}"
        P[d] = p[~p["subject"].str.removeprefix("sub-").isin(excl[d])]
        R[d] = {k: load(out, v) for k, v in cfg["ref_runs"][d].items()}
        R[d] = {k: v[~v["subject"].str.removeprefix("sub-").isin(excl[d])] for k, v in R[d].items()}

    def series(df, t, **kw):
        r = df[df["target"] == t]
        for k, v in kw.items():
            r = r[r[k].astype(str) == str(v)]
        assert not r["subject"].duplicated().any(), kw
        return r.set_index("subject")["gain"]

    # ④ 核对
    cons = []
    for d in DS:
        for t in TARGETS:
            for mo in cfg["models"]:
                for w in cfg["windows"]:
                    fx = P[d][(P[d]["predictor"] == f"{mo}_fix_{w}") & (P[d]["pool"] == "meanpool")]
                    if fx.empty:
                        continue
                    last = str(fx["layer"].astype(int).max())
                    a_ = series(P[d], t, predictor=f"{mo}_fix_{w}", pool="meanpool", layer=last)
                    b_ = series(R[d]["E106"], t, predictor=f"{mo}_{w}")
                    j = a_.index.intersection(b_.index)
                    cons.append({"dataset": d, "target": t, "check": f"{mo}_{w} 末层 meanpool vs E106", "n": len(j),
                                 "n_p120": len(a_), "max_abs_diff_gain": float((a_[j] - b_[j]).abs().max())})
            a_ = series(P[d], t, predictor="reve_fix_W4", pool="c4", layer="22") if "reve" in cfg["models"] else None
            if a_ is not None and len(a_):
                b_ = series(R[d]["E108"], t, predictor="reve_c4")
                j = a_.index.intersection(b_.index)
                cons.append({"dataset": d, "target": t, "check": "reve_W4 末层 c4 vs E108", "n": len(j), "n_p120": len(a_),
                             "max_abs_diff_gain": float((a_[j] - b_[j]).abs().max())})
    C = pd.DataFrame(cons)

    # ① 主比较 + ② 探索性
    rows, alone = [], []
    for t in TARGETS:
        vals = {d: {} for d in DS}
        for d in DS:
            for w in cfg["windows"]:
                cl = series(R[d]["E106b"], t, predictor=f"classical_{w}")
                for mo in cfg["models"]:
                    se = series(P[d], t, predictor=f"{mo}_sel_{w}", pool="sel")
                    fx = P[d][(P[d]["predictor"] == f"{mo}_fix_{w}") & (P[d]["pool"] == "meanpool")]
                    last = str(fx["layer"].astype(int).max())
                    fl = series(P[d], t, predictor=f"{mo}_fix_{w}", pool="meanpool", layer=last)
                    j = se.index.intersection(cl.index)
                    assert len(j) == len(se), f"{d} {mo}_{w}：有被试在经典里找不到"
                    vals[d][("main", f"{mo}_sel_{w}", f"classical_{w}")] = se[j] - cl[j]
                    vals[d][("expl_gain", f"{mo}_sel_{w}", "")] = se
                    vals[d][("expl_vs_last", f"{mo}_sel_{w}", f"{mo}_{w}（末层 meanpool）")] = se - fl[se.index]
        for key in vals["d1"]:
            kind, a_, b_ = key
            alt = "greater" if kind == "expl_gain" else "two-sided"
            rows.append({"family": kind, "a": a_, "b": b_, "target": t, **strat(vals, key, alt, cfg)})
            v4 = vals["d4"].get(key)
            if v4 is not None and len(v4):
                g = gs.summarize(v4.to_numpy(), alt, cfg["seed"])
                alone.append({"family": kind, "a": a_, "b": b_, "target": t, **{k: g[k] for k in ("n", "median", "ci_lo", "ci_hi", "n_pos", "r_rb")}})
    T = pd.DataFrame(rows)
    T["q"] = np.nan
    for t in TARGETS:
        for fam in T["family"].unique():
            k = (T["target"] == t) & (T["family"] == fam)
            T.loc[k, "q"] = gs.bh_fdr(T.loc[k, "p"].to_numpy())
    A = pd.DataFrame(alone)

    # ③ 逐层固定选择（探索性）
    frows = []
    for t in TARGETS:
        for mo in cfg["models"]:
            for w in cfg["windows"]:
                cls = {d: series(R[d]["E106b"], t, predictor=f"classical_{w}") for d in DS}
                fx = pd.concat([P[d][(P[d]["predictor"] == f"{mo}_fix_{w}") & (P[d]["target"] == t)].assign(ds=d) for d in DS])
                for (pool, layer), g in fx.groupby(["pool", fx["layer"].astype(int)]):
                    vals = {d: {} for d in DS}
                    for d in DS:
                        s = g[g["ds"] == d].set_index("subject")["gain"]
                        if len(s):
                            vals[d]["gain"] = s
                            vals[d]["diff"] = s - cls[d][s.index]
                    r1 = strat(vals, "gain", "greater", cfg)
                    r2 = strat(vals, "diff", "two-sided", cfg)
                    frows.append({"target": t, "model": mo, "window": w, "pool": pool, "layer": layer,
                                  "gain_med_d1": r1["median_d1"], "gain_med_d4": r1["median_d4"], "gain_Z": r1["Z"], "gain_p": r1["p"],
                                  "diff_med_d1": r2["median_d1"], "diff_med_d4": r2["median_d4"], "diff_Z": r2["Z"], "diff_p": r2["p"],
                                  "n_d1": r2["n_d1"], "n_d4": r2["n_d4"]})
    F = pd.DataFrame(frows)
    for t in TARGETS:
        k = F["target"] == t
        F.loc[k, "gain_q"] = gs.bh_fdr(F.loc[k, "gain_p"].to_numpy())
        F.loc[k, "diff_q"] = gs.bh_fdr(F.loc[k, "diff_p"].to_numpy())

    # 选择频率
    S = []
    for d in DS:
        for rd in cfg["p120_runs"][d]:
            s = read_run(out, rd, "selections")
            S.append(s[~s["subject"].str.removeprefix("sub-").isin(excl[d])].assign(dataset=d))
    S = pd.concat(S, ignore_index=True)
    SF = S.groupby(["dataset", "model", "window", "target"]).agg(
        folds=("layer", "size"), c4_frac=("pool", lambda v: float((v == "c4").mean())),
        last_frac=("is_last", "mean"), layer_median=("layer", "median"),
        perm_mode_frac_median=("perm_mode_frac", "median")).reset_index()

    sd = out / "summary"
    sd.mkdir(parents=True, exist_ok=True)
    T.to_csv(sd / "p120_tests.csv", index=False)
    A.to_csv(sd / "p120_d4alone.csv", index=False)
    F.to_csv(sd / "p120_fixed.csv", index=False)
    SF.to_csv(sd / "p120_selfreq.csv", index=False)
    C.to_csv(sd / "p120_consistency.csv", index=False)

    f = s09m.fmt
    M = T[T["family"] == "main"]
    sig_pos = M[(M["q"] < 0.05) & (M["Z"] > 0)]
    L = ["# P120：T1 层与池化扫描（docs/15 第 7 节，2026-12-08 锁定）", "",
         f"- P120 运行：{cfg['p120_runs']}；经典 / 核对：{cfg['ref_runs']}；排除 {cfg.get('exclude')}",
         f"- **主判据（6 个比较 / 目标，BH-FDR）：显著 > 0 的个数 = {len(sig_pos)}**" +
         ("（" + "、".join(f"{r.a} {r.target}" for r in sig_pos.itertuples()) + "）" if len(sig_pos) else ""), ""]
    names = {"main": "主比较：选出的模型 − 同窗口经典（锁定，6 个一族）", "expl_gain": "探索性：选出的模型的提升 > 0",
             "expl_vs_last": "探索性：选出的 − 固定末层 meanpool（合并主检验用的那个）"}
    for t in TARGETS:
        for fam, nm in names.items():
            L += [f"## {t} — {nm}", "", "| 比较 | n D1 / D4 | 中位数 D1 / D4 | Z | p | q（族内） | D4 单独 [95% CI] |", "|---|---|---|---|---|---|---|"]
            for r in T[(T["target"] == t) & (T["family"] == fam)].itertuples():
                al = A[(A["family"] == fam) & (A["a"] == r.a) & (A["target"] == t)]
                ci = f"{al['median'].iloc[0]:+.3f} [{al['ci_lo'].iloc[0]:+.3f}, {al['ci_hi'].iloc[0]:+.3f}]" if len(al) else "—"
                lab = r.a if fam == "expl_gain" else f"{r.a} − {r.b}"
                L.append(f"| {lab} | {r.n_d1} / {r.n_d4} | {r.median_d1:+.3f} / {r.median_d4:+.3f} | {f(r.Z, 2)} | {f(r.p)} | {f(r.q)} | {ci} |")
            L.append("")
    L += ["## 选择频率（真实目标，全部人 × 折）", "", "| 数据集 | 模型 | 窗口 | 目标 | 折数 | c4 占比 | 末层占比 | 层号中位数 | 置换列最常选候选的占比（中位） |",
          "|---|---|---|---|---|---|---|---|---|"]
    L += [f"| {r.dataset} | {r.model} | {r.window} | {r.target} | {r.folds} | {r.c4_frac:.2f} | {r.last_frac:.2f} | {r.layer_median:.0f} | {r.perm_mode_frac_median:.2f} |"
          for r in SF.itertuples()]
    L += ["", "## 核对：固定选择的末层与合并主检验的同一预测器（逐被试提升的最大绝对差，应 ≈ 0）", "",
          "| 数据集 | 目标 | 核对 | n | 最大差 |", "|---|---|---|---|---|"]
    L += [f"| {r.dataset} | {r.target} | {r.check} | {r.n} | {r.max_abs_diff_gain:.2g} |" for r in C.itertuples()]
    L += ["", "## 逐层固定选择（探索性；同一目标内全部配置一起 BH-FDR）", "",
          "| 目标 | 模型 | 窗口 | 池化 | 层 | 提升 D1 / D4 | 提升 q | − 经典 D1 / D4 | − 经典 Z | − 经典 q |", "|---|---|---|---|---|---|---|---|---|---|"]
    L += [f"| {r.target} | {r.model} | {r.window} | {r.pool} | {r.layer} | {r.gain_med_d1:+.3f} / {r.gain_med_d4:+.3f} | {f(r.gain_q)} | "
          f"{r.diff_med_d1:+.3f} / {r.diff_med_d4:+.3f} | {f(r.diff_Z, 2)} | {f(r.diff_q)} |" for r in F.itertuples()]
    (sd / "p120_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"[P120 stats] main 显著 > 0：{len(sig_pos)}；→ {sd / 'p120_report.md'}")


if __name__ == "__main__":
    main()
