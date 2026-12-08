#!/usr/bin/env python
"""P214：T2 数据量曲线（docs/15 第 7 节 🔒 2026-12-08；实现选择见 docs/15c 第 0.2 节，写于看任何结果之前）。

问题：“模型输给经典连接度，是不是因为每名患者的数据不够？”
做法：评估集、折、可用折、预测头与 P206 完全相同（pvb/t2/suppl.load_subject、baselines.cv_predict），只是每名患者
**训练折里的刺激对只用 25 / 50 / 75 / 100 %**（每个折内抽，种子 0 / 1 / 2；100 % 只算一次）。没抽中的刺激对当它不存在：
不作训练单位、不进 B1 的标签来源、它的观测段不进 B2 / B4 / 模型表征的平均（cv_predict 的 keep_pairs）。测试折不变。
特征组合（题 B：响应电极 log 幅度，岭回归）：baseline 部分 B0、B0+B2、B3、B0+B4；每个模型 B0+M、B3+M。
判据族（6 个比较，BH-FDR，双侧 Wilcoxon）：6 个预训练模型逐患者 Δ = (B0+M) − (B0+B2)（种子平均），Δ(100 %) − Δ(25 %)。
读法：Δ100 − Δ25 > 0 且 q < 0.05 → “数据受限”；否则 → “不是数据不够”。曲线全部报告。

用法：PRJ_ARGS = --models brainbert,popt,mvpformer_s,mvpformer_m,chronos,moment --subjects all --procs 56
输入：data/t2/d5/{ccep_labels, observation, lagcov, fm/<模型>}
输出：$PRJ_OUT/runs/P214_datacurve_d5/<时间>_<git7>/  metrics.csv、subjects.tsv、curves.tsv、group.tsv、report.md、DONE
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

CODE = Path(os.environ["PRJ_CODE"])
sys.path.insert(0, str(CODE))
from pvb.probing import runs  # noqa: E402
from pvb.stats import group  # noqa: E402
from pvb.t2 import baselines as bl, fm, linresp as lr, suppl as sp  # noqa: E402

EXP_ID = "P214_datacurve_d5"
MAIN, SECOND = "spearman_amp_resp", "spearman_amp_within_pair"
BASE_FS = {**bl.FEATURE_SETS, "B0+B4": ["B0", "B4"]}
BASE_SETS = ["B0", "B0+B2", "B3", "B0+B4"]
M_FS = {"B0+M": ["B0", "Mh", "Ms"], "B3+M": ["B0", "B1", "B2", "Mh", "Ms"]}
FRACS = (0.25, 0.5, 0.75)
SEEDS = (0, 1, 2)


def configs(fracs=FRACS, seeds=SEEDS) -> list[tuple[float, int]]:
    return [(1.0, 0)] + [(f, s) for f in fracs for s in seeds]


def run_part(sub: str, cfg: dict, data: Path, part: str, cfgs: list):
    t0 = time.time()
    pc = cfg["p206"]
    cb = {**cfg["baselines"], **cfg["amplitude"]}
    u, pool, pairs, fold_of = sp.load_subject(sub, cfg, data)
    info = dict(subject=sub, part=part, n_units=len(u))
    ok, why = sp.evaluable(u, fold_of, cfg)
    if not ok:
        return {**info, "note": f"不可评估：{why}"}, [], f"SKIP {sub} {part} {why}"
    r = sp.resp_units(u)
    info["n_resp"] = len(r)
    if len(r) < cb["min_units"]:
        return {**info, "note": "有 N1 的单位太少"}, [], f"SKIP {sub} n_resp={len(r)}"
    if part == "baseline":
        files = sorted(glob.glob(str(data / "t2" / "d5" / "lagcov" / sub / "*_lag.npz")))
        if not files:
            return {**info, "note": "没有 lagcov"}, [], f"MISS {sub} lagcov"
        lp = lr.LagPool([dict(np.load(f, allow_pickle=False)) for f in files])
        kw = dict(feature_sets=BASE_FS, extra=lambda units, allowed: lp.blocks(units, allowed))
        sets = BASE_SETS
    else:
        files = sorted(glob.glob(str(sp.fm_dir(cfg, data, part) / sub / "*_emb.npz")))
        if not files:
            return {**info, "note": f"{part}: 没有表征文件"}, [], f"MISS {sub} {part}"
        ep = fm.EmbedPool([dict(np.load(f, allow_pickle=False)) for f in files])
        kw = dict(feature_sets=M_FS, extra=fm.make_extra(ep), pca_blocks=("Mh",), n_pc=int(pc["n_pc"]))
        sets = list(M_FS)
    rows = []
    fold_r = r.stim_pair.map(fold_of).to_numpy()
    for frac, seed in cfgs:
        kp = sp.keep_pairs(pairs, fold_of, frac, seed, sub)
        pr, _ = bl.cv_predict(r, fold_of, pool, sets, cb, target="amp_log", task="reg", source=u, keep_pairs=kp,
                              **kw)
        kept = np.ones(len(r), bool) if kp is None else r.stim_pair.isin(kp).to_numpy()
        n_kept_pairs = len(pairs) if kp is None else len(kp)
        # 训练单位数（平均到每个外层折）：合理性检查用——应随 frac 近似线性变化
        n_tr = float(np.mean([(kept & (fold_r != f)).sum() for f in np.unique(fold_r)]))
        for s in sets:
            wp, _ = fm.within_pair_spearman(r, r.amp_log, pr[s], pc["within_pair_min"])
            for k, v in ((MAIN, bl.safe_spearman(r.amp_log, pr[s])), (SECOND, wp)):
                rows.append(dict(subject=sub, model="baseline" if part == "baseline" else part, feature_set=s, frac=frac,
                                 seed=seed, metric=k, value=v, n_kept_pairs=n_kept_pairs, n_pairs=len(pairs),
                                 n_train_units=n_tr, n_test_units=len(r), n_nan_pred=int(np.isnan(pr[s]).sum())))
    info.update(note="", seconds=round(time.time() - t0, 1))
    v = {(x["feature_set"], x["frac"], x["seed"]): x["value"] for x in rows if x["metric"] == MAIN}
    key = "B0+B2" if part == "baseline" else "B0+M"
    lo = min(c[0] for c in cfgs)
    msg = (f"OK  {sub}  {part}  {key} 100% {v[(key, 1.0, 0)]:.3f}  {int(lo * 100)}%(种子 0) "
           f"{v.get((key, lo, 0), np.nan):.3f}  {info['seconds']} s")
    return info, rows, msg


def summarize(d: Path, met: pd.DataFrame, info: pd.DataFrame, models: list, subs: list, log):
    n_fail = int(info.get("note", pd.Series(dtype=str)).fillna("").str.contains("FAIL").sum())
    rep = [f"# {EXP_ID}（docs/15 第 7 节 P214；实现 docs/15c 第 0.2 节）", ""]
    n_ev = 0
    if len(met):
        # 种子平均 → 逐患者 × 部分 × 组合 × 档位 × 指标
        m = met.groupby(["subject", "model", "feature_set", "metric", "frac"]).value.mean().reset_index()
        curves = m.groupby(["model", "feature_set", "metric", "frac"]).value.median().unstack("frac").round(4)
        curves.to_csv(d / "curves.tsv", sep="\t")
        piv = m.pivot_table(index="subject", columns=["model", "feature_set", "metric", "frac"], values="value")
        G = []
        for mod in models:
            for k in (MAIN, SECOND):
                def delta(fr, _m=mod, _k=k):
                    a, b = (_m, "B0+M", _k, fr), ("baseline", "B0+B2", _k, fr)
                    return piv[a] - piv[b] if a in piv and b in piv else None
                for lo in sorted({*FRACS}):
                    d1, d0 = delta(1.0), delta(lo)
                    if d1 is None or d0 is None:
                        continue
                    G.append(dict(model=mod, compare=f"Δ(100%) − Δ({int(lo * 100)}%)", metric=k,
                                  family=(k == MAIN and lo == 0.25 and mod in sp.PRETRAINED),
                                  med_delta_100=float(np.nanmedian(d1)), med_delta_lo=float(np.nanmedian(d0)),
                                  **group.summarize((d1 - d0).to_numpy(float), "two-sided")))
        # 另报：经典组合自己随数据量的变化（100 % − 25 %）
        for fs in ["B0", "B0+B2", "B3", "B0+B4"]:
            a, b = ("baseline", fs, MAIN, 1.0), ("baseline", fs, MAIN, 0.25)
            if a in piv and b in piv:
                G.append(dict(model="baseline", compare=f"{fs}: 100% − 25%", metric=MAIN, family=False,
                              **group.summarize((piv[a] - piv[b]).to_numpy(float), "two-sided")))
        G = pd.DataFrame(G)
        G["q_family"] = np.nan
        fam = G.family.to_numpy(bool)
        if fam.any():
            G.loc[fam, "q_family"] = group.bh_fdr(G.loc[fam, "p"].to_numpy(float))
        G.to_csv(d / "group.tsv", sep="\t", index=False)
        F = G[G.family]
        verdict = []
        for row in F.itertuples():
            dl = "数据受限（差距随数据增加显著变小）" if row.median > 0 and row.q_family < 0.05 else "不是数据不够"
            verdict.append(f"- {row.model}：Δ25 中位 {row.med_delta_lo:+.4f} → Δ100 {row.med_delta_100:+.4f}；"
                           f"变化中位 {row.median:+.4f}，q = {row.q_family:.3g} → **{dl}**")
        tr = met[(met.metric == MAIN)].groupby("frac")[["n_kept_pairs", "n_train_units"]].median()
        nanp = met[met.metric == MAIN].groupby(["model", "frac"]).n_nan_pred.sum().unstack("frac")
        rep += ["## 曲线（患者中位数；种子先平均）— 题 B 主指标", "",
                curves.xs(MAIN, level="metric").to_string(), "",
                "## 合理性：每档保留的刺激对数与训练单位数（患者中位）", "", tr.round(1).to_string(), "",
                "预测为 NaN 的测试单位数（应为 0 或极少）：", "", nanp.to_string(), "",
                "## 判据族（6 个比较：预训练模型 Δ(100%) − Δ(25%)，Δ = (B0+M) − (B0+B2)，题 B；BH-FDR）", "",
                F[["model", "n", "med_delta_lo", "med_delta_100", "median", "ci_lo", "ci_hi", "n_pos", "p", "q_family"]]
                .round(4).to_string(index=False), "", *verdict, "",
                "## 另报（不作判据）", "",
                G[~G.family][["model", "compare", "metric", "n", "median", "ci_lo", "ci_hi", "n_pos", "p"]].round(4)
                .to_string(index=False)]
        n_ev = met[met.model == "baseline"].subject.nunique()
    (d / "report.md").write_text("\n".join(rep) + "\n", encoding="utf-8")
    log("\n".join(rep))
    log(f"SUMMARY exp={EXP_ID} subjects={n_ev}/{len(subs)} models={','.join(models)} fail={n_fail}")
    runs.mark_done(d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/datasets/p_d5_ds004080.yaml")
    ap.add_argument("--models", default=",".join(sp.PRETRAINED))
    ap.add_argument("--subjects", default="")
    ap.add_argument("--procs", type=int, default=5)
    ap.add_argument("--fracs", default="", help="冒烟用：如 0.5；默认 0.25,0.5,0.75")
    ap.add_argument("--seeds", default="", help="冒烟用：如 0；默认 0,1,2")
    ap.add_argument("--no-baseline", action="store_true", help="冒烟用")
    ap.add_argument("--report-from", default="")
    a = ap.parse_args()
    models = [m for m in a.models.split(",") if m]
    if a.report_from:
        d = Path(a.report_from)
        log = runs.Log(d)
        summarize(d, pd.read_csv(d / "metrics.csv"), pd.read_csv(d / "subjects.tsv", sep="\t"), models,
                  list(pd.read_csv(d / "subjects.tsv", sep="\t").subject.unique()), log)
        return
    cfg = yaml.safe_load(open(CODE / a.config, encoding="utf-8"))
    data = Path(os.environ["PRJ_DATA"])
    all_subs = sorted(Path(f).name[: -len("_labels.parquet")] for f in glob.glob(str(data / cfg["labels_dir"] / "*_labels.parquet")))
    subs = all_subs if a.subjects == "all" else ([s for s in a.subjects.split(",") if s] or cfg["subjects_gate"])
    fracs = tuple(float(x) for x in a.fracs.split(",") if x) or FRACS
    seeds = tuple(int(x) for x in a.seeds.split(",") if x) or SEEDS
    cfgs = configs(fracs, seeds)
    d = runs.new_run_dir(Path(os.environ["PRJ_OUT"]), EXP_ID)
    runs.write_snapshot(d, {**cfg, "_args": vars(a), "_subjects": subs, "_configs": [list(c) for c in cfgs]})
    log = runs.Log(d)
    parts = ([] if a.no_baseline else ["baseline"]) + models
    log(f"{EXP_ID}: {len(subs)} 名患者 × {parts}；档位 × 种子 {cfgs}")
    I, M = [], []
    jobs = [(s, p) for s in subs for p in parts]
    with ProcessPoolExecutor(max_workers=max(1, min(a.procs, len(jobs)))) as ex:
        futs = {ex.submit(run_part, s, cfg, data, p, cfgs): (s, p) for s, p in jobs}
        for fu in as_completed(futs):
            s, p = futs[fu]
            try:
                info, rows, msg = fu.result()
            except Exception as e:  # noqa: BLE001  逐部分容错
                info, rows, msg = dict(subject=s, part=p, note=f"FAIL {e!r}"[:300]), [], f"FAIL {s} {p} {e!r}"
            I.append(info); M += rows; log(msg)
    info = pd.DataFrame(I).sort_values(["subject", "part"])
    info.to_csv(d / "subjects.tsv", sep="\t", index=False)
    met = pd.DataFrame(M)
    if len(met):
        met.assign(exp_id=EXP_ID, run_id=os.environ.get("PRJ_RUN_ID", ""), git_commit=runs.git_commit()).to_csv(
            d / "metrics.csv", index=False)
    summarize(d, met, info, models, subs, log)


if __name__ == "__main__":
    main()
