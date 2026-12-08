#!/usr/bin/env python
"""P4：T2 敏感性（docs/15 第 7 节 🔒 2026-12-08；具体变体值写在 docs/15c 第 0.1 节，看结果之前）。

每个变体只动一处（pvb/t2/suppl.load_subject）：
  n1tight / n1loose  N1 阈值 thresh_sd 3.4 → 3.9 / 2.9（用 P202 已存的峰幅度与 SD 重判）
  distnear           B0 的距离 = 记录电极到较近刺激电极的 MNI 欧氏距离（原为到刺激对中点）
  tail25 / tail30    观测池与表征按 T_tail 2.5 / 3.0 s 重算（scripts/p4_tail_obs.py + p206_extract.py 的变体配置；
                     只有 chronos、mvpformer_s）
其余（评估集、折、可用折、预测头、n_pc）与 P205b / P206 完全相同。只做题 B（响应电极 log 幅度，岭回归）。
族（每个变体一族，BH-FDR，双侧 Wilcoxon）：每个模型 “B0+M − (B0+B2)” + P205b 的 “B3 − B0”（题 B 主指标）。
读法：所有变体下方向与 P206（< 0）、P205b（> 0）相同 → 稳健；有反转的照实写。

用法：PRJ_ARGS = --variants n1tight,n1loose,distnear --models brainbert,popt,mvpformer_s,mvpformer_m,chronos,moment --subjects all --procs 56
      PRJ_ARGS = --variants tail25,tail30 --models chronos,mvpformer_s --subjects all --procs 56
输出：$PRJ_OUT/runs/P4_t2sens_d5/<时间>_<git7>/  metrics.csv、subjects.tsv、group.tsv、report.md、DONE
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
from pvb.t2 import baselines as bl, fm, suppl as sp  # noqa: E402

EXP_ID = "P4_t2sens_d5"
MAIN, SECOND = "spearman_amp_resp", "spearman_amp_within_pair"
BASE_SETS = ["B0", "B0+B2", "B3"]
M_FS = {"B0+M": ["B0", "Mh", "Ms"], "B3+M": ["B0", "B1", "B2", "Mh", "Ms"]}
REF = {"B0+M − (B0+B2)": "< 0（P206：6 个预训练模型 −0.035 至 −0.123）", "B3 − B0": "> 0（P205b：+0.15 左右）"}


def run_part(sub: str, cfg: dict, data: Path, variant: str, part: str):
    t0 = time.time()
    pc = cfg["p206"]
    cb = {**cfg["baselines"], **cfg["amplitude"]}
    u, pool, pairs, fold_of = sp.load_subject(sub, cfg, data, variant)
    info = dict(subject=sub, variant=variant, part=part, n_units=len(u))
    ok, why = sp.evaluable(u, fold_of, cfg)
    if not ok:
        return {**info, "note": f"不可评估：{why}"}, [], f"SKIP {sub} {variant} {part} {why}"
    r = sp.resp_units(u)
    info.update(n_resp=len(r), n_pairs_resp=r.stim_pair.nunique(), dist_med=float(np.median(r.dist_mm)) if len(r) else np.nan,
                n_owners=len(pool.owners) if pool else 0)
    if len(r) < cb["min_units"]:
        return {**info, "note": "有 N1 的单位太少"}, [], f"SKIP {sub} {variant} n_resp={len(r)}"
    rows = []
    if part == "baseline":
        pr, _ = bl.cv_predict(r, fold_of, pool, BASE_SETS, cb, target="amp_log", task="reg", source=u)
        sets, model = BASE_SETS, "baseline"
        wp_c, _ = fm.within_pair_spearman(r, r.winmin_odd_uv, r.winmin_even_uv, pc["within_pair_min"])
        rows += [dict(subject=sub, variant=variant, model="ceiling", feature_set="split_half", metric=MAIN,
                      value=bl.safe_spearman(r.winmin_odd_uv, r.winmin_even_uv)),
                 dict(subject=sub, variant=variant, model="ceiling", feature_set="split_half", metric=SECOND, value=wp_c)]
    else:
        files = sorted(glob.glob(str(sp.fm_dir(cfg, data, part, variant) / sub / "*_emb.npz")))
        if not files:
            return {**info, "note": f"{part}: 没有表征文件"}, [], f"MISS {sub} {variant} {part}"
        ep = fm.EmbedPool([dict(np.load(f, allow_pickle=False)) for f in files])
        pr, _ = bl.cv_predict(r, fold_of, pool, list(M_FS), cb, target="amp_log", task="reg", source=u,
                              feature_sets=M_FS, extra=fm.make_extra(ep), pca_blocks=("Mh",), n_pc=int(pc["n_pc"]))
        sets, model = list(M_FS), part
    for s in sets:
        wp, _ = fm.within_pair_spearman(r, r.amp_log, pr[s], pc["within_pair_min"])
        rows += [dict(subject=sub, variant=variant, model=model, feature_set=s, metric=MAIN, value=bl.safe_spearman(r.amp_log, pr[s])),
                 dict(subject=sub, variant=variant, model=model, feature_set=s, metric=SECOND, value=wp)]
    info.update(note="", seconds=round(time.time() - t0, 1))
    v = {x["feature_set"]: x["value"] for x in rows if x["metric"] == MAIN}
    return info, rows, (f"OK  {sub}  {variant}  {part}  单位 {len(u)}（有 N1 {len(r)}）  "
                        + "  ".join(f"{k} {x:.3f}" for k, x in v.items()) + f"  {info['seconds']} s")


def summarize(d: Path, met: pd.DataFrame, info: pd.DataFrame, variants: list, models: list, subs: list, log):
    n_fail = int(info.get("note", pd.Series(dtype=str)).fillna("").str.contains("FAIL").sum())
    rep = [f"# {EXP_ID}（docs/15 第 7 节 P4；变体定义 docs/15c 第 0.1 节）", ""]
    G = []
    if len(met):
        for var in variants:
            mv = met[met.variant == var]
            if not len(mv):
                continue
            piv = mv.pivot_table(index="subject", columns=["model", "feature_set", "metric"], values="value", aggfunc="first")
            for k in (MAIN, SECOND):
                comps = [(m, (m, "B0+M", k), ("baseline", "B0+B2", k), "B0+M − (B0+B2)") for m in models]
                comps += [(m, (m, "B3+M", k), ("baseline", "B3", k), "B3+M − B3") for m in models]
                comps += [("baseline", ("baseline", "B3", k), ("baseline", "B0", k), "B3 − B0")]
                for m, a, b, name in comps:
                    if a in piv and b in piv:
                        G.append(dict(variant=var, model=m, compare=name, metric=k,
                                      family=(k == MAIN and name != "B3+M − B3"),
                                      **group.summarize((piv[a] - piv[b]).to_numpy(float), "two-sided")))
        G = pd.DataFrame(G)
        G["q_family"] = np.nan
        for var in variants:                          # 每个变体各自一族
            m = (G.variant == var) & G.family
            if m.any():
                G.loc[m, "q_family"] = group.bh_fdr(G.loc[m, "p"].to_numpy(float))
        G.to_csv(d / "group.tsv", sep="\t", index=False)
        med = met.groupby(["variant", "model", "feature_set", "metric"]).value.median().unstack("metric").round(4)
        F = G[G.family].copy()
        F["方向同原结论"] = np.where(F["compare"] == "B3 − B0", F["median"] > 0, F["median"] < 0)
        inf = info[info.part == "baseline"].groupby("variant")[["n_resp", "n_pairs_resp", "dist_med", "n_owners"]].median()
        rep += ["## 合理性：每个变体的患者中位（有 N1 的单位数、刺激对数、距离中位 mm、观测池 owner 数）", "",
                inf.round(1).to_string(), "",
                "## 患者中位数", "", med.to_string(), "",
                "## 判据族（每个变体一族 BH-FDR；题 B 主指标）", "",
                F[["variant", "model", "compare", "n", "median", "ci_lo", "ci_hi", "n_pos", "p", "q_family", "方向同原结论"]]
                .round(4).to_string(index=False), "",
                f"- 原结论：B0+M − (B0+B2) {REF['B0+M − (B0+B2)']}；B3 − B0 {REF['B3 − B0']}",
                f"- 方向与原结论相同的比较：{int(F['方向同原结论'].sum())} / {len(F)}；"
                f"其中 q < 0.05 的 {int(((F['q_family'] < 0.05) & F['方向同原结论']).sum())}",
                "", "## 另报（不作判据）", "",
                G[~G.family][["variant", "model", "compare", "metric", "n", "median", "n_pos", "p"]].round(4).to_string(index=False)]
    (d / "report.md").write_text("\n".join(rep) + "\n", encoding="utf-8")
    log("\n".join(rep))
    n_ev = met[met.model == "baseline"].groupby("variant").subject.nunique().to_dict() if len(met) else {}
    log(f"SUMMARY exp={EXP_ID} variants={','.join(variants)} subjects={n_ev} of {len(subs)} models={','.join(models)} fail={n_fail}")
    runs.mark_done(d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/datasets/p_d5_ds004080.yaml")
    ap.add_argument("--variants", required=True)
    ap.add_argument("--models", default=",".join(sp.PRETRAINED))
    ap.add_argument("--subjects", default="")
    ap.add_argument("--procs", type=int, default=5)
    ap.add_argument("--report-from", default="")
    a = ap.parse_args()
    variants = [v for v in a.variants.split(",") if v]
    assert all(v in sp.VARIANTS for v in variants), variants
    models = [m for m in a.models.split(",") if m]
    if a.report_from:
        d = Path(a.report_from)
        info = pd.read_csv(d / "subjects.tsv", sep="\t")
        summarize(d, pd.read_csv(d / "metrics.csv"), info, variants, models, list(info.subject.unique()), runs.Log(d))
        return
    cfg = yaml.safe_load(open(CODE / a.config, encoding="utf-8"))
    data = Path(os.environ["PRJ_DATA"])
    all_subs = sorted(Path(f).name[: -len("_labels.parquet")] for f in glob.glob(str(data / cfg["labels_dir"] / "*_labels.parquet")))
    subs = all_subs if a.subjects == "all" else ([s for s in a.subjects.split(",") if s] or cfg["subjects_gate"])
    d = runs.new_run_dir(Path(os.environ["PRJ_OUT"]), EXP_ID)
    runs.write_snapshot(d, {**cfg, "_args": vars(a), "_subjects": subs, "_n1_k": sp.N1_K, "_tail_s": sp.TAIL_S})
    log = runs.Log(d)
    log(f"{EXP_ID}: 变体 {variants}；模型 {models}；{len(subs)} 名患者")
    jobs = [(s, v, p) for v in variants for s in subs for p in ["baseline"] + models]
    I, M = [], []
    with ProcessPoolExecutor(max_workers=max(1, min(a.procs, len(jobs)))) as ex:
        futs = {ex.submit(run_part, s, cfg, data, v, p): (s, v, p) for s, v, p in jobs}
        for fu in as_completed(futs):
            s, v, p = futs[fu]
            try:
                info, rows, msg = fu.result()
            except Exception as e:  # noqa: BLE001
                info, rows, msg = dict(subject=s, variant=v, part=p, note=f"FAIL {e!r}"[:300]), [], f"FAIL {s} {v} {p} {e!r}"
            I.append(info); M += rows; log(msg)
    info = pd.DataFrame(I).sort_values(["variant", "subject", "part"])
    info.to_csv(d / "subjects.tsv", sep="\t", index=False)
    met = pd.DataFrame(M)
    if len(met):
        met.assign(exp_id=EXP_ID, run_id=os.environ.get("PRJ_RUN_ID", ""), git_commit=runs.git_commit()).to_csv(
            d / "metrics.csv", index=False)
    summarize(d, met, info, variants, models, subs, log)


if __name__ == "__main__":
    main()
