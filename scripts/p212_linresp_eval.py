#!/usr/bin/env python
"""P212 第 2 步：线性响应基线 B4 的评估（docs/12 第 2.4–2.5 节 🔒；探索性）。

评估集、折、可用折、预测头 = scripts/p206_eval.py 的 load_subject 与同一份 baselines.cv_predict（题 B：P205b 的单位、log 幅度、
岭回归、内层选 α）；B4 / B4pw = pvb/t2/linresp.py 的 LagPool.blocks（走 extra 接口，只用可用折 owner 的段）。
特征组合：B0、B0+B2、B3（参照，应与 P205b 相同）、B0+B4、B3+B4、B0+B4pw
比较（题 B 主指标 + 逐刺激对内；双侧 Wilcoxon；本文件全部比较一起 BH-FDR）：
  B0+B4 − B0、B0+B4 − (B0+B2)、**B3+B4 − B3**、B0+B4 − (B0+B4pw)
读法（第 2.5 节）：B3+B4 − B3 的中位 ≥ 0.05 且 q < 0.05 → B4 作补充经典基线；0–0.05 或 q ≥ 0.05 → 小幅、探索性；≤ 0 → 解释不了
用法：PRJ_ARGS = --subjects all --procs 56     输入：data/t2/d5/{ccep_labels, observation, lagcov}
输出：$PRJ_OUT/runs/P212_linresp_d5/<时间>_<git7>/  metrics.csv、group.tsv、subjects.tsv、report.md、DONE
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
sys.path.insert(0, str(CODE)); sys.path.insert(0, str(CODE / "scripts"))
import p206_eval as pe  # noqa: E402
from pvb.probing import runs  # noqa: E402
from pvb.stats import group  # noqa: E402
from pvb.t2 import baselines as bl, fm, linresp as lr  # noqa: E402

EXP_ID = "P212_linresp_d5"
MAIN, SECOND = pe.MAIN, pe.SECOND
B3 = ["B0", "B1", "B2"]
FS = {**bl.FEATURE_SETS, "B0+B4": ["B0", "B4"], "B3+B4": B3 + ["B4"], "B0+B4pw": ["B0", "B4pw"]}
SETS = ["B0", "B0+B2", "B3", "B0+B4", "B3+B4", "B0+B4pw"]
COMPS = [("B0+B4", "B0"), ("B0+B4", "B0+B2"), ("B3+B4", "B3"), ("B0+B4", "B0+B4pw")]


def run_subject(sub: str, cfg: dict, data: Path):
    t0 = time.time()
    pc = cfg["p206"]
    cb = {**cfg["baselines"], **cfg["amplitude"]}
    u, pool, pairs, fold_of = pe.load_subject(sub, cfg, data)
    n_ne = len(set(fold_of[p] for p in u.stim_pair.unique()))
    info = dict(subject=sub, n_units=len(u))
    if n_ne < cfg["folds"].get("min_nonempty_folds", cfg["folds"]["k"]):
        return {**info, "note": f"不可评估：非空折 {n_ne}"}, [], f"SKIP {sub} 非空折 {n_ne}"
    r = u[u.n1_detected.astype(bool)].reset_index(drop=True)
    r = r.assign(amp_log=pe.amp_target(r.winmin_uv))
    if len(r) < cb["min_units"]:
        return {**info, "note": "有 N1 的单位太少"}, [], f"SKIP {sub} n_resp={len(r)}"
    files = sorted(glob.glob(str(data / "t2" / "d5" / "lagcov" / sub / "*_lag.npz")))
    if not files:
        return {**info, "note": "没有 lagcov"}, [], f"MISS {sub} lagcov"
    lp = lr.LagPool([dict(np.load(f, allow_pickle=False)) for f in files])
    pr, _ = bl.cv_predict(r, fold_of, pool, SETS, cb, target="amp_log", task="reg", source=u,
                          feature_sets=FS, extra=lambda units, allowed: lp.blocks(units, allowed))
    rows = [dict(subject=sub, model="ceiling", feature_set="split_half", metric=MAIN,
                 value=bl.safe_spearman(r.winmin_odd_uv, r.winmin_even_uv))]
    wp, _ = fm.within_pair_spearman(r, r.winmin_odd_uv, r.winmin_even_uv, pc["within_pair_min"])
    rows.append(dict(subject=sub, model="ceiling", feature_set="split_half", metric=SECOND, value=wp))
    for s in SETS:
        rows.append(dict(subject=sub, model="base", feature_set=s, metric=MAIN, value=bl.safe_spearman(r.amp_log, pr[s])))
        wp, _ = fm.within_pair_spearman(r, r.amp_log, pr[s], pc["within_pair_min"])
        rows.append(dict(subject=sub, model="base", feature_set=s, metric=SECOND, value=wp))
    # 合理性：B4 特征的缺失比例（记录电极 / 刺激电极不在条件化集合里）
    F = lp.blocks(r, set(fold_of))                      # 只用于统计缺失比例（全部 owner），不进任何预测
    info.update(note="", seconds=round(time.time() - t0, 1), n_resp=len(r), n_lag_ch=len(lp.chans),
                b4_missing=float(np.isnan(F["B4"]).any(axis=1).mean()))
    v = {(x["feature_set"], x["metric"]): x["value"] for x in rows}
    return info, rows, (f"OK  {sub}  B3 {v[('B3', MAIN)]:.3f}  B3+B4 {v[('B3+B4', MAIN)]:.3f}  B0+B4 {v[('B0+B4', MAIN)]:.3f}  "
                        f"缺失 {info['b4_missing']:.2f}  {info['seconds']} s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/datasets/p_d5_ds004080.yaml")
    ap.add_argument("--subjects", default="")
    ap.add_argument("--procs", type=int, default=5)
    ap.add_argument("--report-from", default="", help="已有运行目录：只从其 metrics.csv / subjects.tsv 重做组水平与报告")
    a = ap.parse_args()
    if a.report_from:
        d = Path(a.report_from)
        met = pd.read_csv(d / "metrics.csv")
        info = pd.read_csv(d / "subjects.tsv", sep="\t")
        log = runs.Log(d)
        log(f"--report-from（{runs.git_commit()}）：从 metrics.csv 重做组水平与报告，不重算患者")
        summarize(d, met, info, list(info.subject), log)
        return
    cfg = yaml.safe_load(open(CODE / a.config, encoding="utf-8"))
    data = Path(os.environ["PRJ_DATA"])
    all_subs = sorted(Path(f).name[: -len("_labels.parquet")] for f in glob.glob(str(data / cfg["labels_dir"] / "*_labels.parquet")))
    subs = all_subs if a.subjects == "all" else ([s for s in a.subjects.split(",") if s] or cfg["subjects_gate"])
    d = runs.new_run_dir(Path(os.environ["PRJ_OUT"]), EXP_ID)
    runs.write_snapshot(d, {**cfg, "_args": vars(a), "_subjects": subs, "_lags_ms": list(lr.LAGS_MS), "_lambdas": list(lr.LAMBDAS)})
    log = runs.Log(d)
    log(f"{EXP_ID}: {len(subs)} 名患者；滞后 {lr.LAGS_MS} ms；λ {lr.LAMBDAS}；覆盖率 ≥ {lr.COVERAGE_MIN}")
    I, M = [], []
    with ProcessPoolExecutor(max_workers=max(1, min(a.procs, len(subs)))) as ex:
        futs = {ex.submit(run_subject, s, cfg, data): s for s in subs}
        for fu in as_completed(futs):
            s = futs[fu]
            try:
                info, rows, msg = fu.result()
            except Exception as e:  # noqa: BLE001
                info, rows, msg = dict(subject=s, note=f"FAIL {e!r}"[:300]), [], f"FAIL {s} {e!r}"
            I.append(info); M += rows; log(msg)
    info = pd.DataFrame(I).sort_values("subject"); info.to_csv(d / "subjects.tsv", sep="\t", index=False)
    met = pd.DataFrame(M)
    if len(met):
        met.assign(exp_id=EXP_ID, git_commit=runs.git_commit()).to_csv(d / "metrics.csv", index=False)
    summarize(d, met, info, subs, log)


def summarize(d: Path, met: pd.DataFrame, info: pd.DataFrame, subs: list, log):
    """组水平、读法与报告（也可用 --report-from 从已有运行目录的 metrics.csv / subjects.tsv 重做，不重算任何患者）。"""
    n_fail = int(info.get("note", pd.Series(dtype=str)).fillna("").str.contains("FAIL").sum())
    rep = [f"# {EXP_ID}（探索性，docs/12 第 2 节）", ""]
    n_ev = 0
    if len(met):
        piv = met.pivot_table(index="subject", columns=["model", "feature_set", "metric"], values="value", aggfunc="first")
        G = []
        for a_, b_ in COMPS:
            for k in (MAIN, SECOND):
                A, Bk = ("base", a_, k), ("base", b_, k)
                if A in piv and Bk in piv:
                    G.append(dict(compare=f"{a_} − {b_}", metric=k, **group.summarize((piv[A] - piv[Bk]).to_numpy(float), "two-sided")))
        G = pd.DataFrame(G)
        G["q"] = group.bh_fdr(G["p"].to_numpy(float))       # 锁定：本文件全部比较一起
        G.to_csv(d / "group.tsv", sep="\t", index=False)
        med = met.groupby(["model", "feature_set", "metric"]).value.median().unstack("metric").round(4)
        # 列名 compare 与 DataFrame.compare 方法同名：必须用 G["compare"]（12-04 云上这里用了 G.compare → 空表 → IndexError）
        main_row = G[(G["compare"] == "B3+B4 − B3") & (G["metric"] == MAIN)].iloc[0]
        verdict = ("1：B4 作补充经典基线" if main_row["median"] >= 0.05 and main_row["q"] < 0.05 else
                   "3：线性响应解释不了余量" if main_row["median"] <= 0 else "2：小幅信息，探索性")
        ce = piv[("ceiling", "split_half", MAIN)]
        share = ((piv[("base", "B3+B4", MAIN)]) / ce).median()
        rep += ["## 患者中位数", "", med.to_string(), "",
                "## 组水平（双侧 Wilcoxon；q = 本文件全部比较一起 BH-FDR）", "",
                G[["compare", "metric", "n", "median", "ci_lo", "ci_hi", "n_pos", "p", "q"]].round(4).to_string(index=False), "",
                f"- 读法（第 2.5 节）：B3+B4 − B3 中位 {main_row['median']:+.4f}、q = {main_row['q']:.3g} → **{verdict}**",
                f"- B3+B4 / 上限 的患者中位 {share:.3f}；B4 特征缺失比例中位 {info.b4_missing.median():.3f}"]
        n_ev = met[met.model == "base"].subject.nunique()
    (d / "report.md").write_text("\n".join(rep) + "\n", encoding="utf-8")
    log("\n".join(rep))
    log(f"SUMMARY exp={EXP_ID} subjects={n_ev}/{len(subs)} fail={n_fail}")
    runs.mark_done(d)


if __name__ == "__main__":
    main()
