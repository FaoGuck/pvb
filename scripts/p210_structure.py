#!/usr/bin/env python
"""P210：T2 可达上限诊断（docs/10，🔒 2026-12-03；探索性）。

评估集、折、可用折、预测头 = scripts/p206_eval.py 的 load_subject 与同一份 baselines.cv_predict（题 B：P205b 的单位、log 幅度、
岭回归、内层选 α）；新特征块 S1 / S2 / S3 = pvb/t2/structure.py（走 extra 接口，S2 只用可用折、S3 只用其他患者）。
  部分 "base"：上限、B0、B0+B2、B3、B0+S1/S2/S3、B3+S1/S2/S3、B3+S（= B3 + S1 + S2 + S3）
  部分 = 模型名（--models，第二阶段，需要 t2/d5/fm/）：B3+S+M（M = P206 锁定读法的 Mh + Ms，Mh 训练集内 PCA 到 32 维）
组水平（本文件的全部比较一起 BH-FDR）：B0+Sx − B0、B3+Sx − B3、B3+S − B3、B3+S+M − B3+S，题 B 主指标与逐刺激对内，双侧 Wilcoxon。
余量分解（每名患者）：B3 − B0、B3+S − B3、上限 − B3+S；读法阈值见 docs/10 第 4 节。
用法：PRJ_ARGS = --subjects all --procs 56   （第二阶段再加 --models mvpformer_s,mvpformer_s-rand,…）
输出：$PRJ_OUT/runs/P210_structure_d5/<时间>_<git7>/  metrics.csv、group.tsv、decomp.tsv、subjects.tsv、report.md、DONE
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

CODE = Path(os.environ["PRJ_CODE"])
sys.path.insert(0, str(CODE)); sys.path.insert(0, str(CODE / "scripts"))
import p206_eval as pe  # noqa: E402
from pvb.probing import runs  # noqa: E402
from pvb.stats import group  # noqa: E402
from pvb.t2 import baselines as bl, fm, folds as fo, structure as st  # noqa: E402

EXP_ID = "P210_structure_d5"
MAIN, SECOND = pe.MAIN, pe.SECOND
B3 = ["B0", "B1", "B2"]
S_SETS = {"B0+S1": ["B0", "S1"], "B0+S2": ["B0", "S2"], "B0+S3": ["B0", "S3"],
          "B3+S1": B3 + ["S1"], "B3+S2": B3 + ["S2"], "B3+S3": B3 + ["S3"], "B3+S": B3 + ["S1", "S2", "S3"]}
M_SETS = {"B3+S+M": B3 + ["S1", "S2", "S3", "Mh", "Ms"]}
FS = {**bl.FEATURE_SETS, **S_SETS, **M_SETS}
COMPS = ([(f"B0+S{i}", "B0") for i in (1, 2, 3)] + [(f"B3+S{i}", "B3") for i in (1, 2, 3)] + [("B3+S", "B3")])


def eval_units(sub: str, cfg: dict, data: Path) -> tuple[pd.DataFrame, dict]:
    """与 p206_eval.load_subject 的前半段相同（评估集 u），但不读观测池；另返回电极坐标字典。"""
    lab = pd.read_parquet(data / cfg["labels_dir"] / f"{sub}_labels.parquet")
    el = pd.read_parquet(data / "t2" / "d5" / "observation" / f"{sub}_electrodes.parquet").set_index("NAME")
    thr = fo.adjacency_threshold(el[["x", "y", "z"]].to_numpy(float), cfg["folds"]["adjacent_factor"])
    keep = fo.eval_mask(lab, el, thr)
    u = lab[keep & np.isfinite(lab.dist_mm) & lab.winmin_uv.notna()].reset_index(drop=True)
    return u, {n: tuple(v) for n, v in el[["x", "y", "z"]].iterrows()}


_CTX: dict = {}


def others_maps(cfg: dict, data: Path, subs: tuple) -> dict:
    """全部患者的 z 分数响应图（每个进程读一次）。S3 调用时去掉测试患者自己。"""
    key = (str(data), subs)
    if key not in _CTX:
        m = {}
        for s in subs:
            try:
                u, xyz = eval_units(s, cfg, data)
                if len(u):
                    m[s] = st.ResponseMap(u, xyz, zscore=True)
            except Exception:  # noqa: BLE001
                pass
        _CTX[key] = m
    return _CTX[key]


def run_part(sub: str, cfg: dict, data: Path, part: str, all_subs: tuple):
    t0 = time.time()
    pc = cfg["p206"]
    cb_reg = {**cfg["baselines"], **cfg["amplitude"]}
    u, pool, pairs, fold_of = pe.load_subject(sub, cfg, data)
    n_ne = len(set(fold_of[p] for p in u.stim_pair.unique()))
    info = dict(subject=sub, part=part, n_units=len(u))
    if n_ne < cfg["folds"].get("min_nonempty_folds", cfg["folds"]["k"]):
        return {**info, "note": f"不可评估：非空折 {n_ne}"}, [], f"SKIP {sub} 非空折 {n_ne}"
    u = u.assign(unit=np.arange(len(u)))
    r = u[u.n1_detected.astype(bool)].reset_index(drop=True)
    r = r.assign(amp_log=pe.amp_target(r.winmin_uv))
    if len(r) < cb_reg["min_units"]:
        return {**info, "note": "有 N1 的单位太少"}, [], f"SKIP {sub} n_resp={len(r)}"
    _, xyz = eval_units(sub, cfg, data)
    oth = {k: v for k, v in others_maps(cfg, data, all_subs).items() if k != sub}       # S3：不碰测试患者
    sp = st.StructurePrior(u, xyz, oth)
    rows = []
    if part == "base":
        sets = ["B0", "B0+B2", "B3"] + list(S_SETS)
        extra = lambda units, allowed: sp.blocks(units, allowed)  # noqa: E731
        kw = dict(feature_sets=FS, extra=extra)
        rows.append(dict(subject=sub, model="ceiling", feature_set="split_half", metric=MAIN,
                         value=bl.safe_spearman(r.winmin_odd_uv, r.winmin_even_uv)))
        wp, _ = fm.within_pair_spearman(r, r.winmin_odd_uv, r.winmin_even_uv, pc["within_pair_min"])
        rows.append(dict(subject=sub, model="ceiling", feature_set="split_half", metric=SECOND, value=wp))
        model = "base"
    else:
        files = sorted(glob.glob(str(data / pc["fm_dir"] / part / sub / "*_emb.npz")))
        if not files:
            return {**info, "note": f"{part}: 没有表征文件"}, [], f"MISS {sub} {part}"
        ep = fm.EmbedPool([dict(np.load(f, allow_pickle=False)) for f in files])
        sets = list(M_SETS)
        extra = lambda units, allowed: {**sp.blocks(units, allowed), **fm.fm_blocks(units, ep, allowed)}  # noqa: E731
        kw = dict(feature_sets=FS, extra=extra, pca_blocks=("Mh",), n_pc=int(pc["n_pc"]))
        model = part
    pr, _ = bl.cv_predict(r, fold_of, pool, sets, cb_reg, target="amp_log", task="reg", source=u, **kw)
    for s in sets:
        rows.append(dict(subject=sub, model=model, feature_set=s, metric=MAIN, value=bl.safe_spearman(r.amp_log, pr[s])))
        wp, _ = fm.within_pair_spearman(r, r.amp_log, pr[s], pc["within_pair_min"])
        rows.append(dict(subject=sub, model=model, feature_set=s, metric=SECOND, value=wp))
    info.update(note="", seconds=round(time.time() - t0, 1))
    v = {(x["feature_set"], x["metric"]): x["value"] for x in rows}
    k = "B3+S" if part == "base" else "B3+S+M"
    return info, rows, f"OK  {sub}  {part}  {k} {v[(k, MAIN)]:.3f}  {info['seconds']} s"


def group_and_decomp(met: pd.DataFrame, models: list[str]):
    piv = met.pivot_table(index="subject", columns=["model", "feature_set", "metric"], values="value", aggfunc="first")
    out = []
    comps = [("base", a, "base", b) for a, b in COMPS] + [(m, "B3+S+M", "base", "B3+S") for m in models]
    for ma, a, mb, b in comps:
        for k in (MAIN, SECOND):
            A, Bk = (ma, a, k), (mb, b, k)
            if A in piv and Bk in piv:
                out.append(dict(model=ma, compare=f"{a} − {b}", metric=k,
                                **group.summarize((piv[A] - piv[Bk]).to_numpy(float), "two-sided")))
    g = pd.DataFrame(out)
    if len(g):
        g["q"] = group.bh_fdr(g["p"].to_numpy(float))        # 锁定：本文件全部比较一起
    dec = []
    for k in (MAIN, SECOND):
        need = [("ceiling", "split_half", k), ("base", "B0", k), ("base", "B3", k), ("base", "B3+S", k)]
        if all(c in piv for c in need):
            c, b0, b3, b3s = (piv[x] for x in need)
            dec.append(dict(metric=k, n=int((c.notna() & b3s.notna()).sum()), ceiling=c.median(), B0=b0.median(),
                            B3=b3.median(), B3_S=b3s.median(), observed=(b3 - b0).median(), structure=(b3s - b3).median(),
                            unexplained=(c - b3s).median()))
    return g, pd.DataFrame(dec)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/datasets/p_d5_ds004080.yaml")
    ap.add_argument("--models", default="", help="第二阶段：加 B3+S+M 的模型（需要 t2/d5/fm/）")
    ap.add_argument("--subjects", default="")
    ap.add_argument("--procs", type=int, default=5)
    a = ap.parse_args()
    cfg = yaml.safe_load(open(CODE / a.config, encoding="utf-8"))
    data = Path(os.environ["PRJ_DATA"])
    all_subs = tuple(sorted(Path(f).name[: -len("_labels.parquet")] for f in glob.glob(str(data / cfg["labels_dir"] / "*_labels.parquet"))))
    subs = list(all_subs) if a.subjects == "all" else ([s for s in a.subjects.split(",") if s] or cfg["subjects_gate"])
    models = [m for m in a.models.split(",") if m]
    d = runs.new_run_dir(Path(os.environ["PRJ_OUT"]), EXP_ID)
    runs.write_snapshot(d, {**cfg, "_args": vars(a), "_subjects": subs, "_sigmas": list(st.SIGMAS)})
    log = runs.Log(d)
    log(f"{EXP_ID}: {len(subs)} 名患者（人群先验用全部 {len(all_subs)} 名中的其他人）；模型 {models or '无（第一阶段）'}；σ {st.SIGMAS}")
    jobs = [(s, p) for s in subs for p in ["base"] + models]
    I, M = [], []
    with ProcessPoolExecutor(max_workers=max(1, min(a.procs, len(jobs)))) as ex:
        futs = {ex.submit(run_part, s, cfg, data, p, all_subs): (s, p) for s, p in jobs}
        for fu in as_completed(futs):
            s, p = futs[fu]
            try:
                info, rows, msg = fu.result()
            except Exception as e:  # noqa: BLE001
                info, rows, msg = dict(subject=s, part=p, note=f"FAIL {e!r}"[:300]), [], f"FAIL {s} {p} {e!r}"
            I.append(info); M += rows; log(msg)
    info = pd.DataFrame(I).sort_values(["subject", "part"]); info.to_csv(d / "subjects.tsv", sep="\t", index=False)
    met = pd.DataFrame(M)
    n_fail = int(info.get("note", pd.Series(dtype=str)).fillna("").str.contains("FAIL").sum())
    rep = [f"# {EXP_ID}（探索性，docs/10）", ""]
    if len(met):
        met.assign(exp_id=EXP_ID, git_commit=runs.git_commit()).to_csv(d / "metrics.csv", index=False)
        g, dec = group_and_decomp(met, models)
        g.to_csv(d / "group.tsv", sep="\t", index=False); dec.to_csv(d / "decomp.tsv", sep="\t", index=False)
        med = met.groupby(["model", "feature_set", "metric"]).value.median().unstack("metric").round(4)
        rep += ["## 患者中位数", "", med.to_string(), "", "## 余量分解（每名患者算、取中位数；docs/10 第 4 节的读法看 unexplained）", "",
                dec.round(4).to_string(index=False), "", "## 组水平（双侧 Wilcoxon；q = 本文件全部比较一起 BH-FDR）", "",
                g[["model", "compare", "metric", "n", "median", "ci_lo", "ci_hi", "n_pos", "p", "q"]].round(4).to_string(index=False)]
    n_ev = met[met.model == "base"].subject.nunique() if len(met) else 0
    (d / "report.md").write_text("\n".join(rep) + "\n", encoding="utf-8")
    log("\n".join(rep))
    log(f"SUMMARY exp={EXP_ID} subjects={n_ev}/{len(subs)} models={','.join(models) or '-'} fail={n_fail}")
    runs.mark_done(d)


if __name__ == "__main__":
    main()
