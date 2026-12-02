#!/usr/bin/env python
"""P206x：P206 的稳健性检查 R1（token 时间相关）、R2（中间层）、R3（PCA 维数）、R4（梯度提升树预测头）。
docs/08（🔒 2026-12-02，探索性，不改 P206 判定）。
  R1：在 P206 的末层特征之外加 Ms′ = token 序列相关 S_tok(e1, r)、S_tok(e2, r) 的均值与最大值（p206_extract.py --multi 的 toksim，
      与 B2 同一套按 owner 累加 / 可用折规则）；只对有逐时间步 token 的模型（BrainBERT、Chronos、MOMENT 及随机初始化）
  R2：--layer-pos first | mid：表征换成前 1/3 层或中间层（--multi 存的两层），其余与 P206 完全相同

与 scripts/p206_eval.py 的关系：评估集、折、可用折、特征块、观测池全部直接调用它的 load_subject / 同一份 cv_predict；
只改一处——
  R3：p206.n_pc 换成 --n-pc（8 / 16 / 64 / 128）；预测头仍是岭回归。基线（B0、B0+B2、B3）不受 n_pc 影响，照算作同一运行内的参照
  R4：岭回归换成 HistGradientBoostingRegressor（基线与模型同时换）；Mh 仍在训练集内 PCA 到锁定的 32 维；
      超参数网格 GBT_GRID 在内层留一折按 Spearman 选（与岭回归选 α 的流程相同）；random_state 0、不早停 → 确定性
只做题 B（docs/08 第 2 节的报告规则：主指标 + 逐刺激对内），不做题 A。
组水平：每个模型 B0+M − B0、B0+M − (B0+B2)、B3+M − B3 × 两个指标，Wilcoxon 双侧；跨 R1–R4 的 BH-FDR 在汇总脚本里做。

用法：PRJ_ARGS = --check R3 --n-pc 8 --models <…> --subjects all --procs 56
      PRJ_ARGS = --check R4 --models <…> --subjects all --procs 56
输出：$PRJ_OUT/runs/P206x_<R3_npcN | R4_gbt>/<时间>_<git7>/  metrics.csv、group.tsv、subjects.tsv、preds_reg.parquet、report.md、DONE
"""
from __future__ import annotations

import argparse
import copy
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
sys.path.insert(0, str(CODE / "scripts"))
import p206_eval as pe  # noqa: E402
from pvb.probing import runs  # noqa: E402
from pvb.stats import group  # noqa: E402
from pvb.t2 import baselines as bl, fm  # noqa: E402

MAIN, SECOND = pe.MAIN, pe.SECOND
COMPS = [("B0+M", "B0"), ("B0+M", "B0+B2"), ("B3+M", "B3")]
TOK_MODELS = {"brainbert", "chronos", "moment"}
FS_R1 = {**pe.FS, "M": ["Mh", "Ms", "Ms2"], "B0+M": ["B0", "Mh", "Ms", "Ms2"], "B3+M": ["B0", "B1", "B2", "Mh", "Ms", "Ms2"]}
GBT_GRID = [(3, 0.05), (3, 0.1), (6, 0.05), (6, 0.1)]      # (max_depth, learning_rate)；max_iter 200、min_samples_leaf 20


def _gbt(Xtr, ytr, Xte, c):
    from sklearn.ensemble import HistGradientBoostingRegressor
    if len(np.unique(ytr)) < 2:
        return np.full(len(Xte), float(np.mean(ytr)))
    m = HistGradientBoostingRegressor(max_depth=c[0], learning_rate=c[1], max_iter=200, min_samples_leaf=20,
                                      early_stopping=False, random_state=0)
    return m.fit(Xtr, ytr).predict(Xte)


def gbt_fit_predict(Xtr, ytr, Xte, C, task="reg", n_hi=0, n_pc=0):
    """替换 bl._fit_predict（只用于 reg）：高维块照原样在训练集内 PCA（bl._hi_transform），其余列原样（树模型能处理 NaN，不标准化）。"""
    assert task == "reg"
    Xtr = np.asarray(Xtr, np.float64); Xte = np.asarray(Xte, np.float64)
    if n_hi > 0 and n_pc > 0:
        lo = Xtr.shape[1] - n_hi
        Ztr, Zte = bl._hi_transform(Xtr[:, lo:], Xte[:, lo:], n_pc)
        Xtr, Xte = np.hstack([Xtr[:, :lo], Ztr]), np.hstack([Xte[:, :lo], Zte])
    return _gbt(Xtr, ytr, Xte, C)


def gbt_fit_predict_z(Ltr, ytr, Lte, Ztr, Zte, C, task="reg"):
    """替换 bl._fit_predict_z（缓存高维块变换的那条路径）。"""
    assert task == "reg"
    return _gbt(np.hstack([np.asarray(Ltr, np.float64), Ztr]), ytr, np.hstack([np.asarray(Lte, np.float64), Zte]), C)


def model_pool(sub: str, cfg: dict, data: Path, part: str, check: str, layer_pos: str):
    """→ (extra, feature_sets, 说明) 或 (None, None, 原因)。"""
    pc = cfg["p206"]
    files = sorted(glob.glob(str(data / pc["fm_dir"] / part / sub / "*_emb.npz")))
    xfiles = sorted(glob.glob(str(data / pc.get("fmx_dir", "t2/d5/fmx") / part / sub / "*_embx.npz")))
    if check in ("R3", "R4"):
        if not files:
            return None, None, "没有表征文件"
        ep = fm.EmbedPool([dict(np.load(f, allow_pickle=False)) for f in files])
        return fm.make_extra(ep), pe.FS, ""
    if not xfiles:
        return None, None, "没有多层表征文件"
    ax = [dict(np.load(f, allow_pickle=False)) for f in xfiles]
    if check == "R2":
        lays = sorted(int(x) for x in ax[0]["layers"])
        l = lays[0] if layer_pos == "first" else lays[-1]
        ep = fm.pool_from_multi(ax, f"L{l}")
        return fm.make_extra(ep), pe.FS, f"层 {l}"
    if not files:                                      # R1
        return None, None, "没有表征文件"
    ep = fm.EmbedPool([dict(np.load(f, allow_pickle=False)) for f in files])
    tp = fm.pool_from_multi(ax, "toksim")

    def extra(units, allowed):
        b = fm.fm_blocks(units, ep, allowed)
        b["Ms2"] = fm.fm_blocks(units, tp, allowed)["Ms"][:, 1:]        # 去掉无意义的 cos 列
        return b
    return extra, FS_R1, "末层 + token 相关"


def run_part(sub: str, cfg: dict, data: Path, part: str, check: str, layer_pos: str = ""):
    t0 = time.time()
    if check == "R4":                                  # 子进程里替换预测头（cv_predict 按模块属性调用）
        bl._fit_predict, bl._fit_predict_z = gbt_fit_predict, gbt_fit_predict_z
    pc = cfg["p206"]
    cb_reg = {**cfg["baselines"], **cfg["amplitude"]}
    if check == "R4":
        cb_reg["alpha_grid"] = GBT_GRID
    u, pool, pairs, fold_of = pe.load_subject(sub, cfg, data)
    n_ne = len(set(fold_of[p] for p in u.stim_pair.unique()))
    min_ne = cfg["folds"].get("min_nonempty_folds", cfg["folds"]["k"])
    info = dict(subject=sub, part=part, n_units=len(u))
    if n_ne < min_ne:
        return {**info, "note": f"不可评估：非空折 {n_ne} < {min_ne}"}, [], None, f"SKIP {sub} 非空折 {n_ne}"
    u = u.assign(unit=np.arange(len(u)))
    r = u[u.n1_detected.astype(bool)].reset_index(drop=True)
    r = r.assign(amp_log=pe.amp_target(r.winmin_uv))
    if len(r) < cb_reg["min_units"]:
        return {**info, "note": f"有 N1 的单位 < {cb_reg['min_units']}"}, [], None, f"SKIP {sub} n_resp={len(r)}"
    rows = []
    if part == "baseline":
        model, sets = "baseline", pe.BASE_SETS
        pr, _ = bl.cv_predict(r, fold_of, pool, sets, cb_reg, target="amp_log", task="reg", source=u)
    else:
        extra, fsets, why = model_pool(sub, cfg, data, part, check, layer_pos)
        if extra is None:
            return {**info, "note": f"{part}: {why}"}, [], None, f"MISS {sub} {part}: {why}"
        model, sets = part, list(pe.M_SETS)
        kw = dict(feature_sets=fsets, extra=extra, pca_blocks=("Mh",), n_pc=int(pc["n_pc"]))
        pr, _ = bl.cv_predict(r, fold_of, pool, sets, cb_reg, target="amp_log", task="reg", source=u, **kw)
    for s in sets:
        rows.append(dict(subject=sub, model=model, feature_set=s, metric=MAIN, value=bl.safe_spearman(r.amp_log, pr[s]),
                         n_pairs=r.stim_pair.nunique(), n_targets=len(r)))
        wp, n_wp = fm.within_pair_spearman(r, r.amp_log, pr[s], pc["within_pair_min"])
        rows.append(dict(subject=sub, model=model, feature_set=s, metric=SECOND, value=wp, n_pairs=n_wp, n_targets=len(r)))
    PR = r.assign(fold=r.stim_pair.map(fold_of))[pe.KEYS + ["amp_log"]].assign(**{f"{model}|{s}": pr[s] for s in sets})
    info.update(note="", seconds=round(time.time() - t0, 1))
    v = {(x["feature_set"], x["metric"]): x["value"] for x in rows}
    k = "B0+M" if model != "baseline" else "B3"
    return info, rows, PR, f"OK  {sub}  {part}  {k} {v[(k, MAIN)]:.3f}  {info['seconds']} s"


def group_table(met: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    piv = met.pivot_table(index="subject", columns=["model", "feature_set", "metric"], values="value", aggfunc="first")
    out = []
    for m in models:
        for a_s, b_s in COMPS:
            for k in (MAIN, SECOND):
                a = (m, a_s, k)
                b = ("baseline", b_s, k)
                if a not in piv or b not in piv:
                    continue
                d = (piv[a] - piv[b]).to_numpy(float)
                out.append(dict(model=m, compare=f"{a_s} − {b_s}", metric=k, **group.summarize(d, "two-sided")))
    g = pd.DataFrame(out)
    if len(g):
        g["q_within_run"] = group.bh_fdr(g["p"].to_numpy(float))
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/datasets/p_d5_ds004080.yaml")
    ap.add_argument("--check", choices=["R1", "R2", "R3", "R4"], required=True)
    ap.add_argument("--layer-pos", choices=["first", "mid"], default="mid", help="R2：前 1/3 层或中间层")
    ap.add_argument("--n-pc", default="", help="R3：PCA 维数，逗号分隔可给多个（每个一个运行目录，依次跑）")
    ap.add_argument("--models", required=True)
    ap.add_argument("--subjects", default="")
    ap.add_argument("--procs", type=int, default=5)
    a = ap.parse_args()
    if a.check == "R3":
        npcs = [int(x) for x in a.n_pc.split(",") if x]
        assert npcs and all(n > 0 for n in npcs)
        if len(npcs) > 1:                              # 每个 n_pc 一个独立子进程（同一进程里第二次建进程池会崩，本地冒烟发现）
            import subprocess
            rcs = []
            for n in npcs:
                argv = [sys.executable, "-X", "utf8", __file__, "--config", a.config, "--check", "R3", "--n-pc", str(n),
                        "--models", a.models, "--subjects", a.subjects, "--procs", str(a.procs)]
                rcs.append(subprocess.run(argv, cwd=CODE).returncode)
            print(f"SUMMARY_R3 n_pc={npcs} rcs={rcs}", flush=True)
            sys.exit(0 if not any(rcs) else 1)
        one(a, npcs[0])
    else:
        one(a, 0)


def one(a, n_pc: int):
    cfg = copy.deepcopy(yaml.safe_load(open(CODE / a.config, encoding="utf-8")))
    if a.check == "R3":
        cfg["p206"]["n_pc"] = n_pc
        exp = f"P206x_R3_npc{n_pc}"
    elif a.check == "R4":
        exp = "P206x_R4_gbt"
    elif a.check == "R2":
        exp = f"P206x_R2_{a.layer_pos}"
    else:
        exp = "P206x_R1_tok"
    data = Path(os.environ["PRJ_DATA"])
    if a.subjects == "all":
        subs = sorted(Path(f).name[: -len("_labels.parquet")] for f in glob.glob(str(data / cfg["labels_dir"] / "*_labels.parquet")))
    else:
        subs = [s for s in a.subjects.split(",") if s] or cfg["subjects_gate"]
    models = [m for m in a.models.split(",") if m]
    if a.check == "R1":                                # 只有带时间维 token 的模型（docs/08 R1）
        models = [m for m in models if m.removesuffix("-rand") in TOK_MODELS]
    d = runs.new_run_dir(Path(os.environ["PRJ_OUT"]), exp)
    runs.write_snapshot(d, {**cfg, "_args": vars(a), "_subjects": subs, "_gbt_grid": GBT_GRID if a.check == "R4" else None})
    log = runs.Log(d)
    log(f"{exp}: 模型 {models}；{len(subs)} 名患者；n_pc {cfg['p206']['n_pc']}；预测头 {'GBT ' + str(GBT_GRID) if a.check == 'R4' else '岭回归'}")
    jobs = [(s, p) for s in subs for p in ["baseline"] + models]
    I, M, PRs = [], [], []
    with ProcessPoolExecutor(max_workers=max(1, min(a.procs, len(jobs)))) as ex:
        futs = {ex.submit(run_part, s, cfg, data, p, a.check, a.layer_pos): (s, p) for s, p in jobs}
        for fu in as_completed(futs):
            s, p = futs[fu]
            try:
                info, rows, pr, msg = fu.result()
            except Exception as e:  # noqa: BLE001
                info, rows, pr, msg = dict(subject=s, part=p, note=f"FAIL {p}: {e!r}"[:300]), [], None, f"FAIL {s} {p} {e!r}"
            I.append(info); M += rows; log(msg)
            if pr is not None:
                PRs.append(pr)
    info = pd.DataFrame(I).sort_values(["subject", "part"])
    info.to_csv(d / "subjects.tsv", sep="\t", index=False)
    met = pd.DataFrame(M)
    n_fail = int(info.get("note", pd.Series(dtype=str)).fillna("").str.contains("FAIL").sum())
    rep = [f"# {exp}（探索性，docs/08）", ""]
    if len(met):
        met.assign(exp_id=exp, run_id=os.environ.get("PRJ_RUN_ID", "local"), git_commit=runs.git_commit(), track="T2",
                   dataset=cfg["dataset"], fold="all", stim_pair="all", seed=cfg["folds"]["seed"]).to_csv(d / "metrics.csv", index=False)
        pd.concat(PRs, ignore_index=True).to_parquet(d / "preds_reg.parquet", index=False)   # 长格式：每个部分一块，列名 <模型>|<组合>
        g = group_table(met, models)
        g.to_csv(d / "group.tsv", sep="\t", index=False)
        med = met.groupby(["model", "feature_set", "metric"]).value.median().unstack("metric")
        rep += ["## 各特征组合的患者中位数", "", med.round(4).to_string(), "", "## 组水平（双侧 Wilcoxon；q 只在本运行内，跨 R1–R4 的 FDR 见汇总）", "",
                g[["model", "compare", "metric", "n", "median", "ci_lo", "ci_hi", "n_pos", "p", "q_within_run"]].round(4).to_string(index=False)]
    n_ev = met.subject.nunique() if len(met) else 0
    (d / "report.md").write_text("\n".join(rep) + "\n", encoding="utf-8")
    log("\n".join(rep))
    log(f"SUMMARY exp={exp} subjects={n_ev}/{len(subs)} models={','.join(models)} fail={n_fail}")
    runs.mark_done(d)


if __name__ == "__main__":
    main()
