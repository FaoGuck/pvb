#!/usr/bin/env python
"""P119 / P119b / P123：T1 补充探测（docs/15 第 6.3、7 节，2026-12-08 锁定）。在 s08_probe 之上加四样东西，s08 本身不改：

1. 派生经典特征列（P119 P2）：mu_logamp = ln(mu_amp)、mu_sin_x_logamp、mu_cos_x_logamp（在每个被试的 classical 表上现算）
2. 试验子集（P119 分层）：配置 trials.subset: mu_high → 在 keep_column 的保留试验里只留 mu_amp ≥ 该被试中位数的一半
3. 训练折抽样（P119b）：配置 train_fraction: {fractions: [...], seeds: [...]} → 每个预测器在每个 (百分比, 抽样种子) 下各跑一次
   （pvb/probing/cv_frac.py；测试折不变；100 % 只跑一次，与 s08 / cv.nested_lobo 逐位相同）
4. 更多反应历史（P123）：history 的 kind 除 causal / resid 外加
     causal_mean   因果去漂移值 v（同 s08 causal）在 lags 上的均值（prev3 均值）→ 1 列
     causal_roll   v 在 t−1 … t−window 的 block 内滑动均值 → 1 列
     causal_blockdm v(t−1) 减去该 block 全部有效 v 的均值（用到同 block 将来的试验，只作描述）→ 1 列
     raw           ln MEP 原值的 lag（block 内；缺失填该被试有效 ln MEP 的均值）
     raw_roll      ln MEP 原值在 t−1 … t−window 的 block 内滑动均值
     raw_blockdm   ln MEP(t−1) 减去该 block 有效 ln MEP 的均值（同上，只作描述）
     block_index   block 在该被试里的序号（0, 1, …）
   type: history_multi + parts: [h1, h2, …] → 各部分横向拼接
其余（目标、置换、嵌套留一 block、指标、输出格式）全部照 s08：直接调用 s08 的 load_base / classical_matrix / history_matrix /
embedding_tensor / report 与 cv 的函数；置换由 (seed, 被试号) 决定，与 E101–E110 同一被试的置换相同（全集试验时）。

用法：scripts/p119_probe.py --exp configs/experiments/E119_state_d1.yaml [--subjects 283 --n-perm 20 --procs 1 --out-root …]
输出：$PRJ_OUT/runs/<exp_id>/<时间戳>_<git7>/{metrics.csv, preds.parquet, report.md, config.yaml, log.txt, DONE}
  metrics.csv 比 s08 多两列：frac（训练折使用比例，1.0 = 全部）、frac_seed（抽样种子；100 % 为 0）
  preds.parquet 只存 frac = 1 的预测
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

CODE = Path(os.environ.get("PRJ_CODE", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(CODE / "scripts"))
import s08_probe as s08  # noqa: E402
from pvb.probing import cv, cv_frac, runs  # noqa: E402

EPS_AMP = 1e-12
NEW_KINDS = {"causal_mean", "causal_roll", "causal_blockdm", "raw", "raw_roll", "raw_blockdm", "block_index"}


# ---------- 1. 派生列 ----------
def ensure_classical(data: Path, sub: str, base: pd.DataFrame, cache: dict) -> pd.DataFrame:
    if "classical" not in cache:
        s08.classical_matrix(data, sub, base, {"columns": ["mu_amp"]}, cache)
    m = cache["classical"]
    if "mu_logamp" not in m.columns:
        la = np.log(np.maximum(m["mu_amp"].to_numpy(float), EPS_AMP))
        m = m.assign(mu_logamp=la, mu_sin_x_logamp=m["mu_sin"].to_numpy(float) * la,
                     mu_cos_x_logamp=m["mu_cos"].to_numpy(float) * la)
        cache["classical"] = m
    return m


def classical_X(data, sub, base, spec, cache) -> np.ndarray:
    ensure_classical(data, sub, base, cache)
    return s08.classical_matrix(data, sub, base, spec, cache)


# ---------- 2. 试验子集 ----------
def load_base(data: Path, sub: str, cfg: dict) -> pd.DataFrame:
    tr = cfg["trials"]
    m = s08.load_base(data, sub, tr["keep_column"], tuple(sorted({t["column"] for t in cfg["targets"].values()})))
    subset = tr.get("subset")
    if subset is None:
        return m
    if subset != "mu_high":
        raise ValueError(subset)
    f = pd.read_parquet(data / "features" / s08._DSET / "classical" / f"sub-{sub}_classical.parquet")[["aligned_idx", "mu_amp"]]
    a = m[["aligned_idx"]].merge(f, on="aligned_idx", how="left")["mu_amp"].to_numpy(float)
    if np.isnan(a).any():
        raise ValueError(f"sub-{sub}: mu_amp 缺失")
    return m[a >= np.median(a)].reset_index(drop=True)          # 保留试验里 μ 幅值高的一半（中位数按保留试验算）


# ---------- 4. 反应历史 ----------
def _hist_new(data: Path, sub: str, base: pd.DataFrame, h: dict, cache: dict) -> np.ndarray:
    kind = h["kind"]
    key = ("hist_new", kind, tuple(h.get("lags", [1])), int(h.get("window", 25)), int(h.get("roll", 10)))
    if key in cache:
        return cache[key]
    q = pd.read_parquet(data / "interim" / s08._DSET / "qc" / f"sub-{sub}_qc.parquet").sort_values("aligned_idx").reset_index(drop=True)
    g = q["block"]
    ok = q["emg_valid"].astype(bool) & (q["mep_raw_uv"] > 0)
    lnm = pd.Series(np.where(ok, np.log(q["mep_raw_uv"].where(q["mep_raw_uv"] > 0, 1.0)), np.nan))
    w = int(h.get("window", 25))
    past_med = lnm.groupby(g).transform(lambda v: v.rolling(w, min_periods=1).median())
    v = pd.Series(lnm.to_numpy() - past_med.to_numpy())              # 与 s08 causal 相同
    lags = h.get("lags", [1])
    r = int(h.get("roll", 10))
    # 原值缺失（block 开头、EMG 无效）填“此前全部有效 ln MEP 的均值”（只用过去；整个记录的头几个试验用最早可得的值）
    raw_fill = lnm.expanding().mean().shift(1).bfill()
    if kind == "causal_mean":
        H = pd.concat([v.groupby(g).shift(k) for k in lags], axis=1).mean(axis=1).fillna(0.0).to_frame()
    elif kind == "causal_roll":
        H = v.groupby(g).transform(lambda s: s.shift(1).rolling(r, min_periods=1).mean()).fillna(0.0).to_frame()
    elif kind == "causal_blockdm":
        H = (v.groupby(g).shift(1) - v.groupby(g).transform("mean")).fillna(0.0).to_frame()
    elif kind == "raw":
        H = pd.concat([lnm.groupby(g).shift(k) for k in lags], axis=1).apply(lambda c: c.fillna(raw_fill))
    elif kind == "raw_roll":
        H = lnm.groupby(g).transform(lambda s: s.shift(1).rolling(r, min_periods=1).mean()).fillna(raw_fill).to_frame()
    elif kind == "raw_blockdm":
        H = (lnm.groupby(g).shift(1) - lnm.groupby(g).transform("mean")).fillna(0.0).to_frame()
    elif kind == "block_index":
        H = pd.Series(pd.factorize(g, sort=True)[0].astype(float)).to_frame()
    else:
        raise ValueError(kind)
    H.columns = [f"h{i}" for i in range(H.shape[1])]
    H.insert(0, "aligned_idx", q["aligned_idx"].to_numpy())
    cache[key] = base[["aligned_idx"]].merge(H, on="aligned_idx", how="left").drop(columns="aligned_idx").to_numpy(float)
    return cache[key]


def history_X(data, sub, base, h: dict, cache) -> np.ndarray:
    if h.get("type") == "history_multi":
        return np.hstack([history_X(data, sub, base, p, cache) for p in h["parts"]])
    if h.get("kind", "causal") in NEW_KINDS:
        return _hist_new(data, sub, base, h, cache)
    return s08.history_matrix(data, sub, base, h, cache)


# ---------- 每个被试 ----------
_DEV = None


def _init_worker(q):
    import torch

    global _DEV
    _DEV = torch.device(q.get())


def expand(cfg: dict) -> list[dict]:
    out = []
    for p in s08.expand_predictors({**cfg, "predictors": {k: v for k, v in cfg["predictors"].items()
                                                         if v.get("type") != "history_multi"}}):
        out.append(p)
    for k, v in cfg["predictors"].items():                          # history_multi 不经过 s08 的展开
        if v.get("type") == "history_multi":
            out.append({"name": k, "type": "history", "spec": v, "window": "na", "pool": "na", "layer": "na", "seed": cfg["seed"]})
    order = list(cfg["predictors"])
    return sorted(out, key=lambda p: order.index(p["name"]))


def conditions(cfg: dict) -> list[tuple[float, int]]:
    tf = cfg.get("train_fraction")
    if not tf:
        return [(1.0, 0)]
    out = []
    for f in tf["fractions"]:
        for sd in (tf["seeds"] if float(f) < 1 else [0]):
            out.append((float(f), int(sd)))
    return out


def run_subject(args):
    s, cfg, data, emb_dir, n_perm = args
    import torch

    s08._DSET = cfg.get("dataset", "d1")
    dev = _DEV or cv.device()
    t0 = time.time()
    base_row = {"exp_id": cfg["exp_id"], "run_id": os.environ.get("PRJ_RUN_ID", "local"), "git_commit": runs.git_commit(),
                "dataset": cfg["dataset"]}
    try:
        m = load_base(data, s, cfg)
        blocks = m["block"].to_numpy()
        rng = np.random.default_rng(int(cfg["seed"]) * 100003 + s08.sub_seed(s))     # 与 s08 相同
        perm = cv.permutation_index(blocks, n_perm, rng)
        targets = {}
        for tname, tspec in cfg["targets"].items():
            y = m[tspec["column"]].to_numpy(dtype=float)
            if tspec.get("split") == "block_median":
                y = cv.block_median_split(y, blocks)
            targets[tname] = (tspec, y, cv.with_permutations(y, perm))
        conds = conditions(cfg)
        masks = {c: (None if c[0] >= 1 else cv_frac.frac_masks(blocks, c[0], [int(cfg["seed"]), s08.sub_seed(s), c[1],
                                                                                int(round(c[0] * 100))],
                                                                    int(cfg.get("train_fraction", {}).get("min_per_block", 10))))
                 for c in conds}
        cache, mrows, prows = {}, [], []
        for p in expand(cfg):
            if p["type"] == "history":
                Xs = [("na", history_X(data, s, m, p["spec"], cache))]
            elif p["type"] == "classical":
                Xs = [("na", classical_X(data, s, m, p["spec"], cache))]
            elif p["type"] == "embedding":
                E = s08.embedding_tensor(emb_dir, s, m, p, cache)
                L = E.shape[1]
                lay = list(range(L)) if p["layer"] == "all" else [L - 1 if p["layer"] == "last" else int(p["layer"])]
                Xs = [(li, E[:, li]) for li in lay]
            else:
                raise ValueError(p["type"])
            boost = None
            if p["spec"].get("history"):
                H = history_X(data, s, m, p["spec"]["history"], cache)
                Xs = [(li, np.hstack([X, H])) for li, X in Xs]
                if p["spec"].get("history_unpenalized", True):
                    boost = list(range(Xs[0][1].shape[1] - H.shape[1], Xs[0][1].shape[1]))
            for li, X in Xs:
                for tname, (tspec, y, Y) in targets.items():
                    metric = "spearman" if tspec["task"] == "regression" else "auc"
                    for pca in cfg["cv"]["pca"]:
                        k = None if pca in (None, "none") else int(pca)
                        if k is not None and X.shape[1] <= k:
                            continue
                        for c in conds:
                            if masks[c] is None:
                                r = cv.nested_lobo(X, Y, blocks, tspec["task"], cfg, k, dev, boost)
                            else:
                                r = cv_frac.nested_lobo_frac(X, Y, blocks, tspec["task"], cfg, k, dev, boost, masks[c])
                            mrows.append({**base_row, "subject": f"sub-{s}", "predictor": p["name"], "window": p["window"],
                                          "pool": p["pool"], "layer": li, "target": tname, "metric": metric,
                                          "value": float(r["metric"][0]), "p_perm": cv.perm_p(r["metric"]), "n_trials": len(m),
                                          "seed": p["seed"], "pca": "none" if k is None else k, "n_features": X.shape[1],
                                          "n_perm": n_perm, "chance": s08.CHANCE[metric],
                                          "null_mean": float(np.mean(r["metric"][1:])) if n_perm else np.nan,
                                          "frac": c[0], "frac_seed": c[1],
                                          "n_train_mean": float(np.mean([mk.sum() for mk in masks[c].values()])) if masks[c] else np.nan})
                            if c[0] >= 1:
                                prows.append(pd.DataFrame({"subject": f"sub-{s}", "aligned_idx": m["aligned_idx"], "block": blocks,
                                                           "predictor": p["name"], "layer": str(li), "seed": p["seed"],
                                                           "pca": "none" if k is None else str(k), "target": tname,
                                                           "y_true": y, "y_pred": r["pred"][:, 0]}))
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        line = (f"[P119] sub-{s} OK n={len(m)} {time.time() - t0:.0f}s dev={dev}  " +
                "  ".join(f"{r['predictor']}/f{r['frac']:g}s{r['frac_seed']}/{r['target']}={r['value']:.3f}" for r in mrows[:40]))
        return s, mrows, prows, line, None
    except Exception:  # noqa: BLE001
        return s, [], [], f"[P119] sub-{s} FAIL dev={dev}", traceback.format_exc()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", required=True)
    ap.add_argument("--subjects", nargs="*")
    ap.add_argument("--n-perm", type=int)
    ap.add_argument("--procs", type=int, default=0)
    ap.add_argument("--emb-dir")
    ap.add_argument("--out-root")
    args = ap.parse_args()

    import torch

    data = Path(os.environ["PRJ_DATA"])
    out_root = Path(args.out_root or os.environ.get("PRJ_OUT", CODE.parent / "out"))
    cfg = yaml.safe_load(open(CODE / args.exp, encoding="utf-8"))
    ds = cfg.get("dataset", "d1")
    emb_dir = Path(args.emb_dir) if args.emb_dir else data / "features" / ds / "embeddings"
    if args.n_perm is not None:
        cfg["permutation"]["n"] = args.n_perm
    n_perm = int(cfg["permutation"]["n"])
    n_gpu = torch.cuda.device_count()
    procs = args.procs or max(1, n_gpu)
    devs = [f"cuda:{i % n_gpu}" for i in range(procs)] if n_gpu else ["cpu"] * procs
    rd = runs.new_run_dir(out_root, cfg["exp_id"])
    runs.write_snapshot(rd, {**cfg, "_resolved": {"devices": devs, "subjects_arg": args.subjects, "git": runs.git_commit(),
                                                 "run_id": os.environ.get("PRJ_RUN_ID"), "conditions": conditions(cfg)}})
    log = runs.Log(rd)
    subs = args.subjects or sorted(p.name[4:-len("_qc.parquet")] for p in (data / "interim" / ds / "qc").glob("sub-*_qc.parquet"))
    log(f"[P119] exp={cfg['exp_id']} run_dir={rd} gpus={n_gpu} procs={procs} subjects={len(subs)} n_perm={n_perm} "
        f"predictors={len(expand(cfg))} conditions={len(conditions(cfg))}")
    jobs = [(s, cfg, data, emb_dir, n_perm) for s in subs]
    mrows, prows, errors = [], [], {}
    t0 = time.time()
    if procs == 1:
        results = map(run_subject, jobs)
    else:
        ctx = mp.get_context("spawn")
        q = ctx.Queue()
        for d in devs:
            q.put(d)
        pool = ctx.Pool(procs, initializer=_init_worker, initargs=(q,))
        results = pool.imap_unordered(run_subject, jobs)
    for s, mr, pr, line, err in results:
        log(line + f"  [{time.time() - t0:.0f}s]")
        if err:
            errors[s] = err
            log(err)
        mrows += mr
        prows += pr
    if procs > 1:
        pool.close()
        pool.join()
    met = pd.DataFrame(mrows)
    if len(met):
        met = met.sort_values(["predictor", "frac", "frac_seed", "layer", "pca", "target", "subject"],
                              key=lambda c: c.map(lambda v: f"{v:08.3f}" if isinstance(v, (int, float, np.integer, np.floating)) else str(v)))
        cols = runs.METRIC_COLUMNS + [c for c in met.columns if c not in runs.METRIC_COLUMNS]
        met[cols].to_csv(rd / "metrics.csv", index=False)
        if prows:
            pd.concat(prows, ignore_index=True).to_parquet(rd / "preds.parquet", index=False)
        rep = met.copy()
        if rep["frac"].nunique() > 1:                                 # 报告：按百分比分行，抽样种子当作“种子”取平均
            rep["predictor"] = rep["predictor"] + "@" + (rep["frac"] * 100).round().astype(int).astype(str) + "%"
            rep["seed"] = rep["frac_seed"]
        s08.report(rep, rd / "report.md",
                   [f"# {cfg['exp_id']} 结果概况（scripts/p119_probe.py）", "",
                    f"- 运行目录: {rd.name}；git {runs.git_commit()}；GPU {n_gpu} 张、{procs} 个进程；用时 {time.time() - t0:.0f} s",
                    f"- 被试 {met['subject'].nunique()} / {len(subs)}；失败: {', '.join(errors) or '无'}；置换 {n_perm} 次；"
                    f"训练折比例条件 {conditions(cfg)}"])
    if not errors:
        runs.mark_done(rd)
    log(f"SUMMARY_P119 exp={cfg['exp_id']} subjects_ok={len(subs) - len(errors)}/{len(subs)} run_dir={rd}")
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
