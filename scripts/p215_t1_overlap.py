#!/usr/bin/env python
"""P215-T1（探索性；docs/15 第 7 节，2026-12-08 锁定）：基础模型嵌入与经典特征的重叠。每个被试、留一 block 交叉验证（内层留一 block 选岭回归强度，
即 cv.nested_lobo，回归、不置换），只作描述：

① 读出：从末层 meanpool 嵌入岭回归读出经典局部频带功率（loc_<W>_{theta,mu,beta,gamma}，W 与嵌入窗口相同），
   交叉验证 R² = 1 − Σ(y − ŷ)² / Σ(y − ȳ)²（外层测试预测拼接后算）
② 方差分解：目标 y_cont（mep_resid）上，经典（同窗口全套经典特征，同 E106b classical_<W>）、模型、两者拼接的交叉验证 R²；
   共同 = R²_c + R²_m − R²_cm；模型独有 = R²_cm − R²_c；经典独有 = R²_cm − R²_m（另报三者的 Spearman）
模型：配置的 models（预训练 W1 / W4，随机初始化 W4 种子 0）。
用法：scripts/p215_t1_overlap.py --exp configs/experiments/E215_overlap_d1.yaml [--subjects 283 --procs 1 --emb-dir … --out-root …]
输出：$PRJ_OUT/runs/<exp_id>/<时间戳>_<git7>/{readout.csv, varpart.csv, report.md, config.yaml, log.txt, DONE}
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
from scipy import stats as sst

CODE = Path(os.environ.get("PRJ_CODE", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(CODE / "scripts"))
import s08_probe as s08  # noqa: E402
from pvb.probing import cv, runs  # noqa: E402

BANDS = ["theta", "mu", "beta", "gamma"]


def r2(y: np.ndarray, p: np.ndarray) -> float:
    return float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))


def classical_spec(w: str) -> dict:
    return {"prefixes": [f"pow_{w}_", f"loc_{w}_", f"glob_{w}_", f"slope_{w}", f"offset_{w}"], "columns": ["mu_sin", "mu_cos", "mu_amp"]}


_DEV = None


def _init_worker(q):
    import torch

    global _DEV
    _DEV = torch.device(q.get())


def run_subject(args):
    s, cfg, data, emb_dir = args
    s08._DSET = cfg["dataset"]
    dev = _DEV or cv.device()
    t0 = time.time()
    try:
        m = s08.load_base(data, s, cfg["trials"]["keep_column"], ("mep_resid",))
        blocks = m["block"].to_numpy()
        y = m["mep_resid"].to_numpy(float)
        cache = {}
        R, V = [], []
        Xc = {}
        for w in cfg["windows"]:
            Xc[w] = s08.classical_matrix(data, s, m, classical_spec(w), cache)
            rc = cv.nested_lobo(Xc[w], y[:, None], blocks, "regression", cfg, None, dev)["pred"][:, 0]
            Xc[w] = (Xc[w], rc)
        for mod in cfg["models"]:
            w = mod["window"]
            E = s08.embedding_tensor(emb_dir, s, m, {"spec": {"dir": mod["dir"]}, "window": w, "pool": "meanpool",
                                                     "file_seed": mod.get("seed")}, cache)
            E = E[:, E.shape[1] - 1]
            cls = cache["classical"]
            T = cls[[f"loc_{w}_{b}" for b in BANDS]].to_numpy(float)
            pr = cv.nested_lobo(E, T, blocks, "regression", cfg, None, dev)["pred"]
            for j, b in enumerate(BANDS):
                R.append({"subject": f"sub-{s}", "model": mod["name"], "window": w, "feature": f"loc_{w}_{b}",
                          "r2": r2(T[:, j], pr[:, j]), "spearman": float(sst.spearmanr(T[:, j], pr[:, j])[0])})
            X_c, pc = Xc[w]
            pm = cv.nested_lobo(E, y[:, None], blocks, "regression", cfg, None, dev)["pred"][:, 0]
            pcm = cv.nested_lobo(np.hstack([X_c, E]), y[:, None], blocks, "regression", cfg, None, dev)["pred"][:, 0]
            a, b_, c = r2(y, pc), r2(y, pm), r2(y, pcm)
            V.append({"subject": f"sub-{s}", "model": mod["name"], "window": w, "n": len(y),
                      "r2_classical": a, "r2_model": b_, "r2_both": c, "shared": a + b_ - c,
                      "unique_model": c - a, "unique_classical": c - b_,
                      "rho_classical": float(sst.spearmanr(y, pc)[0]), "rho_model": float(sst.spearmanr(y, pm)[0]),
                      "rho_both": float(sst.spearmanr(y, pcm)[0])})
        return s, R, V, f"[P215] sub-{s} OK n={len(y)} {time.time() - t0:.0f}s dev={dev}", None
    except Exception:  # noqa: BLE001
        return s, [], [], f"[P215] sub-{s} FAIL", traceback.format_exc()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", required=True)
    ap.add_argument("--subjects", nargs="*")
    ap.add_argument("--procs", type=int, default=0)
    ap.add_argument("--emb-dir")
    ap.add_argument("--out-root")
    args = ap.parse_args()
    import torch

    data = Path(os.environ["PRJ_DATA"])
    out_root = Path(args.out_root or os.environ.get("PRJ_OUT", CODE.parent / "out"))
    cfg = yaml.safe_load(open(CODE / args.exp, encoding="utf-8"))
    ds = cfg["dataset"]
    emb_dir = Path(args.emb_dir) if args.emb_dir else data / "features" / ds / "embeddings"
    n_gpu = torch.cuda.device_count()
    procs = args.procs or max(1, n_gpu)
    devs = [f"cuda:{i % n_gpu}" for i in range(procs)] if n_gpu else ["cpu"] * procs
    rd = runs.new_run_dir(out_root, cfg["exp_id"])
    runs.write_snapshot(rd, {**cfg, "_resolved": {"devices": devs, "git": runs.git_commit(), "run_id": os.environ.get("PRJ_RUN_ID")}})
    log = runs.Log(rd)
    subs = args.subjects or sorted(p.name[4:-len("_qc.parquet")] for p in (data / "interim" / ds / "qc").glob("sub-*_qc.parquet"))
    log(f"[P215] exp={cfg['exp_id']} run_dir={rd} gpus={n_gpu} procs={procs} subjects={len(subs)}")
    jobs = [(s, cfg, data, emb_dir) for s in subs]
    R, V, errors = [], [], {}
    if procs == 1:
        results = map(run_subject, jobs)
    else:
        ctx = mp.get_context("spawn")
        q = ctx.Queue()
        for d in devs:
            q.put(d)
        pool = ctx.Pool(procs, initializer=_init_worker, initargs=(q,))
        results = pool.imap_unordered(run_subject, jobs)
    for s, r_, v_, line, err in results:
        log(line)
        if err:
            errors[s] = err
            log(err)
        R += r_
        V += v_
    if procs > 1:
        pool.close()
        pool.join()
    R, V = pd.DataFrame(R), pd.DataFrame(V)
    if len(R):
        R.to_csv(rd / "readout.csv", index=False)
        V.to_csv(rd / "varpart.csv", index=False)
        L = [f"# {cfg['exp_id']}（P215-T1，探索性）", "", f"- 被试 {V['subject'].nunique()}；失败 {', '.join(errors) or '无'}", "",
             "## ① 从嵌入读出经典局部频带功率：交叉验证 R²（被试中位数）", "",
             "```", R.pivot_table(index=["model", "window"], columns="feature", values="r2", aggfunc="median").round(3).to_string(),
             "```", "", "## ② y_cont 方差分解（被试中位数）", "", "```",
             V.groupby(["model", "window"])[["r2_classical", "r2_model", "r2_both", "shared", "unique_model", "unique_classical",
                                             "rho_classical", "rho_model", "rho_both"]].median().round(4).to_string(), "```"]
        (rd / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    if not errors:
        runs.mark_done(rd)
    log(f"SUMMARY_P215 exp={cfg['exp_id']} subjects_ok={len(subs) - len(errors)}/{len(subs)} run_dir={rd}")
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
