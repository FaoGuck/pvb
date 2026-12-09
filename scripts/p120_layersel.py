#!/usr/bin/env python
"""P120：T1 层与池化扫描（docs/15 第 7 节，2026-12-08 锁定）。

每个模型（REVE / LaBraM / CBraMod）× 窗口（W1 / W4）：候选 = 全部层 × {meanpool, c4}；
由训练折内的留一 block 交叉验证选一个（每人每折、每一列独立选；pvb/probing/select.py），外层留一 block 评估；
同时得到每个候选的固定选择结果（探索性的逐层表）。
试验、目标、正则网格、打平规则、置换（种子 = seed × 100003 + 被试号，与 s08_probe 相同）全部照实验配置，
配置由 tools/make_p120.py 从合并主检验用的 E106_window_d1_tie / E106_window_d4 生成 → 与经典 W1 / W4（E106b）可逐被试配对。

用法（云上，workflows/pvb-p120-*.yaml）:
    PRJ_STEP = scripts/p120_layersel.py
    PRJ_ARGS = --exp configs/experiments/P120_layersel_d1.yaml [--models reve] [--windows W4] [--budget-min 110]
本地冒烟：--subjects 283 --n-perm 5 --procs 1 --models cbramod --windows W1
输出 $PRJ_OUT/runs/<exp_id>/<时间>_<git7>/
    metrics.csv     与 s08 同列：predictor = <模型>_sel_<窗口>（pool = layer = sel，选择后的结果）
                    或 <模型>_fix_<窗口>（pool、layer = 该候选，固定选择）；额外列 n_cand
    selections.csv  每人 × 模型 × 窗口 × 目标 × 外层折：真实目标选中的候选（池化、层）+ 置换列里各候选被选的比例最高的一个
    preds.parquet   选择后的外层测试预测（真实目标）
    parts/          每个单元（被试 × 模型 × 窗口）一份，跑完一个落一个（超时也保留已完成的）
    report.md、config.yaml、log.txt、DONE（全部单元完成才写）
"""
from __future__ import annotations

import argparse
import importlib.util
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
from pvb.probing import cv, runs  # noqa: E402
from pvb.probing.select import nested_lobo_select  # noqa: E402

_spec = importlib.util.spec_from_file_location("s08_probe", CODE / "scripts" / "s08_probe.py")
s08 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(s08)

_DEV = None


def _init_worker(q):
    import torch

    global _DEV
    _DEV = torch.device(q.get())
    if os.environ.get("P120_TORCH_THREADS"):  # 一卡多进程时限制每个进程的 CPU 线程（p120_bench / 全量工作流设置）
        torch.set_num_threads(int(os.environ["P120_TORCH_THREADS"]))


def candidates(emb_dir: Path, sub: str, base: pd.DataFrame, mspec: dict, window: str, cache: dict):
    """返回 [(pool, layer, X)]，顺序：pools 依次，每个池化层号从 0 到末层。"""
    out = []
    for pool in mspec["pools"]:
        E = s08.embedding_tensor(emb_dir, sub, base, {"spec": {"dir": mspec["dir"]}, "window": window, "pool": pool,
                                                      "file_seed": None}, cache)
        out += [(pool, li, E[:, li]) for li in range(E.shape[1])]
    return out


def run_unit(args):
    s, model, window, cfg, data, emb_dir, n_perm, parts, deadline = args
    import torch

    tag = f"sub-{s}_{model}_{window}"
    if time.time() > deadline:
        return tag, None, "SKIP（超出时间预算，未开始）", None
    s08._DSET = cfg.get("dataset", "d1")
    dev = _DEV or cv.device()
    t0 = time.time()
    base_row = {"exp_id": cfg["exp_id"], "run_id": os.environ.get("PRJ_RUN_ID", "local"), "git_commit": runs.git_commit(),
                "dataset": cfg["dataset"]}
    try:
        m = s08.load_base(data, s, cfg["trials"]["keep_column"], tuple(sorted({t["column"] for t in cfg["targets"].values()})))
        blocks = m["block"].to_numpy()
        rng = np.random.default_rng(int(cfg["seed"]) * 100003 + s08.sub_seed(s))
        perm = cv.permutation_index(blocks, n_perm, rng)         # 与 s08_probe 完全相同 → 与 E106b 的经典特征可配对
        cand = candidates(emb_dir, s, m, cfg["select"][model], window, {})
        Xs = [X for _, _, X in cand]
        mrows, srows, prows = [], [], []
        for tname, tspec in cfg["targets"].items():
            y = m[tspec["column"]].to_numpy(dtype=float)
            if tspec.get("split") == "block_median":
                y = cv.block_median_split(y, blocks)
            Y = cv.with_permutations(y, perm)
            metric = "spearman" if tspec["task"] == "regression" else "auc"
            r = nested_lobo_select(Xs, Y, blocks, tspec["task"], cfg, dev)
            common = {**base_row, "subject": f"sub-{s}", "window": window, "target": tname, "metric": metric,
                      "n_trials": len(m), "seed": cfg["seed"], "pca": "none", "n_perm": n_perm,
                      "chance": s08.CHANCE[metric], "n_cand": len(cand)}
            mrows.append({**common, "predictor": f"{model}_sel_{window}", "pool": "sel", "layer": "sel",
                          "value": float(r["metric"][0]), "p_perm": cv.perm_p(r["metric"]),
                          "null_mean": float(np.mean(r["metric"][1:])) if n_perm else np.nan,
                          "n_features": int(Xs[0].shape[1])})
            for k, (pool, li, X) in enumerate(cand):
                mc = r["metric_cand"][k]
                mrows.append({**common, "predictor": f"{model}_fix_{window}", "pool": pool, "layer": li,
                              "value": float(mc[0]), "p_perm": cv.perm_p(mc),
                              "null_mean": float(np.mean(mc[1:])) if n_perm else np.nan, "n_features": int(X.shape[1])})
            for b, k in r["chosen"].items():
                cp = r["chosen_perm"][b]
                kp = int(np.argmax(cp))
                srows.append({"subject": f"sub-{s}", "model": model, "window": window, "target": tname, "fold_block": b,
                              "pool": cand[k][0], "layer": cand[k][1], "is_last": cand[k][1] == max(c[1] for c in cand),
                              "perm_mode_pool": cand[kp][0], "perm_mode_layer": cand[kp][1],
                              "perm_mode_frac": float(cp[kp] / max(cp.sum(), 1))})
            prows.append(pd.DataFrame({"subject": f"sub-{s}", "aligned_idx": m["aligned_idx"], "block": blocks,
                                       "predictor": f"{model}_sel_{window}", "layer": "sel", "seed": cfg["seed"], "pca": "none",
                                       "target": tname, "y_true": y, "y_pred": r["pred"][:, 0]}))
        M, S, P = pd.DataFrame(mrows), pd.DataFrame(srows), pd.concat(prows, ignore_index=True)
        M.to_csv(parts / f"{tag}_metrics.csv", index=False)
        S.to_csv(parts / f"{tag}_selections.csv", index=False)
        P.to_parquet(parts / f"{tag}_preds.parquet", index=False)
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        sel = M[M["pool"] == "sel"]
        line = (f"[P120] {tag} OK n={len(m)} cand={len(cand)} {time.time() - t0:.0f}s dev={dev}  " +
                "  ".join(f"{r.target}={r.value:.3f}(null {r.null_mean:.3f}, p={r.p_perm:.3f})" for r in sel.itertuples()))
        return tag, time.time() - t0, line, None
    except Exception:  # noqa: BLE001
        return tag, None, f"[P120] {tag} FAIL dev={dev}", traceback.format_exc()


def report(met: pd.DataFrame, sel: pd.DataFrame, path: Path, header: list[str]):
    L = header + ["", "## 选择后（每人每折内层选层与池化）：相对置换均值的提升（逐被试中位数）", "",
                  "| 预测器 | 目标 | n | 指标中位数 | 提升中位数 | p<0.05 人数 |", "|---|---|---|---|---|---|"]
    S = met[met["pool"] == "sel"]
    for (p, t), g in S.groupby(["predictor", "target"]):
        L.append(f"| {p} | {t} | {len(g)} | {g['value'].median():.3f} | {(g['value'] - g['null_mean']).median():+.3f} | "
                 f"{int((g['p_perm'] < 0.05).sum())}/{len(g)} |")
    if len(sel):
        L += ["", "## 真实目标选中的候选（全部人 × 折）", "", "| 模型 | 窗口 | 目标 | 折数 | c4 占比 | 末层占比 | 层号中位数 |", "|---|---|---|---|---|---|---|"]
        for (mo, w, t), g in sel.groupby(["model", "window", "target"]):
            L.append(f"| {mo} | {w} | {t} | {len(g)} | {(g['pool'] == 'c4').mean():.2f} | {g['is_last'].mean():.2f} | "
                     f"{g['layer'].median():.0f} |")
    L += ["", "逐层固定选择的表与正式统计（分层 Wilcoxon、6 个比较的 BH-FDR）见 scripts/p120_stats.py。"]
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def mps_start() -> str:
    """开 CUDA MPS：同一张卡上的多个进程可以真正并发跑内核（不开时只能分时轮流，一卡多进程没有提速，见 pvb-p120-bench-1）。
    不改任何计算，只改调度。必须在本进程和子进程碰 CUDA 之前调用；子进程从 os.environ 继承管道目录。"""
    import subprocess
    d = Path("/tmp/p120_mps")
    for sub in ("pipe", "log"):
        (d / sub).mkdir(parents=True, exist_ok=True)
    os.environ["CUDA_MPS_PIPE_DIRECTORY"] = str(d / "pipe")
    os.environ["CUDA_MPS_LOG_DIRECTORY"] = str(d / "log")
    try:
        r = subprocess.run(["nvidia-cuda-mps-control", "-d"], capture_output=True, text=True, timeout=30)
        return f"mps 启动 rc={r.returncode} {(r.stdout + r.stderr).strip()[:200]}"
    except Exception as e:  # noqa: BLE001
        return f"mps 启动失败 {e!r}（照常跑，只是不并发）"


def mps_stop(rd: Path) -> str:
    import shutil
    import subprocess
    try:
        srv = subprocess.run(["nvidia-cuda-mps-control"], input="get_server_list" + chr(10), capture_output=True,
                             text=True, timeout=30).stdout.strip()
        subprocess.run(["nvidia-cuda-mps-control"], input="quit" + chr(10), capture_output=True, text=True, timeout=30)
        f = Path(os.environ.get("CUDA_MPS_LOG_DIRECTORY", "/nonexistent")) / "control.log"
        if f.exists():
            shutil.copy(f, rd / "mps_control.log")
        return f"mps 结束；用过的服务进程 [{srv}]（非空 = 确实走了 MPS）"
    except Exception as e:  # noqa: BLE001
        return f"mps 结束时出错 {e!r}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", required=True)
    ap.add_argument("--subjects", nargs="*")
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--windows", nargs="*")
    ap.add_argument("--n-perm", type=int)
    ap.add_argument("--procs", type=int, default=0, help="默认 = 可见 GPU 数")
    ap.add_argument("--budget-min", type=float, default=1e9, help="超过这么多分钟后不再开始新的单元（已开始的跑完）")
    ap.add_argument("--emb-dir")
    ap.add_argument("--out-root")
    ap.add_argument("--mps", action="store_true", help="开 CUDA MPS（一卡多进程时用）")
    ap.add_argument("--units", nargs="*", help="补跑：只跑这些单元，格式 被试:模型:窗口[:预计秒数]（按预计秒数从大到小排）；给了就不用 --subjects/--models/--windows")
    ap.add_argument("--tag", default="", help="运行目录名后缀（同一分钟启动的几个任务不撞名；12-08 全量 D1 4 个任务撞进同一目录）")
    a = ap.parse_args()
    mps_msg = mps_start() if a.mps else "mps 未开"

    import torch

    data = Path(os.environ["PRJ_DATA"])
    out_root = Path(a.out_root or os.environ.get("PRJ_OUT", CODE.parent / "out"))
    cfg = yaml.safe_load(open(CODE / a.exp, encoding="utf-8"))
    ds = cfg.get("dataset", "d1")
    emb_dir = Path(a.emb_dir) if a.emb_dir else data / "features" / ds / "embeddings"
    if a.n_perm is not None:
        cfg["permutation"]["n"] = a.n_perm
    n_perm = int(cfg["permutation"]["n"])
    models = a.models or list(cfg["select"])
    windows = a.windows or cfg["windows"]
    n_gpu = torch.cuda.device_count()
    procs = a.procs or max(1, n_gpu)
    devs = [f"cuda:{i % n_gpu}" for i in range(procs)] if n_gpu else ["cpu"] * procs
    if a.tag:
        ts = time.strftime("%Y%m%d-%H%M")
        rd = Path(out_root) / "runs" / cfg["exp_id"] / f"{ts}_{runs.git_commit()[:7]}_{a.tag}"
        rd.mkdir(parents=True, exist_ok=False)
    else:
        rd = runs.new_run_dir(out_root, cfg["exp_id"])
    parts = rd / "parts"
    parts.mkdir()
    runs.write_snapshot(rd, {**cfg, "_resolved": {"devices": devs, "subjects_arg": a.subjects, "units_arg": a.units, "models": models,
                                                 "windows": windows, "git": runs.git_commit(), "run_id": os.environ.get("PRJ_RUN_ID")}})
    log = runs.Log(rd)
    log(f"[P120] {mps_msg}")
    subs = a.subjects or sorted(p.name[4:-len("_qc.parquet")] for p in (data / "interim" / ds / "qc").glob("sub-*_qc.parquet"))
    excl = {str(x).removeprefix("sub-") for x in cfg.get("exclude_subjects", [])}
    subs = [s for s in subs if s not in excl]
    # 重的单元先跑（REVE 512 维、W4），便于多进程收尾时负载均衡
    weight = {"reve": 3, "labram": 1, "cbramod": 1}
    jobs = sorted(((s, mo, w) for s in subs for mo in models for w in windows),
                  key=lambda j: (-weight.get(j[1], 1), j[2] != "W4", j[0]))
    if a.units:
        us = [u.split(":") for u in a.units]
        us = sorted(us, key=lambda u: -float(u[3]) if len(u) > 3 else 0)
        jobs = [(u[0].removeprefix("sub-"), u[1], u[2]) for u in us]
        assert all(j[1] in cfg["select"] and j[0] not in excl for j in jobs), "补跑单元里有未知模型或被排除的被试"
        subs = sorted({j[0] for j in jobs})
        models = sorted({j[1] for j in jobs})
        windows = sorted({j[2] for j in jobs})
    deadline = time.time() + a.budget_min * 60
    log(f"[P120] exp={cfg['exp_id']} run_dir={rd} gpus={n_gpu} procs={procs} subjects={len(subs)}（排除 {sorted(excl)}）"
        f" models={models} windows={windows} units={len(jobs)} n_perm={n_perm} budget_min={a.budget_min}")
    args = [(s, mo, w, cfg, data, emb_dir, n_perm, parts, deadline) for s, mo, w in jobs]
    t0 = time.time()
    if procs == 1:
        results = map(run_unit, args)
    else:
        ctx = mp.get_context("spawn")
        q = ctx.Queue()
        for d in devs:
            q.put(d)
        pool = ctx.Pool(procs, initializer=_init_worker, initargs=(q,))
        results = pool.imap_unordered(run_unit, args)
    ok, skipped, errors, secs = [], [], {}, {}
    for tag, sec, line, err in results:
        log(line + f"  [{time.time() - t0:.0f}s]")
        if err:
            errors[tag] = err
            log(err)
        elif sec is None:
            skipped.append(tag)
        else:
            ok.append(tag)
            secs[tag] = sec
    if procs > 1:
        pool.close()
        pool.join()

    mf = sorted(parts.glob("*_metrics.csv"))
    if mf:
        met = pd.concat([pd.read_csv(f) for f in mf], ignore_index=True)
        cols = runs.METRIC_COLUMNS + [c for c in met.columns if c not in runs.METRIC_COLUMNS]
        met[cols].to_csv(rd / "metrics.csv", index=False)
        sel = pd.concat([pd.read_csv(f) for f in sorted(parts.glob("*_selections.csv"))], ignore_index=True)
        sel.to_csv(rd / "selections.csv", index=False)
        pd.concat([pd.read_parquet(f) for f in sorted(parts.glob("*_preds.parquet"))], ignore_index=True).to_parquet(
            rd / "preds.parquet", index=False)
        tm = pd.Series(secs)
        per = {mo: f"{tm[[k for k in tm.index if f'_{mo}_' in k]].mean():.0f}" for mo in models if any(f"_{mo}_" in k for k in tm.index)}
        report(met, sel, rd / "report.md",
               [f"# {cfg['exp_id']} 结果概况（P120）", "",
                f"- 运行目录 {rd.name}；git {runs.git_commit()}；GPU {n_gpu}、进程 {procs}；用时 {time.time() - t0:.0f} s；置换 {n_perm} 次",
                f"- 单元 完成 {len(ok)} / 跳过 {len(skipped)} / 失败 {len(errors)}（共 {len(jobs)}）；每单元平均秒数 {per}"])
    if a.mps:
        log(f"[P120] {mps_stop(rd)}")
    if not errors and not skipped:
        runs.mark_done(rd)
    log(f"SUMMARY_P120 units_ok={len(ok)}/{len(jobs)} skipped={len(skipped)} failed={len(errors)} run_dir={rd}")
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
