#!/usr/bin/env python
"""P213 路径 E（端到端，docs/13 第 3.1 节，🔒）：模拟写成 BIDS → 原样跑 P202 → P204 → P212 提取 → P212 评估 → 与路径 F 比对。

条件：h ∈ {0, 1} × 观测量 real × 低噪声；前 --n-subjects 名虚拟患者（锁定：10 人）。
每个条件一个独立的数据根：$PRJ_OUT/../sim_E/<条件>/data（raw/ds004080 + t2/d5/…）与 …/out（各脚本的运行目录）。
真实脚本用子进程跑（PRJ_DATA / PRJ_OUT 指向上面的目录），与真实数据完全同一份代码；BIDS 原始信号在提取完后删除。
网络与路径 F 相同（结构种子 = 被试序号）；噪声是另一组抽取（连续记录）→ 比对的是逐被试的指标，不是逐位相同。
验收（第 3.1 节）：每个集合（B0、B0+B2、B3、B0+B4、B3+B4）上，F 与 E 的逐被试 Spearman 相关 ≥ 0.95（两个条件合在一起算）。
用法：PRJ_CODE=… PRJ_DATA=…(真实) PRJ_OUT=… python scripts/p213_path_e.py --n-subjects 10 --procs 8 [--f-run out/runs/P213_sim_d5/<…>]
"""
from __future__ import annotations

import argparse
import glob
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

CODE = Path(os.environ.get("PRJ_CODE", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(CODE)); sys.path.insert(0, str(CODE / "scripts"))
from pvb.probing import runs  # noqa: E402
from pvb.sim import bids_writer as bw, patient as pt  # noqa: E402

EXP_ID = "P213_path_e"
CONDS = [("h0.00_real_low", 0.0), ("h1.00_real_low", 1.0)]
SETS = ["B0", "B0+B2", "B3", "B0+B4", "B3+B4"]


def write_subject(args):
    sub, k, h, sig, prm, cfg, real_data, sim_data = args
    t0 = time.time()
    geo = pt.load_geometry(sub, real_data, cfg)
    raw = real_data / cfg["raw_dir"]
    ev_files = sorted(glob.glob(str(raw / sub / "ses-*" / "ieeg" / f"{sub}_*_events.tsv")))
    pairs = set(geo["lab"].stim_pair)
    from pvb.t2 import io_d5
    for f in ev_files:
        e = pd.read_csv(f, sep="\t")
        pairs |= set(e.loc[e["trial_type"] == "electrical_stimulation", "electrical_stimulation_site"].map(io_d5.pair_name))
    pairs = [p for p in pairs if all(x in set(geo["names"]) for x in io_d5.pair_electrodes(p))]
    from pvb.sim.network import Network
    net = Network(geo["names"], geo["xyz"], pairs, prm, h, k, dict(sigma_m=sig))
    rng = np.random.default_rng([k, int(round(h * 100)), 7])
    done = []
    for f in ev_files:
        src_dir = os.path.dirname(f)
        stem = os.path.basename(f)[: -len("_events.tsv")]
        dst_dir = str(sim_data / cfg["raw_dir"] / Path(src_dir).relative_to(raw))
        bw.copy_session_files(src_dir, dst_dir, sub)
        done.append(bw.write_run(net, src_dir, stem, dst_dir, rng, prm["spont_uv"]))
    ft = float(np.average([d["frac_trial"] for d in done], weights=[d["n_samples"] for d in done]))
    return sub, len(ev_files), sum(d["n_pulses"] for d in done), round(ft, 3), round(time.time() - t0, 1)


def run_script(script: str, subs: list[str], env: dict, procs: int, log) -> int:
    cmd = [sys.executable, "-X", "utf8", str(CODE / "scripts" / script), "--subjects", ",".join(subs), "--procs", str(procs)]
    log(f"  $ {' '.join(cmd[3:])}")
    r = subprocess.run(cmd, env=env, cwd=str(CODE), capture_output=True, text=True, encoding="utf-8", errors="replace")
    tail = [x for x in (r.stdout + r.stderr).splitlines() if "SUMMARY" in x or "Error" in x or "Traceback" in x]
    for x in tail[-5:]:
        log("    " + x)
    return r.returncode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/p213.yaml")
    ap.add_argument("--n-subjects", type=int, default=10)
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--f-run", default="", help="路径 F 的运行目录（有这两个条件）；给了就做比对")
    ap.add_argument("--keep-raw", action="store_true")
    ap.add_argument("--f-latest", default="", help="P213_sim_d5 的上级目录：取其中最新、含 noise_levels.yaml 的运行目录作 --f-run，噪声低档也从它读")
    a = ap.parse_args()
    import p213_calibrate as cal
    c213 = yaml.safe_load(open(CODE / a.config, encoding="utf-8"))
    cfg = yaml.safe_load(open(CODE / c213["dataset_config"], encoding="utf-8"))
    real = Path(os.environ["PRJ_DATA"])
    out = Path(os.environ["PRJ_OUT"])
    subs_all = cal.subject_list(real, cfg, c213)
    subs = subs_all[: a.n_subjects]
    d = runs.new_run_dir(out, EXP_ID)
    runs.write_snapshot(d, {**c213, "_args": vars(a), "_subjects": subs})
    log = runs.Log(d)
    if a.f_latest:
        cands = sorted(p for p in Path(a.f_latest).glob("*_*") if (p / "metrics.csv").exists())
        assert cands, f"{a.f_latest} 下没有路径 F 的结果"
        a.f_run = str(cands[-1])
        nl = Path(a.f_run) / "noise_levels.yaml"
        if nl.exists():
            c213["grid"]["sigma_m"] = yaml.safe_load(open(nl, encoding="utf-8"))
        log(f"路径 F：{a.f_run}；噪声档 {c213['grid']['sigma_m']}")
    sig = float(c213["grid"]["sigma_m"]["low"])
    E = []
    for cond, h in CONDS:
        root = out.parent / "sim_E" / cond
        sim_data, sim_out = root / "data", root / "out"
        if sim_data.exists():
            shutil.rmtree(sim_data)
        sim_out.mkdir(parents=True, exist_ok=True)
        log(f"{cond}：写 BIDS（{len(subs)} 人）→ {sim_data}")
        with ProcessPoolExecutor(max_workers=a.procs) as ex:
            for sub, n_run, n_pulse, ft, sec in ex.map(write_subject, [(s, subs_all.index(s), h, sig, c213["network"], cfg, real, sim_data)
                                                                   for s in subs]):
                log(f"  {sub}：{n_run} 个 run、{n_pulse} 次刺激、试验窗（低噪声）占 {ft:.3f}、{sec} s")
        env = {**os.environ, "PRJ_DATA": str(sim_data), "PRJ_OUT": str(sim_out), "PRJ_CODE": str(CODE),
               "PRJ_RUN_ID": f"{EXP_ID}_{cond}",               # P202 记 metrics 时要（云上由工作流设置）
               "MKL_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
        for scr in ["p202_ccep_labels.py", "p204_observation.py", "p212_linresp_extract.py"]:
            run_script(scr, subs, env, a.procs, log)
        if not a.keep_raw:
            for f in glob.glob(str(sim_data / cfg["raw_dir"] / "**" / "*_ieeg.eeg"), recursive=True):
                os.remove(f)
        run_script("p212_linresp_eval.py", subs, env, a.procs, log)
        ev = sorted(glob.glob(str(sim_out / "runs" / "P212_linresp_d5" / "*_*")))[-1]
        m = pd.read_csv(Path(ev) / "metrics.csv").assign(cond=cond)
        E.append(m)
        log(f"  路径 E 结果：{ev}")
    E = pd.concat(E, ignore_index=True)
    E.to_csv(d / "metrics_E.csv", index=False)
    if a.f_run:
        F = pd.read_csv(Path(a.f_run) / "metrics.csv")
        F = F[F["cond"].isin([c for c, _ in CONDS]) & (F["model"] == "base")]
        k = ["cond", "subject", "feature_set", "metric"]
        J = F[k + ["value"]].merge(E[E["model"] == "base"][k + ["value"]], on=k, suffixes=("_F", "_E"))
        J.to_csv(d / "compare_F_E.csv", index=False)
        L = [f"# {EXP_ID}：路径 F 与 E 的逐被试比对（第 3.1 节）", "", f"- F：{a.f_run}", ""]
        ok = True
        for s in SETS:
            j = J[(J["feature_set"] == s) & (J["metric"] == pt.MAIN)].dropna()
            r = float(pd.Series(j.value_F.to_numpy()).corr(pd.Series(j.value_E.to_numpy()), method="spearman")) if len(j) >= 3 else np.nan
            ok &= bool(r >= 0.95)
            L.append(f"- {s}：n = {len(j)}，逐被试 Spearman {r:.3f}；中位 F {j.value_F.median():.3f} / E {j.value_E.median():.3f}")
        L += ["", f"- **验收**：{'全部 ≥ 0.95 → 主网格用路径 F' if ok else '有 < 0.95 的 → 按锁定只用路径 E（或先查差异来源）'}"]
        (d / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
        log("\n".join(L))
    runs.mark_done(d)


if __name__ == "__main__":
    main()
