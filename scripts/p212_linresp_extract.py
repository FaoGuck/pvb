#!/usr/bin/env python
"""P212 第 1 步：按 owner 累加观测段的零滞后与滞后协方差（docs/12 第 2.2 节 🔒；pvb/t2/linresp.py）。

观测段、可用通道、降采样 = P204 完全相同（observation.segment_table / segment_valid、configs 的 observation 一节）；
只是每段算的是 S0 = X Xᵀ 与 S_τ = X(t + τ) X(t)ᵀ（τ = 10 / 20 / 30 / 50 ms），而不是相关 / 相干。
用法（workflows/pvb-p212-linresp.yaml 的 extract 任务）：PRJ_ARGS = --subjects all --procs 32
输出：$PRJ_DATA/t2/d5/lagcov/<sub>/<run_id>_lag.npz   owners、channels、lags_ms、lags、sfreq、S0、S、nsamp、nseg、n_segments
      $PRJ_OUT/runs/P212_lagcov_d5/<时间>_<git7>/  runs.tsv、report.md、log.txt、DONE
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

CODE = Path(os.environ["PRJ_CODE"])
sys.path.insert(0, str(CODE))
from pvb.probing import runs  # noqa: E402
from pvb.t2 import io_d5, linresp as lr, observation as obs  # noqa: E402

EXP_ID = "P212_lagcov_d5"


def process_run(events_tsv: str, cfg: dict, out_dir: str) -> dict:
    t0 = time.time()
    meta = io_d5.read_run_meta(events_tsv)
    good = io_d5.good_channels(meta, cfg["channels"]["types"], cfg["channels"]["status_good"])
    rd = io_d5.RawReader(meta)
    picks = rd.picks(good)
    chans = [rd.names[i] for i in picks]
    segs = obs.segment_table(meta.stim, meta.sfreq, rd.n_times, cfg["observation"])
    acc = lr.owner_lag_accumulators(rd, chans, picks, segs, meta.sfreq, cfg["observation"])
    od = Path(out_dir) / meta.subject
    od.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(od / f"{meta.run_id}_lag.npz", **acc)
    return dict(run_id=meta.run_id, subject=meta.subject, sfreq=meta.sfreq, n_ch=len(chans), n_segments=len(segs),
                n_used=int(acc["n_segments"].sum()), n_owners=len(acc["owners"]), seconds=round(time.time() - t0, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/datasets/p_d5_ds004080.yaml")
    ap.add_argument("--subjects", default="")
    ap.add_argument("--procs", type=int, default=8)
    a = ap.parse_args()
    cfg = yaml.safe_load(open(CODE / a.config, encoding="utf-8"))
    root = os.path.join(os.environ["PRJ_DATA"], cfg["raw_dir"])
    if a.subjects == "all":
        subs = sorted(os.path.basename(p) for p in glob.glob(os.path.join(root, "sub-*")) if os.path.isdir(p))
    else:
        subs = [s for s in a.subjects.split(",") if s] or cfg["subjects_gate"]
    out_dir = os.path.join(os.environ["PRJ_DATA"], "t2", "d5", "lagcov")
    d = runs.new_run_dir(Path(os.environ["PRJ_OUT"]), EXP_ID)
    runs.write_snapshot(d, {**cfg, "_args": vars(a), "_subjects": subs, "_lags_ms": list(lr.LAGS_MS)})
    log = runs.Log(d)
    files = [f for s in subs for f in io_d5.find_runs(root, s)]
    log(f"{EXP_ID}: {len(subs)} 名患者，{len(files)} 个 run；滞后 {lr.LAGS_MS} ms；降采样 {cfg['observation']['sfreq']} Hz")
    rows = []
    with ProcessPoolExecutor(max_workers=min(a.procs, max(1, len(files)))) as ex:
        futs = {ex.submit(process_run, f, cfg, out_dir): f for f in files}
        for fu in as_completed(futs):
            try:
                r = fu.result(); rows.append(r)
                log(f"OK  {r['run_id']}  通道 {r['n_ch']}  段 {r['n_used']}/{r['n_segments']}  owner {r['n_owners']}  {r['seconds']} s")
            except Exception as e:  # noqa: BLE001
                rows.append(dict(run_id=os.path.basename(futs[fu]), error=repr(e)))
                log(f"ERR {os.path.basename(futs[fu])}: {e!r}\n{traceback.format_exc()}")
    df = pd.DataFrame(rows).sort_values("run_id")
    df.to_csv(d / "runs.tsv", sep="\t", index=False)
    n_err = int(df["error"].notna().sum()) if "error" in df else 0
    (d / "report.md").write_text(f"# {EXP_ID}\n\n{df.to_string(index=False)}\n", encoding="utf-8")
    log(f"SUMMARY exp={EXP_ID} ok={len(df) - n_err}/{len(files)} err={n_err}")
    if n_err == 0 and files:
        runs.mark_done(d)


if __name__ == "__main__":
    main()
