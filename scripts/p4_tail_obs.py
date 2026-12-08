#!/usr/bin/env python
"""P4 的 T_tail 变体：按 T_tail = 2.5 / 3.0 s 重算 P204 观测池（B2 的输入；docs/15 第 7 节、docs/15c 第 0.1 节）。

与 scripts/p204_observation.py 用同一个 process_run（同一套观测段规则、屏蔽、降采样、连接度），只改 observation.t_tail，
输出写到 data/t2/d5/p4/tail{25,30}/observation/（不碰默认的 data/t2/d5/observation/）。电极表不重写（评估读默认目录的）。
用法：PRJ_ARGS = --tails tail25,tail30 --subjects all --procs 32      输入：data/raw/ds004080（全量）
输出：$PRJ_DATA/t2/d5/p4/tail{25,30}/observation/<sub>/<run_id>_{obs.npz,segments.parquet}
      $PRJ_OUT/runs/P4_tail_obs_d5/<时间>_<git7>/  runs.tsv、report.md、DONE
"""
from __future__ import annotations

import argparse
import copy
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import yaml

CODE = Path(os.environ["PRJ_CODE"])
sys.path.insert(0, str(CODE)); sys.path.insert(0, str(CODE / "scripts"))
import p204_observation as p204  # noqa: E402
from pvb.probing import runs  # noqa: E402
from pvb.t2 import io_d5, suppl as sp  # noqa: E402

EXP_ID = "P4_tail_obs_d5"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/datasets/p_d5_ds004080.yaml")
    ap.add_argument("--tails", default="tail25,tail30")
    ap.add_argument("--subjects", default="")
    ap.add_argument("--procs", type=int, default=8)
    a = ap.parse_args()
    cfg0 = yaml.safe_load(open(CODE / a.config, encoding="utf-8"))
    tails = [t for t in a.tails.split(",") if t]
    root = os.path.join(os.environ["PRJ_DATA"], cfg0["raw_dir"])
    if a.subjects == "all":
        subs = sorted(p.name for p in Path(root).glob("sub-*") if p.is_dir())
    else:
        subs = [s for s in a.subjects.split(",") if s] or cfg0["subjects_gate"]
    files = [f for s in subs for f in io_d5.find_runs(root, s)]
    d = runs.new_run_dir(Path(os.environ["PRJ_OUT"]), EXP_ID)
    runs.write_snapshot(d, {**cfg0, "_args": vars(a), "_subjects": subs, "_tail_s": {t: sp.TAIL_S[t] for t in tails}})
    log = runs.Log(d)
    log(f"{EXP_ID}: T_tail {[sp.TAIL_S[t] for t in tails]} s；{len(subs)} 名患者，{len(files)} 个 run")
    rows = []
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=max(1, min(a.procs, len(files) * len(tails)))) as ex:
        futs = {}
        for t in tails:
            cfg = copy.deepcopy(cfg0)
            cfg["observation"]["t_tail"] = sp.TAIL_S[t]
            out_dir = os.path.join(os.environ["PRJ_DATA"], sp.TAIL_DIR[t], "observation")
            os.makedirs(out_dir, exist_ok=True)
            for f in files:
                futs[ex.submit(p204.process_run, f, cfg, out_dir)] = (t, f)
        for fu in as_completed(futs):
            t, f = futs[fu]
            try:
                r = fu.result(); r["tail"] = t; rows.append(r)
                log(f"OK  {t}  {r['run_id']}  段 {r['n_segments']}（{r['obs_total_min']} min，中位 {r['seg_len_med_s']} s）"
                    f"  owner {r['n_owners']}  {r['seconds']} s")
            except Exception as e:  # noqa: BLE001
                rows.append(dict(tail=t, run_id=os.path.basename(f), error=repr(e)))
                log(f"ERR {t} {os.path.basename(f)}: {e!r}\n{traceback.format_exc()}")
    df = pd.DataFrame(rows).sort_values(["tail", "run_id"])
    df.to_csv(d / "runs.tsv", sep="\t", index=False)
    n_err = int(df["error"].notna().sum()) if "error" in df else 0
    ok = df[df["error"].isna()] if "error" in df else df
    g = ok.groupby("tail").agg(runs=("run_id", "nunique"), seg=("n_segments", "sum"), seg_len_med=("seg_len_med_s", "median"),
                               obs_min=("obs_total_min", "sum"), owners=("n_owners", "sum"))
    rep = f"# {EXP_ID}\n\n{g.round(3).to_string()}\n\n用时 {(time.time() - t0) / 60:.1f} min\n"
    (d / "report.md").write_text(rep, encoding="utf-8")
    log(rep)
    log(f"SUMMARY exp={EXP_ID} ok={len(df) - n_err}/{len(files) * len(tails)} err={n_err}")
    if n_err == 0 and files:
        runs.mark_done(d)


if __name__ == "__main__":
    main()
