#!/usr/bin/env python
"""P208 第 1 步：观测段样本（docs/09；pvb/t2/p208.prep_run）。云上读原始 ds004080 一次。

每个 run：观测段 = observation.segment_table、可用通道 = observation.segment_valid（与 P204 / P206 相同）；
每个 owner 刺激对最多 --k 段（固定种子），降采样到 512 Hz、1531 点存 float16（MVPFormer 的输入）；
--bb：同一段的冻结预训练 BrainBERT 特征（PopT 的输入，读法与 P206 相同：Laplacian、2048 Hz、全部帧平均）。
已存在的 npz 跳过（断点续跑）；多卡：--workers N --gpus G（同 p206_extract.py）。
输出：$PRJ_DATA/t2/d5/p208/<患者>/<run_id>_p208.npz（channels、seg_owner、seg_next、seg_x、seg_valid[、seg_bb]）
      $PRJ_OUT/runs/P208_prep_d5/<时间>_<git7>/  runs.tsv、report.md、DONE
SUMMARY exp=P208_prep_d5 ok=…/… new=… skip=… err=…
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

CODE = Path(os.environ["PRJ_CODE"])
sys.path.insert(0, str(CODE)); sys.path.insert(0, str(CODE / "scripts"))
import p206_extract as px  # noqa: E402
from pvb.probing import runs  # noqa: E402
from pvb.t2 import encoders as encs, io_d5, observation as obs, p208  # noqa: E402

EXP_ID = "P208_prep_d5"


def out_path(root: Path, meta) -> Path:
    return root / meta.subject / f"{meta.run_id}_p208.npz"


def worker(files, a, cfg, enc_cfg, log, shard):
    dev = "cpu"
    bb = None
    if a.bb:
        import torch
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        bb = encs.make("brainbert", enc_cfg, a.models_dir, dev)
    root = Path(os.environ["PRJ_DATA"]) / "t2" / "d5" / "p208"
    raw = os.path.join(os.environ["PRJ_DATA"], cfg["raw_dir"])
    rows, xyz_cache = [], {}
    for f in files:
        try:
            meta = io_d5.read_run_meta(f)
            p = out_path(root, meta)
            if p.exists():
                rows.append(dict(run_id=meta.run_id, status="skip_exists")); continue
            t0 = time.time()
            good = io_d5.good_channels(meta, cfg["channels"]["types"], cfg["channels"]["status_good"])
            rd = io_d5.RawReader(meta)
            picks = rd.picks(good)
            chans = [rd.names[i] for i in picks]
            segs = obs.segment_table(meta.stim, meta.sfreq, rd.n_times, cfg["observation"])
            if meta.subject not in xyz_cache:
                el = io_d5.read_electrodes(raw, meta.subject)
                xyz_cache[meta.subject] = {n: tuple(v) for n, v in el[["x", "y", "z"]].iterrows()}
            out = p208.prep_run(rd, chans, picks, segs, meta.sfreq, cfg["observation"], a.k, meta.subject,
                                bb=bb, xyz=xyz_cache[meta.subject])
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_name(p.stem + ".tmp.npz")
            np.savez_compressed(tmp, **out)
            os.replace(tmp, p)
            rows.append(dict(run_id=meta.run_id, subject=meta.subject, status="ok", n_seg=len(out["seg_owner"]),
                             n_owner=len(set(out["seg_owner"])), n_ch=len(chans), seconds=round(time.time() - t0, 1),
                             mb=round(p.stat().st_size / 2**20, 1)))
            log(f"[shard {shard}] OK  {meta.run_id}  段 {rows[-1]['n_seg']}（owner {rows[-1]['n_owner']}）  通道 {len(chans)}  "
                f"{rows[-1]['seconds']} s  {rows[-1]['mb']} MB")
        except Exception as e:  # noqa: BLE001
            rows.append(dict(run_id=os.path.basename(f), status="error", error=repr(e)[:300]))
            log(f"[shard {shard}] ERR {os.path.basename(f)}: {e!r}\n{traceback.format_exc()}")
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/datasets/p_d5_ds004080.yaml")
    ap.add_argument("--subjects", default="")
    ap.add_argument("--k", type=int, default=6, help="每个 owner 刺激对最多几段")
    ap.add_argument("--bb", action="store_true", help="同时存冻结 BrainBERT 特征（PopT 的输入，要 GPU）")
    ap.add_argument("--models-dir", default="")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--gpus", type=int, default=0)
    ap.add_argument("--shard", type=int, default=-1)
    ap.add_argument("--run-dir", default="")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(CODE / a.config, encoding="utf-8"))
    enc_cfg = yaml.safe_load(open(CODE / cfg["p206"]["encoders_config"], encoding="utf-8"))
    a.models_dir = a.models_dir or os.path.join(os.environ["PRJ_DATA"], "models")
    raw = os.path.join(os.environ["PRJ_DATA"], cfg["raw_dir"])
    subs = sorted(p.name for p in Path(raw).glob("sub-*") if p.is_dir()) if a.subjects == "all" else \
        ([s for s in a.subjects.split(",") if s] or cfg["subjects_gate"])
    files = px.run_files(raw, subs)
    if a.shard >= 0:
        df = worker(files[a.shard::a.workers], a, cfg, enc_cfg, lambda *x: print(*x, flush=True), a.shard)
        (df if len(df) else pd.DataFrame(columns=["run_id", "status"])).to_csv(Path(a.run_dir) / f"shard_{a.shard}.tsv", sep="\t", index=False)
        return
    d = runs.new_run_dir(Path(os.environ["PRJ_OUT"]), EXP_ID)
    runs.write_snapshot(d, {**cfg, "_args": vars(a), "_subjects": subs})
    log = runs.Log(d)
    log(f"{EXP_ID}: {len(subs)} 名患者、{len(files)} 个 run；k={a.k}；BrainBERT 特征 {'是' if a.bb else '否'}；workers {a.workers}")
    try:                                               # 训练（p208_train.py，同一环境）要读 parquet：先在这里报告环境里有没有
        import pyarrow
        log(f"ENV_CHECK pyarrow={pyarrow.__version__}")
    except ImportError:
        log("ENV_CHECK pyarrow=MISSING（p208_train.py 在这个环境里读不了 parquet 标签）")
    t0 = time.time()
    if a.workers <= 1:
        df = worker(files, a, cfg, enc_cfg, log, -1)
    else:
        procs = []
        for i in range(a.workers):
            env = dict(os.environ)
            if a.gpus > 0:
                env["CUDA_VISIBLE_DEVICES"] = str(i % a.gpus)
            procs.append(subprocess.Popen([sys.executable, "-X", "utf8", __file__] + sys.argv[1:] + ["--shard", str(i), "--run-dir", str(d)], env=env))
        rcs = [p.wait() for p in procs]
        parts = [pd.read_csv(d / f"shard_{i}.tsv", sep="\t") for i in range(a.workers) if (d / f"shard_{i}.tsv").exists()]
        df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["status"])
        if any(rcs):
            log(f"子进程返回码 {rcs}")
            df = pd.concat([df, pd.DataFrame([dict(run_id=f"shard_{i}", status="error", error=f"rc={rc}") for i, rc in enumerate(rcs) if rc])])
    df.to_csv(d / "runs.tsv", sep="\t", index=False)
    n_ok = int((df.status == "ok").sum()); n_skip = int((df.status == "skip_exists").sum()); n_err = int((df.status == "error").sum())
    rep = [f"# {EXP_ID}", "", f"- run {len(files)}：新算 {n_ok}、跳过 {n_skip}、出错 {n_err}；用时 {(time.time() - t0) / 60:.1f} min"]
    if n_ok:
        ok = df[df.status == "ok"]
        rep += [f"- 段数中位 {ok.n_seg.median():.0f}、owner 中位 {ok.n_owner.median():.0f}、合计 {ok.mb.sum():.0f} MB"]
    (d / "report.md").write_text("\n".join(rep) + "\n", encoding="utf-8")
    log("\n".join(rep))
    log(f"SUMMARY exp={EXP_ID} ok={len(files) - n_err}/{len(files)} new={n_ok} skip={n_skip} err={n_err}")
    if n_err == 0 and files:
        runs.mark_done(d)


if __name__ == "__main__":
    main()
