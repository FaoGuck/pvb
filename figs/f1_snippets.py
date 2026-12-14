#!/usr/bin/env python
"""Fig 1 用的真实波形片段（2026-12-11，E 组作图；只为画图，不进任何分析）。

TMS-2（ds004024，P111 的连续派生 h5）：sub-CON001 async4ms 的 run-04、run-06（右 M1 → 左 FDI；该被试分析用的一侧）
    每个脉冲：刺激前 4.5 s 的 EEG（C3 及其邻居、Cz、C4；1 000 Hz）+ 两导 EMG（−50 … +150 ms；5 000 Hz）
UMCU（ds004080 原始 BrainVision）：sub-ccepAgeUMCU01 run-061233，刺激对 F55-F56（及相邻两对备用）
    每次刺激：全部 good ECoG 导联 −3.0 … +0.6 s（原始采样率）
输出：$PRJ_OUT/runs/F1_snippets/<时间>_<git7>/*.npy + meta.json（拉取：pull_run.bat <运行编号> full）
"""
from __future__ import annotations

import glob
import json
import os
import sys
import traceback
from pathlib import Path

import numpy as np

CODE = Path(os.environ["PRJ_CODE"])
sys.path.insert(0, str(CODE))
from pvb.probing import runs  # noqa: E402
from pvb.t2 import io_d5  # noqa: E402

DATA, OUT = Path(os.environ["PRJ_DATA"]), Path(os.environ["PRJ_OUT"])
TMS_DIR = DATA / "derived/d4/cont/sub-CON001/ses-async4ms"
TMS_RUNS = ["run-04", "run-06"]   # 12-14 改：CON001 分析用的是右 M1（偶数 run，左 FDI）
EEG_CH = ["C4", "FC2", "FC6", "CP2", "CP6", "Cz", "C3"]
UMCU_ROOT = DATA / "raw/ds004080"
UMCU_SUB, UMCU_RUN = "sub-ccepAgeUMCU01", "061233"
UMCU_PAIRS = ["F55-F56", "F54-F55", "F56-F57"]


def tms(d: Path, meta: dict):
    import h5py
    for r in TMS_RUNS:
        fs = sorted(glob.glob(str(TMS_DIR / f"*task-spTMS_{r}.h5")))
        print("TMS", r, fs, flush=True)
        with h5py.File(fs[0], "r") as f:
            eeg_ch = json.loads(f.attrs["eeg_ch"]); emg_ch = json.loads(f.attrs["emg_ch"])
            fe, fm = int(f.attrs["sfreq_eeg"]), int(f.attrs["sfreq_emg"])
            pul = np.asarray(f["pulse_sample_20k"])
            pick = [eeg_ch.index(c) for c in EEG_CH if c in eeg_ch]
            eeg, emg = f["eeg"], f["emg"]
            ne, nm = int(4.5 * fe), (int(0.05 * fm), int(0.15 * fm))
            E = np.full((len(pul), len(pick), ne), np.nan, np.float32)
            M = np.full((len(pul), emg.shape[0], sum(nm)), np.nan, np.float32)
            sp = sorted(pick); Ea = np.asarray(eeg[sp, :])[[sp.index(i) for i in pick]]; Ma = np.asarray(emg[:, :])   # h5py 要求下标递增
            for k, p in enumerate(pul):
                ie, im = int(p) // (20000 // fe), int(p) // (20000 // fm)
                if ie - ne >= 0:
                    E[k] = Ea[:, ie - ne: ie]
                if im - nm[0] >= 0 and im + nm[1] <= Ma.shape[1]:
                    M[k] = Ma[:, im - nm[0]: im + nm[1]]
        np.save(d / f"tms_{r}_eeg.npy", E); np.save(d / f"tms_{r}_emg.npy", M)
        meta[f"tms_{r}"] = dict(file=os.path.basename(fs[0]), eeg_ch=[eeg_ch[i] for i in pick], emg_ch=emg_ch,
                                sfreq_eeg=fe, sfreq_emg=fm, eeg_window_s=[-4.5, 0], emg_window_s=[-0.05, 0.15], n_pulses=len(pul))
        print("SNIP", r, E.shape, M.shape, flush=True)


def spes(d: Path, meta: dict):
    ev = glob.glob(str(UMCU_ROOT / UMCU_SUB / "ses-*" / "ieeg" / f"{UMCU_SUB}_*_run-{UMCU_RUN}_events.tsv"))[0]
    m = io_d5.read_run_meta(ev)
    rr = io_d5.RawReader(m)
    chans = io_d5.good_channels(m)
    picks = rr.picks(chans)
    names = [rr.names[i] for i in picks]
    pre, post = int(round(3.0 * rr.sfreq)), int(round(0.6 * rr.sfreq))
    for pr in UMCU_PAIRS:
        st = m.stim[m.stim["pair"] == pr]
        if len(st) == 0:
            print("SPES no events", pr, flush=True); continue
        X = rr.segments(picks, st["sample0"].to_numpy() - pre, pre + post)
        np.save(d / f"spes_{pr}.npy", X)
        meta[f"spes_{pr}"] = dict(n=int(len(st)), onsets_s=st["onset"].astype(float).tolist(),
                                  current=st.get("electrical_stimulation_current", st["onset"] * np.nan).astype(str).tolist())
        print("SNIP", pr, X.shape, flush=True)
    meta["spes"] = dict(subject=UMCU_SUB, run=UMCU_RUN, sfreq=rr.sfreq, channels=names, window_s=[-3.0, 0.6])


def main():
    d = runs.new_run_dir(OUT, "F1_snippets")
    meta, fail = {}, 0
    for fn in ((tms,) if os.environ.get("F1_ONLY_TMS") else (tms, spes)):
        try:
            fn(d, meta)
        except Exception:
            fail += 1; traceback.print_exc()
    (d / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    runs.mark_done(d)
    print(f"SUMMARY exp=F1_snippets parts={2 - fail}/2 fail={fail} dir={d}", flush=True)


if __name__ == "__main__":
    main()
