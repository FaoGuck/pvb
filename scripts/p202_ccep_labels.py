#!/usr/bin/env python
"""P202：D5（ds004080）CCEP 标签——每个 run、每个刺激对、每个记录电极的 N1 有无 / 幅度 / 潜伏期（00 第 4 节 P202）。

算法复现 ds004080 作者的 mnl_ccepAge（细节与出处见 configs/datasets/p_d5_ds004080.yaml 和 pvb/t2/ccep.py）。
同时存下每个刺激对的平均波形（全部 / 奇数次 / 偶数次试验），给 P203（split-half 上限）和 P204（T_tail）用，
以后不必再读原始信号。与 derivatives/av_ccep 的逐项核对在 P201 看清 .mat 结构后另写（p202b）。

防泄漏（00 第 6 节第 3 条）：标签只用刺激后的数据；这里不产生任何观测段特征。

用法（workflows/pvb-p202-ccep-gate.yaml）：
    PRJ_STEP = scripts/p202_ccep_labels.py
    PRJ_ARGS = --config configs/datasets/p_d5_ds004080.yaml            （默认 = 闸门 5 名患者）
             [--subjects sub-ccepAgeUMCU01,sub-ccepAgeUMCU02] [--procs 8]
输入：$PRJ_DATA/raw/ds004080/<sub>/ses-*/ieeg/*（BrainVision + sidecar）
输出：$PRJ_DATA/t2/d5/ccep_labels/<sub>/<run_id>_ccep.npz      平均波形与 N1（见 save_npz）
      $PRJ_DATA/t2/d5/ccep_labels/<sub>_labels.parquet         长表：每行 = run × 刺激对 × 记录电极（含饱和比例 sat_frac_n1win / sat_frac_base；奇偶两半的 N1 与 N1 窗内最小值 winmin_*，供 P203）
      $PRJ_DATA/t2/d5/ccep_labels/<sub>_stim_saturation.parquet 被刺激电极从饱和恢复的时间（P201b 发现贴在放大器上限）
      $PRJ_OUT/runs/P202_ccep_labels_d5/<时间>_<git7>/          config、env、log、runs.tsv、metrics.csv、report.md、DONE
"""
from __future__ import annotations

import argparse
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
from pvb.t2 import ccep, io_d5  # noqa: E402

EXP_ID = "P202_ccep_labels_d5"
DIST_BINS = [0, 10, 20, 30, 40, 60, 1000]


def process_run(events_tsv: str, cfg: dict, root: str, out_dir: str) -> tuple[dict, pd.DataFrame]:
    t0 = time.time()
    meta = io_d5.read_run_meta(events_tsv)
    good = io_d5.good_channels(meta, cfg["channels"]["types"], cfg["channels"]["status_good"])
    rd = io_d5.RawReader(meta)
    picks = rd.picks(good)
    chans = [rd.names[i] for i in picks]
    # vhdr 的 SamplingInterval 有舍入（2048 Hz 的 run 读出来是 2048.0002）；P201 核对过 sample_start = round(onset × json 采样率)，
    # 所以时间一律用 json 的采样率，只在相差超过万分之一时报错
    if abs(rd.sfreq / meta.sfreq - 1) > 1e-4:
        raise ValueError(f"采样率不一致：vhdr {rd.sfreq} vs json {meta.sfreq}")
    sf = meta.sfreq
    e = cfg["epoch"]
    off = int(round(e["tmin"] * sf))
    n_samp = int(round((e["tmax"] - e["tmin"]) * sf))
    tt = (np.arange(n_samp) + off) / sf
    el = io_d5.read_electrodes(root, meta.subject)
    xyz = el.reindex(chans)[["x", "y", "z"]].to_numpy(float)

    sat_thr = cfg["n1"]["max_abs_uv"]
    w_n1 = (tt > cfg["n1"]["tmin"]) & (tt <= cfg["n1"]["tmax"])
    w_base = (tt > cfg["avg_baseline"]["tmin"]) & (tt < cfg["avg_baseline"]["tmax"])
    w_post = tt > 0
    tt_post = tt[w_post]
    stim_rows = []
    st = meta.stim
    # P216（00 第 14 节 2026-12-09 锁定）：事件有 status 列时（Mayo），status 不是 good 的刺激不进 N1 平均；
    # 它们仍是脉冲，观测段（P204）照样以它们为界。D5 的事件没有 status 列，不受影响
    if "status" in st.columns:
        st = st[st["status"].astype(str) == "good"]
    rows, skipped = [], {"few_trials": 0, "stim_el_bad": 0}
    A, O, E, P, NT = [], [], [], [], []
    for pair, g in st.groupby("pair", sort=True):
        if len(g) < cfg["stim"]["min_trials"]:
            skipped["few_trials"] += 1
            continue
        e1, e2 = io_d5.pair_electrodes(pair)
        if cfg["stim"]["drop_pair_if_stim_el_bad"] and not (e1 in good and e2 in good):
            skipped["stim_el_bad"] += 1
            continue
        trials = rd.segments(picks, g["sample0"].to_numpy() + off, n_samp)
        ok = np.isfinite(trials).all(axis=(1, 2))
        trials = trials[ok]
        if trials.shape[0] < cfg["stim"]["min_trials"]:
            skipped["few_trials"] += 1
            continue
        stim_idx = [i for i, c in enumerate(chans) if c in (e1, e2)]
        # 饱和（P201b：被刺激电极从 0 ms 起贴在放大器上限 ±3200 µV，200 ms 后仍未恢复）。用原始试验（未减基线）
        sat = np.abs(trials) >= sat_thr                                    # (n_trial, n_ch, n_t)
        sat_n1 = sat[:, :, w_n1].any(axis=2).mean(axis=0)                  # 每通道：N1 窗内有饱和的试验比例
        sat_base = sat[:, :, w_base].any(axis=2).mean(axis=0)              # 每通道：基线窗内有饱和的试验比例
        for c in stim_idx:                                                 # 被刺激电极多久恢复
            s_post = sat[:, c, :][:, w_post]
            last = np.array([tt_post[np.where(r)[0][-1]] if r.any() else 0.0 for r in s_post])
            stim_rows.append((meta.run_id, meta.subject, pair, chans[c], trials.shape[0], float(np.median(last)),
                              float(last.max()), float(s_post[:, -1].mean())))
        avg = ccep.average(trials, tt, cfg)
        halves = [ccep.average(trials[0::2], tt, cfg), ccep.average(trials[1::2], tt, cfg)]
        for x in [avg] + halves:
            x[stim_idx] = np.nan                         # mnl：刺激电极本身不评估
        n1 = ccep.detect_n1(avg, tt, cfg["n1"])
        n1h = [ccep.detect_n1(h, tt, cfg["n1"]) for h in halves]          # P203：奇 / 偶两半各自按同一规则判 N1
        with np.errstate(all="ignore"):
            wmin = [np.nanmin(x[:, w_n1], axis=1) for x in [avg] + halves]   # N1 窗内最小值：总有定义（P203 幅度可靠度用）
        tail = ccep.tail_time(avg, tt, sf, cfg["tail"])
        a_s, tts = ccep.to_store(avg, tt, sf, cfg["store"])
        o_s, _ = ccep.to_store(halves[0], tt, sf, cfg["store"])
        e_s, _ = ccep.to_store(halves[1], tt, sf, cfg["store"])
        A.append(a_s); O.append(o_s); E.append(e_s); P.append(pair); NT.append(trials.shape[0])
        mid = np.nanmean(el.reindex([e1, e2])[["x", "y", "z"]].to_numpy(float), axis=0)
        dist = np.linalg.norm(xyz - mid, axis=1)
        cur = pd.to_numeric(g["electrical_stimulation_current"], errors="coerce").median() * 1000
        for c, ch in enumerate(chans):
            if c in stim_idx:
                continue
            rows.append((meta.run_id, meta.subject, pair, ch, trials.shape[0], bool(n1["detected"][c]),
                         n1["latency_s"][c] * 1000, n1["amp_uv"][c], n1["sd_uv"][c], tail[c], dist[c], cur,
                         float(sat_n1[c]), float(sat_base[c]),
                         bool(n1h[0]["detected"][c]), bool(n1h[1]["detected"][c]),
                         n1h[0]["amp_uv"][c], n1h[1]["amp_uv"][c],
                         n1h[0]["latency_s"][c] * 1000, n1h[1]["latency_s"][c] * 1000,
                         float(wmin[0][c]), float(wmin[1][c]), float(wmin[2][c])))
    lab = pd.DataFrame(rows, columns=["run_id", "subject", "stim_pair", "channel", "n_trials", "n1_detected",
                                      "n1_latency_ms", "n1_amp_uv", "base_sd_uv", "tail_s", "dist_mm", "current_ma",
                                      "sat_frac_n1win", "sat_frac_base",
                                      "n1_detected_odd", "n1_detected_even", "n1_amp_odd_uv", "n1_amp_even_uv",
                                      "n1_latency_odd_ms", "n1_latency_even_ms",
                                      "winmin_uv", "winmin_odd_uv", "winmin_even_uv"])
    sat_df = pd.DataFrame(stim_rows, columns=["run_id", "subject", "stim_pair", "stim_electrode", "n_trials",
                                              "recover_med_s", "recover_max_s", "sat_at_epoch_end_frac"])
    od = Path(out_dir) / meta.subject
    od.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        od / f"{meta.run_id}_ccep.npz",
        avg=np.stack(A) if A else np.zeros((0, len(chans), 0), np.float32),
        avg_odd=np.stack(O) if O else np.zeros((0, len(chans), 0), np.float32),
        avg_even=np.stack(E) if E else np.zeros((0, len(chans), 0), np.float32),
        tt=tts if A else np.zeros(0), stim_pairs=np.array(P), channels=np.array(chans),
        n_trials=np.array(NT), sfreq_native=sf, sfreq_store=cfg["store"]["sfreq"])
    summ = dict(run_id=meta.run_id, subject=meta.subject, sfreq=sf, n_good_ch=len(chans),
                n_stim_events=len(st), n_pairs_all=st["pair"].nunique(), n_pairs_used=len(P),
                skip_few_trials=skipped["few_trials"], skip_stim_el_bad=skipped["stim_el_bad"],
                n_eval=len(lab), n1_rate=float(lab.n1_detected.mean()) if len(lab) else np.nan,
                seconds=round(time.time() - t0, 1))
    return summ, lab, sat_df


def report(runs_df: pd.DataFrame, lab: pd.DataFrame, cfg: dict, sat: pd.DataFrame) -> tuple[str, pd.DataFrame]:
    lab = lab.copy()
    lab["dist_bin"] = pd.cut(lab.dist_mm, DIST_BINS, right=False)
    det = lab[lab.n1_detected]
    lines = [f"# {EXP_ID}", "",
             f"- run {len(runs_df)} 个（失败 {int(runs_df.get('error', pd.Series(dtype=str)).notna().sum())}），"
             f"刺激对 {int(runs_df.n_pairs_used.sum())} 个，评估的 刺激对 × 电极 {len(lab)} 个，N1 出现率 {lab.n1_detected.mean():.3f}",
             "", "## 每名患者", ""]
    per = lab.groupby("subject").agg(n_pairs=("stim_pair", "nunique"), n_eval=("n1_detected", "size"),
                                     n1_rate=("n1_detected", "mean")).reset_index()
    per = per.merge(det.groupby("subject").agg(lat_med_ms=("n1_latency_ms", "median"),
                                               amp_med_uv=("n1_amp_uv", "median"),
                                               tail_med_s=("tail_s", "median"),
                                               tail_p90_s=("tail_s", lambda x: x.quantile(0.9)),
                                               tail_p95_s=("tail_s", lambda x: x.quantile(0.95)),
                                               tail_gt1s=("tail_s", lambda x: (x > 1.0).mean())).reset_index(),
                    on="subject", how="left")
    lines += [per.round(3).to_string(index=False), "",
              "## 合理性检查 1：N1 出现率随距离下降（00 第 7.3 节第 1 条）", ""]
    bydist = lab.groupby(["subject", "dist_bin"], observed=False).n1_detected.mean().unstack().round(3)
    lines += [bydist.to_string(), "",
              "## CCEP 持续时间 → T_tail（P204；只看有 N1 的 刺激对 × 电极）", "",
              f"- tail_s = 整流平均波形（{cfg['tail']['smooth_s']*1000:g} ms 平滑）最后一次超过 {cfg['tail']['sd_mult']:g}×基线 SD 的时刻",
              f"- 全体：中位 {det.tail_s.median():.3f} s，90% {det.tail_s.quantile(0.9):.3f} s，95% {det.tail_s.quantile(0.95):.3f} s，"
              f"> 1.0 s 的比例 {(det.tail_s > 1.0).mean():.3f}",
              "", f"## 饱和（|信号| ≥ {cfg['n1']['max_abs_uv']:g} µV；P201b 发现被刺激电极贴在放大器上限）", ""]
    if len(sat):
        lines += [f"- 被刺激电极恢复时间（每个刺激对 × 电极取试验中位数）：中位 {sat.recover_med_s.median():.3f} s，"
                  f"95% {sat.recover_med_s.quantile(0.95):.3f} s，最大 {sat.recover_max_s.max():.3f} s；"
                  f"epoch 末（+{cfg['epoch']['tmax']:g} s）仍饱和的比例 {sat.sat_at_epoch_end_frac.mean():.3f}",
                  "- 按患者：", sat.groupby("subject").agg(recover_med_s=("recover_med_s", "median"),
                                                         recover_p95_s=("recover_med_s", lambda x: x.quantile(0.95)),
                                                         still_sat_end=("sat_at_epoch_end_frac", "mean")).round(3).to_string(), ""]
    lines += [f"- 记录电极：基线窗（{cfg['avg_baseline']['tmin']:g}…{cfg['avg_baseline']['tmax']:g} s）里有饱和试验的 刺激对 × 电极 "
              f"{(lab.sat_frac_base > 0).mean():.3f}；N1 窗里有饱和试验的 {(lab.sat_frac_n1win > 0).mean():.3f}；"
              f"其中被判为有 N1 的 {(det.sat_frac_n1win > 0).mean():.3f}"]
    metrics = []
    for _, r in per.iterrows():
        for m in ["n1_rate", "lat_med_ms", "amp_med_uv", "tail_med_s", "tail_p95_s", "tail_gt1s"]:
            metrics.append(dict(exp_id=EXP_ID, run_id=os.environ["PRJ_RUN_ID"], git_commit=runs.git_commit(),
                                track="T2", dataset=cfg["dataset"], subject=r.subject, metric=m, value=r[m],
                                n_pairs=r.n_pairs, n_targets=r.n_eval))
    return "\n".join(lines) + "\n", pd.DataFrame(metrics)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/datasets/p_d5_ds004080.yaml")
    ap.add_argument("--subjects", default="", help="逗号分隔；默认 = 配置里的 subjects_gate")
    ap.add_argument("--procs", type=int, default=0)
    a = ap.parse_args()
    cfg = yaml.safe_load(open(CODE / a.config, encoding="utf-8"))
    subs = [s for s in a.subjects.split(",") if s] or cfg["subjects_gate"]
    root = os.path.join(os.environ["PRJ_DATA"], cfg["raw_dir"])
    out_dir = os.path.join(os.environ["PRJ_DATA"], cfg["labels_dir"])
    d = runs.new_run_dir(Path(os.environ["PRJ_OUT"]), EXP_ID)
    runs.write_snapshot(d, {**cfg, "_args": vars(a), "_subjects": subs})
    log = runs.Log(d)
    files = [f for s in subs for f in io_d5.find_runs(root, s)]
    log(f"{EXP_ID}: {len(subs)} 名患者，{len(files)} 个 run；root={root}")
    procs = a.procs or cfg.get("procs", 8)
    summs, labs, sats = [], [], []
    with ProcessPoolExecutor(max_workers=min(procs, max(1, len(files)))) as ex:
        futs = {ex.submit(process_run, f, cfg, root, out_dir): f for f in files}
        for fu in as_completed(futs):
            f = futs[fu]
            try:
                s, lab, sat = fu.result()
                summs.append(s); labs.append(lab); sats.append(sat)
                log(f"OK  {s['run_id']}  sfreq={s['sfreq']:g}  ch={s['n_good_ch']}  pairs={s['n_pairs_used']}/{s['n_pairs_all']}"
                    f"  N1={s['n1_rate']:.3f}  {s['seconds']} s")
            except Exception as e:  # 逐 run 容错（S2R 约定）
                summs.append(dict(run_id=os.path.basename(f), error=repr(e)))
                log(f"ERR {os.path.basename(f)}: {e!r}\n{traceback.format_exc()}")
    runs_df = pd.DataFrame(summs).sort_values("run_id")
    runs_df.to_csv(d / "runs.tsv", sep="\t", index=False)
    lab = pd.concat(labs, ignore_index=True) if labs else pd.DataFrame()
    sat = pd.concat(sats, ignore_index=True) if sats else pd.DataFrame()
    for s, g in lab.groupby("subject"):
        g.to_parquet(Path(out_dir) / f"{s}_labels.parquet", index=False)
    for s, g in (sat.groupby("subject") if len(sat) else []):
        g.to_parquet(Path(out_dir) / f"{s}_stim_saturation.parquet", index=False)
    n_ok = int(runs_df.get("error", pd.Series([np.nan] * len(runs_df))).isna().sum())
    if len(lab):
        rep, met = report(runs_df, lab, cfg, sat)
        (d / "report.md").write_text(rep, encoding="utf-8")
        met.to_csv(d / "metrics.csv", index=False)
        log(rep)
    log(f"SUMMARY exp={EXP_ID} ok={n_ok}/{len(files)} pairs={int(runs_df.get('n_pairs_used', pd.Series([0])).fillna(0).sum())} "
        f"eval={len(lab)}")
    if n_ok == len(files) and len(files) > 0:
        runs.mark_done(d)


if __name__ == "__main__":
    main()
