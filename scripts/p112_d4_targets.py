#!/usr/bin/env python
"""P112：D4（ds004024）的 MEP 目标与质控 → G0-T1 ② 定论（🔒 2026-11-29 锁定：docs/00 第 14 节；docs/07_P112设计草案.md v1.0）。

输入：P111 的连续派生 $PRJ_DATA/derived/d4/cont/<sub>/<ses>/<run>.h5（EMG 5 000 Hz、EEG 1 000 Hz、脉冲 20 kHz 样本号）
每名被试（按被试并行）：
  1. 每个会话：第一个 rest run 判坏导（D1 的 S3 规则，pvb/targets/mep_d4.bads_from_rest）→ 插值 + 平均参考矩阵；坏导 > 20 % → 该会话剔除
  2. 每个 spTMS run：取 −80 → +80 ms 的两导 EMG；按 20–40 ms 峰峰值判刺激侧（= P111），两侧比 < 2 的按同会话奇偶规律补判（resolve_sides）
  3. 逐试验：拖尾拟合并减去 → 主 MEP（15–55 ms）与 S1 / S2；预激活、噪声、非目标导联（验证用）；
     W3 clean EEG（= D1：60 Hz 陷波、1–45 Hz、250 Hz、插值后平均参考）逐导联峰峰值；guard（窗口起点距上一个脉冲 ≥ 0.9 s）
  4. 目标：mep_log / mep_resid / y_bin（block = run，与 D1 同一定义），MAD 剔除；keep_W3（主）、keep_W3_S1 / _S2
**先验证、后写目标**（锁定）：每个 run 非目标导联“校正后窗口峰峰值中位数 ÷ 脉冲前同长窗口噪声中位数”≤ 1.5 的 run ≥ 90 % → 通过才写
目标表；不通过只写验证报告（validation.tsv、report.md），不输出任何目标统计。
G0-T1 ②（00 第 8 节）：100 % rMT 下每人取 keep_W3 多的一侧，≥ 200 的被试 ≥ 10 人 → PASS。

用法：PRJ_STEP = scripts/p112_d4_targets.py   PRJ_ARGS = --procs 13
输出：$PRJ_DATA/t1/d4/targets/<sub>_trials.parquet（验证通过时）
      $PRJ_OUT/runs/P112_d4_targets/<时间>_<git7>/  validation.tsv、runs.tsv、sessions.tsv、counts.tsv、report.md、DONE
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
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
from pvb.preprocess import badchan, epoch as ep_mod  # noqa: E402
from pvb.probing import runs  # noqa: E402
from pvb.targets import mep_d4  # noqa: E402

EXP_ID = "P112_d4_targets"
NAME_RE = re.compile(r"(sub-[^_]+)_ses-([^_]+)_task-([^_]+)_run-(\d+)\.h5$")
SIDE = {0: "L-M1", 1: "R-M1"}                     # 目标 EMG Right（下标 0）← 左 M1


def read_h5(path: str) -> dict:
    import h5py
    with h5py.File(path, "r") as f:
        a = dict(f.attrs)
        return dict(eeg=f["eeg"][:], emg=f["emg"][:], pulses=f["pulse_sample_20k"][:], eeg_ch=json.loads(a["eeg_ch"]),
                    fe=int(a["sfreq_eeg"]), fm=int(a["sfreq_emg"]), fin=int(a["sfreq_in"]))


def session_spatial(rest_path: str | None, cfg: dict, use_names: list[str]) -> dict:
    p = cfg["p112"]["bad_channels"]
    if rest_path is None:
        return dict(bads=[], bad_frac=0.0, note="没有 rest run，不判坏导", spatial=ep_mod.spatial_matrix(len(use_names), None, True))
    r = read_h5(rest_path)
    idx = [r["eeg_ch"].index(c) for c in use_names]
    bads, _ = mep_d4.bads_from_rest(r["eeg"][idx], r["fe"], use_names, p["flat_uv"], p["robust_z"])
    interp = badchan.interp_matrix(use_names, bads) if bads else None
    return dict(bads=bads, bad_frac=len(bads) / len(use_names), note=os.path.basename(rest_path),
                spatial=ep_mod.spatial_matrix(len(use_names), interp, True))


def eeg_w3(eeg: np.ndarray, pulses: np.ndarray, fin: int, fe: int, e: dict, spatial: np.ndarray, chunk: int = 20):
    """与 P111 / P110 相同的 W3 clean 窗口（脉冲前 3.01 → 0.01 s），返回 (试验 × 导联 峰峰值, 窗口起点样本)。"""
    sos = ep_mod.clean_filters(fe, e["clean"]["notch_hz"], e["clean"]["notch_q"], e["clean"]["band_hz"], e["clean"]["filter_order"])
    q = fin // fe
    nw, off = int(round(e["window_s"] * fe)), int(round(e["end_offset_s"] * fe))
    out = np.full((len(pulses), eeg.shape[0]), np.nan, np.float32)
    starts = (pulses // q).astype(np.int64) - off - nw
    ok = np.where(starts >= 0)[0]
    for i in range(0, len(ok), chunk):
        k = ok[i:i + chunk]
        W = np.stack([eeg[:, s:s + nw] for s in starts[k]]).astype(np.float64)
        c = ep_mod.clean_window(W, fe, int(e["clean"]["sfreq"]), sos, spatial)
        out[k] = c.max(axis=-1) - c.min(axis=-1)
    return out, starts


def process_subject(sub: str, cfg: dict, cont: Path) -> dict:
    t0 = time.time()
    p112, p110 = cfg["p112"], cfg["p110"]
    qc = p112["qc"]
    files = sorted(glob.glob(str(cont / sub / "*" / "*.h5")))
    meta = []
    for f in files:
        m = NAME_RE.search(os.path.basename(f))
        if m:
            meta.append(dict(path=f, subject=m.group(1), session=m.group(2), task=m.group(3), run=int(m.group(4))))
    meta = pd.DataFrame(meta)
    if meta.empty or not (meta.task == "spTMS").any():
        raise ValueError(f"{sub}: 没有 spTMS 的派生文件")
    sess_rows, run_rows, segs = [], [], {}
    spatial = {}
    for ses, g in meta.groupby("session"):
        sp = g[g.task == "spTMS"].sort_values("run")
        if sp.empty:
            continue
        first = read_h5(sp.path.iloc[0])
        use = [c for c in first["eeg_ch"] if c not in cfg["eeg"]["drop_channels"]]
        rest = g[g.task == "rest"].sort_values("run")
        S = session_spatial(rest.path.iloc[0] if len(rest) else None, cfg, use)
        spatial[ses] = (use, S)
        sess_rows.append(dict(subject=sub, session=ses, rest_used=S["note"], n_bads=len(S["bads"]), bads=",".join(S["bads"]),
                              bad_frac=round(S["bad_frac"], 3), rej_session=S["bad_frac"] > qc["max_bad_frac"]))
        for r in sp.itertuples():
            h = first if r.path == sp.path.iloc[0] else read_h5(r.path)
            fm, fin = h["fm"], h["fin"]
            lo, hi = int(-0.08 * fm), int(0.08 * fm)
            t_ms = np.arange(lo, hi) / fm * 1000
            seg = np.full((len(h["pulses"]), 2, hi - lo), np.nan)
            for k, pk in enumerate(h["pulses"]):
                c = int(round(pk / fin * fm))
                if c + lo >= 0 and c + hi <= h["emg"].shape[1]:
                    seg[k] = h["emg"][:, c + lo: c + hi]
            ti, ratio = mep_d4.run_side(seg, t_ms)
            idx = [h["eeg_ch"].index(c) for c in use]
            w3, starts = eeg_w3(h["eeg"][idx], h["pulses"], fin, h["fe"], p110["epoch"], S["spatial"])
            prev = np.concatenate([[-np.inf], h["pulses"][:-1] / fin])
            win_start_s = (h["pulses"] / fin) - p110["epoch"]["end_offset_s"] - p110["epoch"]["window_s"]
            guard_ok = (starts >= 0) & (win_start_s - prev >= qc["guard_s"])
            judge = np.array([c.upper() not in {x.upper() for x in qc["eeg_ignore_channels"]} for c in use])
            over = w3[:, judge] > qc["eeg_ptp_max_uv"]
            segs[(ses, r.run)] = dict(seg=seg, t_ms=t_ms, n=len(h["pulses"]), guard_ok=guard_ok,
                                      rej_eeg=over.any(axis=1) | ~np.isfinite(w3[:, judge]).all(axis=1),
                                      n_ch_over=over.sum(axis=1), ptp_max_judged=np.nanmax(w3[:, judge], axis=1))
            run_rows.append(dict(subject=sub, session=ses, run=r.run, intensity=cfg["intensity_rmt"].get(f"{r.run:02d}"),
                                 n_pulse=len(h["pulses"]), ti_emg=ti, side_ratio=ratio))
    R = pd.DataFrame(run_rows)
    R["ti"] = mep_d4.resolve_sides(R, p112["side_min_ratio"])
    R["side"] = R.ti.map(lambda x: SIDE.get(int(x), "unknown"))
    R["side_filled"] = (R.side_ratio < p112["side_min_ratio"]) & (R.ti >= 0)
    rej_sess = {s["session"]: s["rej_session"] for s in sess_rows}
    T = []
    for r in R.itertuples():
        d = segs[(r.session, r.run)]
        ti = int(r.ti) if r.ti >= 0 else int(r.ti_emg)            # 侧不明的 run 也算指标（只用于报告），但不可用
        m = mep_d4.trial_measures(d["seg"], d["t_ms"], p112, ti)
        m.insert(0, "trial", np.arange(1, d["n"] + 1))
        m.insert(0, "subject", sub)
        m["session"], m["run"], m["intensity"], m["side"] = r.session, r.run, r.intensity, r.side
        m["target"] = ["EMG Right", "EMG Left"][ti]
        m["guard_ok"], m["rej_eeg"] = d["guard_ok"], d["rej_eeg"]
        m["n_ch_over"], m["ptp_max_judged"] = d["n_ch_over"], d["ptp_max_judged"]
        m["rej_session"] = rej_sess.get(r.session, False)
        T.append(m)
    T = pd.concat(T, ignore_index=True)
    T["valid"] = np.isfinite(T[["mep_uv", "mep_uv_S1", "mep_uv_S2", "pre_pp_uv"]]).all(axis=1)
    T["run"] = T["session"].astype(str) + "_" + T["run"].astype(int).map("{:02d}".format)   # block = 会话内的 run
    T = mep_d4.side_targets(T, qc)
    T["rej_invalid"] = ~T.valid
    T["rej_side_unknown"] = T.side == "unknown"
    T["rej_preact"] = T.valid & (T.pre_pp_uv > qc["pre_pp_max_uv"])
    T["rej_guard"] = ~T.guard_ok.astype(bool)
    base = T[["rej_invalid", "rej_side_unknown", "rej_session", "rej_guard", "rej_preact", "rej_eeg"]].any(axis=1)
    for sfx in ["", "_S1", "_S2"]:
        T[f"keep_W3{sfx}"] = ~(base | T[f"rej_mep_mad{sfx}"])
    T["present"] = T.mep_uv >= p112["presence_uv"]
    # 验证（非目标导联；只用侧已知的 run）
    V = (T[T.side != "unknown"].groupby(["subject", "run"])
         .agg(other_corr_med=("other_corr_uv", "median"), other_raw_med=("other_raw_uv", "median"),
              other_noise_med=("other_noise_uv", "median"), tau_med=("tau_ms", "median")).reset_index())
    V["ratio_corr"] = V.other_corr_med / V.other_noise_med
    V["ratio_raw"] = V.other_raw_med / V.other_noise_med
    R["run"] = R["session"].astype(str) + "_" + R["run"].astype(int).map("{:02d}".format)
    return dict(trials=T, runs=R, sessions=pd.DataFrame(sess_rows), validation=V, seconds=round(time.time() - t0, 1))


def counts_table(T: pd.DataFrame, main_int: list) -> pd.DataFrame:
    rows = []
    for (sub, side), g in T[T.side != "unknown"].groupby(["subject", "side"]):
        gm = g[g.intensity.isin(main_int)]
        rows.append(dict(subject=sub, side=side, n_trials_main=len(gm), keep_main=int(gm.keep_W3.sum()),
                         keep_main_S1=int(gm.keep_W3_S1.sum()), keep_main_S2=int(gm.keep_W3_S2.sum()),
                         keep_all_int=int(g.keep_W3.sum()), presence_main=float(gm.loc[gm.keep_W3, "present"].mean()) if gm.keep_W3.any() else np.nan,
                         n_runs_main=gm.run.nunique()))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/datasets/p_d4_ds004024.yaml")
    ap.add_argument("--subjects", default="", help="逗号分隔；空 = cont 目录下全部")
    ap.add_argument("--procs", type=int, default=13)
    a = ap.parse_args()
    cfg = yaml.safe_load(open(CODE / a.config, encoding="utf-8"))
    p112 = cfg["p112"]
    data = Path(os.environ["PRJ_DATA"])
    cont = data / cfg["p111"]["out_dir"]
    subs = [s for s in a.subjects.split(",") if s] or sorted(p.name for p in cont.glob("sub-*") if p.is_dir())
    d = runs.new_run_dir(Path(os.environ["PRJ_OUT"]), EXP_ID)
    runs.write_snapshot(d, {**cfg, "_args": vars(a), "_subjects": subs})
    log = runs.Log(d)
    log(f"{EXP_ID}: {len(subs)} 名被试；h5 {len(glob.glob(str(cont / '*' / '*' / '*.h5')))} 个")
    res, fails = {}, {}
    with ProcessPoolExecutor(max_workers=max(1, min(a.procs, len(subs)))) as ex:
        futs = {ex.submit(process_subject, s, cfg, cont): s for s in subs}
        for fu in as_completed(futs):
            s = futs[fu]
            try:                                         # 逐被试容错
                res[s] = fu.result()
                r = res[s]
                log(f"OK  {s}  run {len(r['runs'])}（侧不明 {int((r['runs'].side == 'unknown').sum())}、补判 {int(r['runs'].side_filled.sum())}）"
                    f"  会话坏导 {r['sessions'].n_bads.tolist()}  {r['seconds']} s")
            except Exception as e:  # noqa: BLE001
                fails[s] = repr(e)[:300]
                log(f"FAIL {s} {e!r}\n{traceback.format_exc()}")
    if not res:
        log(f"SUMMARY exp={EXP_ID} subjects=0/{len(subs)} validation=NA G0_T1_2=NA"); return
    V = pd.concat([r["validation"] for r in res.values()], ignore_index=True)
    Rn = pd.concat([r["runs"] for r in res.values()], ignore_index=True)
    Se = pd.concat([r["sessions"] for r in res.values()], ignore_index=True)
    V.to_csv(d / "validation.tsv", sep="\t", index=False)
    Rn.to_csv(d / "runs.tsv", sep="\t", index=False)
    Se.to_csv(d / "sessions.tsv", sep="\t", index=False)
    vp = p112["validation"]
    frac = float((V.ratio_corr <= vp["max_ratio"]).mean())
    v_ok = frac >= vp["min_frac_runs"]
    rep = [f"# {EXP_ID}", "", f"- 被试 {len(res)} / {len(subs)}" + (f"；失败 {fails}" if fails else ""),
           f"- spTMS run {len(Rn)}；刺激侧不明 {int((Rn.side == 'unknown').sum())}、按奇偶补判 {int(Rn.side_filled.sum())}",
           f"- 会话 {len(Se)}；有坏导的会话 {int((Se.n_bads > 0).sum())}；坏导 > {p112['qc']['max_bad_frac']:.0%} 被剔除的会话 {int(Se.rej_session.sum())}",
           "", "## 1. 伪迹校正的验证（非目标导联，不看目标；先于一切目标统计）", "",
           f"- 每个 run：校正后窗口峰峰值中位数 ÷ 脉冲前同长窗口噪声中位数；≤ {vp['max_ratio']} 的 run 占 **{frac:.1%}**"
           f"（判据 ≥ {vp['min_frac_runs']:.0%}）→ **{'通过' if v_ok else '不通过'}**",
           f"- 对照（不校正）：同一比值 ≤ {vp['max_ratio']} 的 run 占 {(V.ratio_raw <= vp['max_ratio']).mean():.1%}；"
           f"比值中位数 校正后 {V.ratio_corr.median():.2f}、不校正 {V.ratio_raw.median():.2f}；选中的 τ 中位数 {V.tau_med.median():.1f} ms"]
    g0 = "NA"
    if not v_ok:
        rep += ["", "**验证不通过：按锁定规则不写目标表、不报告任何目标统计；回到 docs/07 第 2 节改方法。**"]
    else:
        T = pd.concat([r["trials"] for r in res.values()], ignore_index=True)
        out = data / "t1" / "d4" / "targets"
        out.mkdir(parents=True, exist_ok=True)
        for s, g in T.groupby("subject"):
            g.to_parquet(out / f"{s}_trials.parquet", index=False)
        C = counts_table(T, p112["intensity_main"])
        C.to_csv(d / "counts.tsv", sep="\t", index=False)
        best = C.sort_values("keep_main", ascending=False).groupby("subject").head(1).sort_values("subject")
        thr, need = cfg["p110"]["g0_t1_2"]["min_trials"], cfg["p110"]["g0_t1_2"]["min_subjects"]
        n_ok = int((best.keep_main >= thr).sum())
        g0 = "PASS" if n_ok >= need else "FAIL"
        reasons = {c: int(T[c].sum()) for c in ["rej_invalid", "rej_side_unknown", "rej_session", "rej_guard", "rej_preact", "rej_eeg", "rej_mep_mad"]}
        rep += ["", "## 2. 每人每侧可用试验（keep_W3；主 = 100 % rMT）", "", C.round(3).to_string(index=False), "",
                "## 3. G0-T1 ②（00 第 8 节：每人取可用多的一侧，≥ 200 的被试 ≥ 10 人）", "",
                best[["subject", "side", "keep_main", "keep_main_S1", "keep_main_S2", "presence_main"]].round(3).to_string(index=False), "",
                f"- **≥ {thr} 的被试 {n_ok} / {len(best)} → G0-T1 ②：{g0}**",
                f"- 敏感性：S1（不校正 20–40）{int((best.keep_main_S1 >= thr).sum())} 人、S2（校正 20–40）{int((best.keep_main_S2 >= thr).sum())} 人；"
                f"加 110 % rMT：{int((C.groupby('subject').keep_all_int.max() >= thr).sum())} 人",
                f"- 出现率（≥ {p112['presence_uv']} µV，主 MEP，可用试验）< {p112['presence_sensitivity_min']} 的被试（敏感性分析去掉）："
                f"{best[best.presence_main < p112['presence_sensitivity_min']].subject.tolist()}",
                f"- 剔除原因（全部试验、可重叠）：{reasons}"]
    (d / "report.md").write_text("\n".join(rep) + "\n", encoding="utf-8")
    log("\n".join(rep))
    log(f"SUMMARY exp={EXP_ID} subjects={len(res)}/{len(subs)} validation={'PASS' if v_ok else 'FAIL'} frac={frac:.3f} G0_T1_2={g0}")
    if not fails:
        runs.mark_done(d)


if __name__ == "__main__":
    main()
