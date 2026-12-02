#!/usr/bin/env python
"""P113：D4（ds004024）的刺激前切片（= D1 的 S3）+ 给 S8 用的试验表（= D1 的 S5 qc 表，内容来自 P112）。

参数：切片全部沿用 configs/datasets/d1_ds002094.yaml 的 epoch（窗口 W4 W3 W2 W1 W05、截止于脉冲前 10 ms、clean = 60 Hz 陷波 +
1–45 Hz + 250 Hz + 坏导插值 + 平均参考、guard 0.9 s）；D4 不得不改的几处在 p_d4_ds004024.yaml 的 p113（2026-12-02）：
  - 每人一侧（100 % rMT 下 keep_W3 多的一侧）、只用 100 % rMT 的 run；block = run（用法 b）
  - 输入 = P111 的连续派生（EEG 1 000 Hz，按脉冲分段抗混叠，降采样滤波不跨脉冲）→ master = 窗口内只去均值（D1：5 kHz 原始 → 窗口内降采样）
  - 坏导按会话（= P112：同一会话第一个 rest run，D1 的规则）；clean 用插值 + 平均参考（与 P112 的 W3 质控完全相同的矩阵），
    master 也插值（D1 没有坏导，S7 要求 master 无坏导）
  - 导联名写成大写（= D1）；刺激侧运动区写进 h5（左 M1 → C3 邻域，右 M1 → C4 邻域），S6 / S7 读它
防泄漏：每个试验只读 [脉冲 − 10 ms − 4 s, 脉冲 − 10 ms)，之后的处理只用这一段（pvb/preprocess/epoch.py，自检照跑）；
  P111 的降采样按“脉冲前 2 ms”分段，不跨过脉冲（tests/test_d4_derive_leakage.py）
核对（写进报告）：本次 clean_W3 的峰峰值与 P112 的 ptp_max_judged 逐试验比较（同一矩阵、同一窗口，应只差 float32 舍入）
用法：PRJ_STEP = scripts/p113_d4_epoch.py   PRJ_ARGS = --procs 13
输入：$PRJ_DATA/derived/d4/cont/（P111）、$PRJ_DATA/t1/d4/targets/（P112）
输出：$PRJ_DATA/interim/d4/epochs_pre/sub-XXX_{pre.h5,trials.parquet}（格式同 D1 的 S3）
      $PRJ_DATA/interim/d4/qc/sub-XXX_qc.parquet（S8 读：aligned_idx、block、keep_W3、keep_W3_Sval、mep_resid、mep_raw_uv、emg_valid …）
      $PRJ_OUT/runs/P113_d4_epoch/<时间>_<git7>/  subjects.tsv、report.md、DONE
"""
from __future__ import annotations

import argparse
import glob
import importlib.util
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

EXP_ID = "P113_d4_epoch"
NAME_RE = re.compile(r"(sub-[^_]+)_ses-([^_]+)_task-([^_]+)_run-(\d+)\.h5$")


def _p112():
    """复用 P112 的 read_h5 / session_spatial（同一份代码 → 同一组坏导、同一个空间矩阵）。"""
    spec = importlib.util.spec_from_file_location("p112", CODE / "scripts" / "p112_d4_targets.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def choose_side(T: pd.DataFrame, intens: list) -> tuple[str, dict]:
    g = T[T.intensity.isin(intens) & (T.side != "unknown")]
    k = g.groupby("side").keep_W3.sum().astype(int).to_dict()
    return max(k, key=lambda s: (k[s], s)), k


def process_subject(sub: str, cfg: dict, d1cfg: dict, cont: Path, tdir: Path, out_ep: Path, out_qc: Path) -> dict:
    import h5py

    t0 = time.time()
    P = _p112()
    p = cfg["p113"]
    ep = d1cfg["epoch"]
    T = pd.read_parquet(tdir / f"{sub}_trials.parquet")
    side, kside = choose_side(T, p["intensity"])
    Tm = T[(T.side == side) & T.intensity.isin(p["intensity"])].copy()
    Tm = Tm.sort_values(["run", "trial"]).reset_index(drop=True)
    run_labels = sorted(Tm.run.unique())
    files = {}
    for f in glob.glob(str(cont / sub / "*" / "*.h5")):
        m = NAME_RE.search(os.path.basename(f))
        if m:
            files[(m.group(2), m.group(3), int(m.group(4)))] = f
    motor = p["motor_area"][side]
    up = (lambda c: c.upper()) if p["upper_channel_names"] else (lambda c: c)

    parts, spatial_cache, sess_bads = [], {}, {}
    use_ref = None
    for b, rl in enumerate(run_labels):
        ses, rn = rl.rsplit("_", 1)
        h = P.read_h5(files[(ses, "spTMS", int(rn))])
        use = [c for c in h["eeg_ch"] if c not in cfg["eeg"]["drop_channels"]]
        if use_ref is None:
            use_ref = use
        elif use != use_ref:
            raise ValueError(f"{sub} {rl}: 导联与第一个 run 不一致")
        if ses not in spatial_cache:
            rests = sorted(k for k in files if k[0] == ses and k[1] == "rest")
            S = P.session_spatial(files[rests[0]] if rests else None, cfg, use)
            interp = badchan.interp_matrix(use, S["bads"]) if (S["bads"] and p["master_interpolate_bads"]) else None
            spatial_cache[ses] = (S, interp)
            sess_bads[ses] = S["bads"]
        S, interp = spatial_cache[ses]
        idx = [h["eeg_ch"].index(c) for c in use]
        eeg = h["eeg"][idx]
        q = h["fin"] // h["fe"]
        pulses = (h["pulses"] // q).astype(np.int64)            # 与 P112 的 eeg_w3 相同的换算
        g = Tm[Tm.run == rl]
        if len(g) != len(pulses) or not np.array_equal(g.trial.to_numpy(), np.arange(1, len(pulses) + 1)):
            raise ValueError(f"{sub} {rl}: 脉冲数 {len(pulses)} 与 P112 试验表 {len(g)} 对不上")
        res = ep_mod.epoch_recording(lambda s, e, eeg=eeg: eeg[:, s:e], eeg.shape[1], pulses, int(h["fe"]), ep,
                                     S["spatial"], len(use))
        if interp is not None:
            res["master"] = np.einsum("ij,njt->nit", interp, res["master"].astype(np.float64)).astype(np.float32)
        res["block"] = np.full(len(pulses), b, np.int64)
        parts.append(res)

    cat = {k: np.concatenate([x[k] for x in parts]) for k in parts[0]}
    n = len(Tm)
    ok_read = cat["ok_read"]
    # 核对：clean_W3 判定导联的峰峰值最大值 vs P112（同一窗口、同一空间矩阵）
    judge = np.array([c.upper() not in {x.upper() for x in cfg["p112"]["qc"]["eeg_ignore_channels"]} for c in use_ref])
    cw3 = cat["clean_W3"][:, judge]
    ptp = np.nanmax(cw3.max(axis=-1) - cw3.min(axis=-1), axis=1)
    both = ok_read & np.isfinite(Tm.ptp_max_judged.to_numpy())
    diff = np.abs(ptp[both] - Tm.ptp_max_judged.to_numpy()[both])
    thr = cfg["p112"]["qc"]["eeg_ptp_max_uv"]
    flip = int(((ptp[both] > thr) != (Tm.ptp_max_judged.to_numpy()[both] > thr)).sum())

    sval = set(cfg["s_val"]["exclude_runs"].get(sub, []))
    keep = Tm.keep_W3.to_numpy(bool) & ok_read
    Q = pd.DataFrame({
        "subject": sub, "aligned_idx": np.arange(n), "eeg_idx": np.arange(n), "block": cat["block"],
        "run": Tm.run, "session": Tm.session, "trial": Tm.trial, "side": side, "intensity": Tm.intensity,
        "ok_read": ok_read, "keep_W3_p112": Tm.keep_W3.to_numpy(bool), "keep_W3": keep,
        "keep_W3_Sval": keep & ~Tm.run.isin(sval).to_numpy(),
        "keep_W3_S1": Tm.keep_W3_S1.to_numpy(bool) & ok_read, "keep_W3_S2": Tm.keep_W3_S2.to_numpy(bool) & ok_read,
        "mep_resid": Tm.mep_resid, "mep_resid_S1": Tm.mep_resid_S1, "mep_resid_S2": Tm.mep_resid_S2, "mep_log": Tm.mep_log,
        "mep_raw_uv": Tm[p["mep_raw_column"]], "emg_valid": Tm.valid.to_numpy(bool), "present": Tm.present,
        "ptp_max_judged_p112": Tm.ptp_max_judged, "ptp_max_judged_p113": ptp,
    })
    for w in ep["windows_s"]:
        Q[f"guard_ok_{ep_mod.wname(w)}"] = cat[f"guard_ok_{ep_mod.wname(w)}"]
    ai_h5 = np.where(ok_read, np.arange(n), -1)                  # 读不出 W4 的试验不进 S6 / S7（它们 keep 也是 False）

    out_ep.mkdir(parents=True, exist_ok=True)
    out_qc.mkdir(parents=True, exist_ok=True)
    h5p = out_ep / f"{sub}_pre.h5"
    with h5py.File(h5p, "w") as f:
        f.create_dataset("master", data=cat["master"])
        for w in ep["windows_s"]:
            f.create_dataset(f"clean_{ep_mod.wname(w)}", data=cat[f"clean_{ep_mod.wname(w)}"])
        f.create_dataset("eeg_idx", data=np.arange(n))
        f.create_dataset("aligned_idx", data=ai_h5)
        f.create_dataset("block", data=cat["block"])
        all_bads = sorted({up(c) for v in sess_bads.values() for c in v})
        f.attrs.update({
            "subject": sub, "ch_names": json.dumps([up(c) for c in use_ref]), "bads": json.dumps(all_bads),
            "bads_by_session": json.dumps({k: [up(c) for c in v] for k, v in sess_bads.items()}),
            "master_interpolated": bool(p["master_interpolate_bads"]),
            "stim_side": side, "laplacian": json.dumps({"center": up(motor["center"]), "neighbors": [up(c) for c in motor["neighbors"]]}),
            "motor_neighborhood": json.dumps([up(motor["center"])] + [up(c) for c in motor["neighbors"]]),
            "master_sfreq": ep["master_sfreq"], "master_window_s": ep["master_window_s"],
            "clean_sfreq": ep["clean"]["sfreq"], "end_offset_s": ep["end_offset_s"],
            "windows_s": json.dumps(ep["windows_s"]), "units": "uV",
            "master_note": "P111 continuous 1000 Hz (per-pulse-segment anti-alias) -> window demean only; original reference "
                           "(right mastoid); bads interpolated per session",
            "clean_note": "per-window demean, reflect-pad, notch 60 + bandpass 1-45 (sosfiltfilt), resample 250, "
                          "spline-interpolate bads (rest-based, per session = P112), average reference",
            "run_id": os.environ.get("PRJ_RUN_ID", "local"), "git": os.environ.get("PRJ_GIT", "?"),
            "recordings": json.dumps(run_labels),
        })
    tr = Q[["subject", "eeg_idx", "aligned_idx", "block", "run", "session", "trial", "ok_read"]
           + [c for c in Q.columns if c.startswith("guard_ok_")]].copy()
    tr["aligned_idx"] = ai_h5
    tr.to_parquet(out_ep / f"{sub}_trials.parquet", index=False)
    Q.to_parquet(out_qc / f"{sub}_qc.parquet", index=False)
    return dict(subject=sub, side=side, keep_L=kside.get("L-M1", 0), keep_R=kside.get("R-M1", 0), n_runs=len(run_labels),
                n_trials=n, n_ok_read=int(ok_read.sum()), keep_W3_p112=int(Tm.keep_W3.sum()), keep_W3=int(keep.sum()),
                keep_W3_Sval=int(Q.keep_W3_Sval.sum()), n_sval_runs=len(sval & set(run_labels)),
                bads=";".join(f"{k}:{','.join(v) or '-'}" for k, v in sess_bads.items()),
                ptp_maxdiff_uv=float(diff.max()) if len(diff) else np.nan, rej_eeg_flips=flip,
                laplacian=motor["center"], h5_mb=round(h5p.stat().st_size / 1e6, 1), seconds=round(time.time() - t0, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/datasets/p_d4_ds004024.yaml")
    ap.add_argument("--subjects", default="", help="逗号分隔，如 sub-CON001；空 = 目标表里全部")
    ap.add_argument("--procs", type=int, default=13)
    a = ap.parse_args()
    cfg = yaml.safe_load(open(CODE / a.config, encoding="utf-8"))
    d1cfg = yaml.safe_load(open(CODE / "configs" / "datasets" / "d1_ds002094.yaml", encoding="utf-8"))
    data = Path(os.environ["PRJ_DATA"])
    cont, tdir = data / cfg["p113"]["epoch_from"], data / "t1" / "d4" / "targets"
    out_ep, out_qc = data / "interim" / "d4" / "epochs_pre", data / "interim" / "d4" / "qc"
    subs = [s for s in a.subjects.split(",") if s] or sorted(p.name.replace("_trials.parquet", "") for p in tdir.glob("sub-*_trials.parquet"))
    d = runs.new_run_dir(Path(os.environ["PRJ_OUT"]), EXP_ID)
    runs.write_snapshot(d, {"p113": cfg["p113"], "s_val": cfg["s_val"], "epoch_d1": d1cfg["epoch"], "_args": vars(a), "_subjects": subs})
    log = runs.Log(d)
    ok, msg = ep_mod.leakage_selftest()
    log(f"{EXP_ID}: {len(subs)} 名被试；防泄漏自检 {msg}")
    if not ok:
        log(f"SUMMARY exp={EXP_ID} subjects=0/{len(subs)} leakage=FAIL"); sys.exit(3)
    res, fails = [], {}
    with ProcessPoolExecutor(max_workers=max(1, min(a.procs, len(subs)))) as ex:
        futs = {ex.submit(process_subject, s, cfg, d1cfg, cont, tdir, out_ep, out_qc): s for s in subs}
        for fu in as_completed(futs):
            s = futs[fu]
            try:
                r = fu.result()
                res.append(r)
                log(f"OK  {s} {r['side']} run {r['n_runs']} 试验 {r['n_trials']} keep {r['keep_W3']}（S_val {r['keep_W3_Sval']}）"
                    f" 峰峰值与 P112 最大差 {r['ptp_maxdiff_uv']:.2e} µV、150 µV 判定翻转 {r['rej_eeg_flips']}  {r['seconds']} s")
            except Exception as e:  # noqa: BLE001
                fails[s] = repr(e)[:300]
                log(f"FAIL {s} {e!r}\n{traceback.format_exc()}")
    S = pd.DataFrame(res).sort_values("subject") if res else pd.DataFrame()
    mk = cfg["p113"]["min_keep"]
    if len(S):
        S["main_set"] = S.keep_W3 >= mk
        S.to_csv(d / "subjects.tsv", sep="\t", index=False)
    rep = [f"# {EXP_ID}", "", f"- 被试 {len(res)} / {len(subs)}" + (f"；失败 {fails}" if fails else ""), f"- 防泄漏自检：{msg}"]
    if len(S):
        rep += [f"- 主分析被试（选中侧 keep_W3 ≥ {mk}）：**{int(S.main_set.sum())}** 人；不足的：{S.loc[~S.main_set, 'subject'].tolist()}",
                f"- 核对：clean_W3 峰峰值与 P112 最大差 **{S.ptp_maxdiff_uv.max():.2e} µV**，150 µV 判定翻转 **{int(S.rej_eeg_flips.sum())}** 次"
                f"（应为 0）；读不出 W4 而从 keep 去掉的试验 {int((S.keep_W3_p112 - S.keep_W3).sum())} 个",
                f"- h5 合计 {S.h5_mb.sum() / 1024:.1f} GB", "", S.to_string(index=False)]
    (d / "report.md").write_text("\n".join(rep) + "\n", encoding="utf-8")
    log("\n".join(rep))
    flips = int(S.rej_eeg_flips.sum()) if len(S) else -1
    log(f"SUMMARY exp={EXP_ID} subjects={len(res)}/{len(subs)} main_set={int(S.main_set.sum()) if len(S) else 0} "
        f"ptp_maxdiff={S.ptp_maxdiff_uv.max() if len(S) else float('nan'):.2e} flips={flips} leakage=PASS")
    if not fails:
        runs.mark_done(d)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
