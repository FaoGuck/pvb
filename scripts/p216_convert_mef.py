#!/usr/bin/env python
"""P216：Mayo 单脉冲 iEEG（MEF3）→ 与 D5（ds004080）同结构的 BIDS / BrainVision（2026-12-09，docs/17）。

为什么转换：D5 的整条 T2 流程（P202 → P206）只通过 pvb/t2/io_d5.py 读 BrainVision；转成同样的格式后，
后面的脚本一行不改，模型环境也不用装 MEF 读取库。转换是无损的：原采样率，float32，单位 µV
（BrainVision 头里通道单位留空 = µV，与 D5 的文件相同）。

输入（容器里）：$PRJ_DATA/raw/<源数据集>/sub-<源被试>/ses-ieeg01/ieeg/…（ds004696、ds004457、ds004977、ds004774）
输出：$PRJ_DATA/<--out-raw>/sub-<新名>/ses-ieeg01/ieeg/sub-<新名>_ses-ieeg01_task-ccep_run-<run>_{ieeg.vhdr,ieeg.eeg,ieeg.vmrk,
      ieeg.json,channels.tsv,events.tsv}、sub-<新名>_ses-ieeg01_electrodes.tsv（+ coordsystem.json）
      $PRJ_OUT/runs/P216_convert/<运行>/runs.tsv（每个 run 一行：采样率、通道、时长、单位换算、NaN、置 0 屏蔽段）
规则（00 第 14 节 2026-12-09 锁定）：
- 只转 task-ccep 的 run；去重后的被试名单见 SUBJECTS（电极坐标逐个比对过，docs/17）
- MAYO04 没有电极坐标 → 不转
- 全部通道同时恰为 0 且连续 ≥ 1 s 的段 = “置 0 屏蔽”（CARLA README）→ 整个 run 不写出，记入 runs.tsv
- events.tsv 原样复制（含 status 列；P202 只用 status = good 的刺激做 N1 平均，P204 仍把全部脉冲当边界）
MEF 读取：pymef（容器里 pip 安装）。读出的值按通道的 units_conversion_factor 换成 µV（若 pymef 已换算则因子为 1，见日志）。
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

CODE = Path(os.environ.get("PRJ_CODE", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(CODE))
from pvb.probing import runs  # noqa: E402

EXP_ID = "P216_convert"
# (源数据集, 源被试, 新被试名)；去重依据 docs/17 第 2 节
SUBJECTS = ([("ds004696", f"0{i}", f"HAP0{i}") for i in range(1, 9)]
            + [("ds004457", "3", "VTC03"), ("ds004457", "5", "VTC05")]
            + [("ds004977", s, f"CAR0{s}") for s in ("1", "3", "4")]
            + [("ds004774", f"MAYO0{i}", f"MAYO0{i}") for i in (1, 2, 3, 5)])
CHUNK_S = 60.0          # 按 60 s 一块读写，不把整个 run 放进内存
ZERO_MIN_S = 1.0        # 置 0 屏蔽段的最短长度


def mef_open(path: str):
    from pymef.mef_session import MefSession
    for pw in (None, ""):
        try:
            return MefSession(path, pw)
        except Exception:
            continue
    raise RuntimeError(f"打不开 MEF：{path}")


def convert_run(src_events: str, dst_dir: str, new_sub: str, smoke_s: float = 0.0) -> dict:
    t0 = time.time()
    base = src_events[: -len("_events.tsv")]
    name = os.path.basename(base)
    run_tag = name[name.index("_ses-"):]                       # _ses-ieeg01_task-ccep_run-01
    dst_base = os.path.join(dst_dir, f"sub-{new_sub}{run_tag}")
    info = json.load(open(base + "_ieeg.json", encoding="utf-8"))
    sf = float(info["SamplingFrequency"])
    ch = pd.read_csv(base + "_channels.tsv", sep="\t")
    ms = mef_open(base + "_ieeg.mefd")
    binfo = {d["name"]: d for d in ms.read_ts_channel_basic_info()}
    names = [n for n in ch["name"].astype(str) if n in binfo]
    missing = [n for n in ch["name"].astype(str) if n not in binfo]
    fs_mef = {float(np.asarray(binfo[n]["fsamp"]).ravel()[0]) for n in names}
    nsamp = int(min(int(np.asarray(binfo[n]["nsamp"]).ravel()[0]) for n in names))
    ufact = {n: float(np.asarray(binfo[n].get("ufact", [1.0])).ravel()[0]) for n in names}
    udesc = {str(np.asarray(binfo[n].get("unit", [""])).ravel()[0]) for n in names}
    if smoke_s:
        nsamp = min(nsamp, int(smoke_s * sf))
    rec = dict(src=base, new_sub=new_sub, run=run_tag, sfreq_json=sf, sfreq_mef=sorted(fs_mef), n_ch=len(names),
               missing_in_mef=len(missing), nsamp=nsamp, dur_s=nsamp / sf, ufact=sorted(set(ufact.values())), unit=sorted(udesc))
    step = int(CHUNK_S * sf)
    zero_run, zero_max, n_nan, dtype0 = 0, 0, 0, None
    p1, p99 = [], []
    tmp = dst_base + "_ieeg.eeg.part"
    with open(tmp, "wb") as f:
        for s0 in range(0, nsamp, step):
            s1 = min(nsamp, s0 + step)
            data = ms.read_ts_channels_sample(names, [[s0, s1]] * len(names))
            if dtype0 is None:
                dtype0 = str(np.asarray(data[0]).dtype)
            blk = np.empty((s1 - s0, len(names)), dtype=np.float32)
            for j, n in enumerate(names):
                x = np.asarray(data[j], dtype=np.float64)[: s1 - s0] * ufact[n]
                if len(x) < s1 - s0:
                    x = np.concatenate([x, np.full(s1 - s0 - len(x), np.nan)])
                blk[:, j] = x
            nan = np.isnan(blk)
            n_nan += int(nan.sum())
            blk[nan] = 0.0
            allz = (blk == 0).all(axis=1)
            nz = np.flatnonzero(~allz)                       # 跨块累计“全部通道为 0”的最长连续长度
            if len(nz) == 0:
                zero_run += len(allz)
                zero_max = max(zero_max, zero_run)
            else:
                gaps = np.diff(nz) - 1
                zero_max = max(zero_max, zero_run + int(nz[0]), int(gaps.max()) if len(gaps) else 0)
                zero_run = len(allz) - 1 - int(nz[-1])
                zero_max = max(zero_max, zero_run)
            q = np.percentile(np.abs(blk[:: max(1, len(blk) // 2000)]), [1, 99], axis=0)
            p1.append(np.median(q[0])); p99.append(np.median(q[1]))
            f.write(blk.tobytes(order="C"))                  # 多路复用：逐样本、逐通道
    rec.update(dtype_mef=dtype0, n_nan=n_nan, zero_max_s=zero_max / sf, absmed_p1_uv=float(np.median(p1)),
               absmed_p99_uv=float(np.median(p99)))
    if zero_max >= ZERO_MIN_S * sf:
        os.remove(tmp)
        rec.update(status="excluded_zero_censored", seconds=round(time.time() - t0, 1))
        return rec
    os.replace(tmp, dst_base + "_ieeg.eeg")
    fn = os.path.basename(dst_base)
    with open(dst_base + "_ieeg.vhdr", "w", encoding="utf-8") as f:
        f.write("Brain Vision Data Exchange Header File Version 1.0\n; P216: converted from MEF3 by scripts/p216_convert_mef.py\n\n"
                "[Common Infos]\nCodepage=UTF-8\n"
                f"DataFile={fn}_ieeg.eeg\nMarkerFile={fn}_ieeg.vmrk\nDataFormat=BINARY\nDataOrientation=MULTIPLEXED\n"
                f"NumberOfChannels={len(names)}\nSamplingInterval={1e6 / sf:.6f}\n\n[Binary Infos]\nBinaryFormat=IEEE_FLOAT_32\n\n"
                "[Channel Infos]\n" + "".join(f"Ch{i + 1}={n},,1\n" for i, n in enumerate(names)))
    with open(dst_base + "_ieeg.vmrk", "w", encoding="utf-8") as f:
        f.write(f"Brain Vision Data Exchange Marker File, Version 1.0\n\n[Common Infos]\nCodepage=UTF-8\nDataFile={fn}_ieeg.eeg\n\n"
                "[Marker Infos]\nMk1=New Segment,,1,1,0\n")
    info["RecordingDuration"] = nsamp / sf
    json.dump(info, open(dst_base + "_ieeg.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    ch[ch["name"].astype(str).isin(names)].to_csv(dst_base + "_channels.tsv", sep="\t", index=False)
    shutil.copy(base + "_events.tsv", dst_base + "_events.tsv")
    rec.update(status="ok", seconds=round(time.time() - t0, 1))
    return rec


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-raw", default="raw/p216_mayo", help="相对 $PRJ_DATA")
    ap.add_argument("--subjects", default="", help="逗号分隔的新被试名；默认全部")
    ap.add_argument("--smoke-s", type=float, default=0.0, help=">0 时每个 run 只转前这么多秒（冒烟）")
    ap.add_argument("--procs", type=int, default=8)
    a = ap.parse_args()
    data = Path(os.environ["PRJ_DATA"])
    d = runs.new_run_dir(Path(os.environ["PRJ_OUT"]), EXP_ID)
    runs.write_snapshot(d, {"_args": vars(a), "subjects": SUBJECTS})
    log = runs.Log(d)
    want = {s for s in a.subjects.split(",") if s}
    jobs = []
    for ds, src, new in SUBJECTS:
        if want and new not in want:
            continue
        sdir = data / "raw" / ds / f"sub-{src}" / "ses-ieeg01" / "ieeg"
        ddir = data / a.out_raw / f"sub-{new}" / "ses-ieeg01" / "ieeg"
        ddir.mkdir(parents=True, exist_ok=True)
        for f in sorted(sdir.glob(f"sub-{src}_ses-ieeg01_*electrodes.tsv")) + sorted(sdir.glob(f"sub-{src}_ses-ieeg01_*coordsystem.json")):
            shutil.copy(f, ddir / f.name.replace(f"sub-{src}_", f"sub-{new}_", 1))
        evs = sorted(sdir.glob(f"sub-{src}_ses-ieeg01_task-ccep_run-*_events.tsv"))
        if not evs:
            log(f"WARN {ds} sub-{src}：没有 task-ccep 的 run")
        jobs += [(str(e), str(ddir), new) for e in evs]
    log(f"{EXP_ID}: {len(jobs)} 个 run → {data / a.out_raw}；smoke_s={a.smoke_s}")
    recs = []
    with ProcessPoolExecutor(max_workers=max(1, min(a.procs, len(jobs)))) as ex:
        futs = {ex.submit(convert_run, *j, a.smoke_s): j for j in jobs}
        for fu in as_completed(futs):
            j = futs[fu]
            try:
                r = fu.result()
                log(f"{r['status']:>24}  sub-{r['new_sub']}{r['run']}  sf={r['sfreq_json']:g}/{r['sfreq_mef']}  ch={r['n_ch']} "
                    f"(MEF 缺 {r['missing_in_mef']})  {r['dur_s'] / 60:.1f} min  dtype={r['dtype_mef']} ufact={r['ufact']} unit={r['unit']}  "
                    f"|x| 中位 p1/p99={r['absmed_p1_uv']:.2f}/{r['absmed_p99_uv']:.1f}  NaN={r['n_nan']}  全 0 最长 {r['zero_max_s']:.2f} s  "
                    f"{r['seconds']} s")
            except Exception as e:  # 逐 run 容错
                r = dict(src=j[0], new_sub=j[2], status="error", error=repr(e))
                log(f"ERR {j[0]}: {e!r}\n{traceback.format_exc()}")
            recs.append(r)
    df = pd.DataFrame(recs).sort_values(["new_sub", "run"] if "run" in pd.DataFrame(recs) else ["new_sub"])
    df.to_csv(d / "runs.tsv", sep="\t", index=False)
    n = df["status"].value_counts().to_dict()
    log(f"SUMMARY exp={EXP_ID} runs={len(df)} " + " ".join(f"{k}={v}" for k, v in sorted(n.items())))
    if n.get("error", 0) == 0 and len(df):
        runs.mark_done(d)


if __name__ == "__main__":
    main()
