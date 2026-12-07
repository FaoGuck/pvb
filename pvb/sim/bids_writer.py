"""P213 路径 E：把虚拟患者写成 ds004080 式 BIDS（docs/13 第 3.1 节），之后原样跑 P202 → P204 → P212 提取 → P212 评估。

沿用真实 run 的 sidecar：events.tsv（刺激时刻、刺激对、电流原样）、channels.tsv（通道类型 / 状态原样）、electrodes.tsv；
信号换成模拟的连续记录（2048 Hz，BrainVision float32 MULTIPLEXED）：
  网络里的通道 = 测得信号（−gain · b · x + 测量噪声，脉冲在真实事件时刻注入）；不在网络里的通道（非 ECoG、无坐标）= 独立白噪声
  （spont_uv µV）——它们不进任何评估
所有 run 都写成 2048 Hz（原来 512 Hz 的 run 也一样；事件按秒计，不受影响）。连续模拟按块推进、按块写盘，不在内存里留整段。
"""
from __future__ import annotations

import json
import os
import shutil

import numpy as np
import pandas as pd

from pvb.sim.network import SF, Network
from pvb.t2 import io_d5


def run_pulses(net: Network, events: pd.DataFrame, rng) -> dict:
    """真实事件 → {样本号: 注入向量 (n,)}。刺激对按 io_d5.pair_name 合并极性；每次刺激的效能抖动对数正态（sd = η）。"""
    st = events[events["trial_type"] == "electrical_stimulation"]
    out: dict = {}
    for on, site in zip(st["onset"].astype(float), st["electrical_stimulation_site"]):
        pair = io_d5.pair_name(site)
        es = io_d5.pair_electrodes(pair)
        if not all(e in net.ci for e in es) or pair not in net.s_pair:
            continue
        eff = float(np.exp(rng.normal(0.0, net.eta) - 0.5 * net.eta ** 2))
        v = np.zeros(len(net.names), np.float32)
        for e in es:
            v[net.ci[e]] += net.injection(pair, eff)
        out[int(round(on * SF))] = out.get(int(round(on * SF)), 0) + v
    return out


def trial_mask(onsets_s, n_tot: int, win=(-2.0, 0.6)) -> np.ndarray:
    """每次刺激的试验窗 [onset + win[0], onset + win[1]) → 布尔 (n_tot,)。"""
    m = np.zeros(n_tot, bool)
    lo, hi = int(round(win[0] * SF)), int(round(win[1] * SF))
    for on in onsets_s:
        p = int(round(float(on) * SF))
        m[max(p + lo, 0): max(min(p + hi, n_tot), 0)] = True
    return m


def write_run(net: Network, src_ieeg_dir: str, stem: str, dst_ieeg_dir: str, rng, spont_uv: float,
              chunk_s: float = 10.0, burn_s: float = 0.3, trial_win=(-2.0, 0.6)) -> dict:
    """stem = "<sub>_<ses>_task-SPESclin_run-XXXXXX"。返回 dict(n_samples, n_pulses, frac_trial)。

    测量噪声随时间变（12-07 修）：每次刺激的试验窗 trial_win（默认 [−2, +0.6) s = 路径 F 的试验长度，覆盖 P202 的基线 SD 窗
    [−2, −0.1] 和 N1 搜索窗 9–500 ms）用刺激试验的 net.sigma_m，其余样本用观测段的 net.sigma_m_obs。
    注意：真实刺激间隔约 5 s，P204 观测段 = [+2 s, 下一脉冲 − 10 ms]，其后约 2 s 落在下一次刺激的试验窗里 → 路径 E 的观测段
    噪声是两档混合，比路径 F 的观测段干净（真实时序里两者本来就是同一批样本，无法分开）。
    """
    os.makedirs(dst_ieeg_dir, exist_ok=True)
    src, dst = os.path.join(src_ieeg_dir, stem), os.path.join(dst_ieeg_dir, stem)
    info = json.load(open(src + "_ieeg.json", encoding="utf-8"))
    ch = pd.read_csv(src + "_channels.tsv", sep="\t")
    ev = pd.read_csv(src + "_events.tsv", sep="\t")
    names = ch["name"].astype(str).tolist()
    up = [n.upper() for n in names]
    dur = float(info.get("RecordingDuration", ev["onset"].astype(float).max() + 5.0))
    n_tot = int(np.ceil(dur * SF))
    pulses = run_pulses(net, ev, rng)
    on_all = ev.loc[ev["trial_type"] == "electrical_stimulation", "onset"].astype(float)
    low = trial_mask(on_all, n_tot, trial_win)                # 全部刺激事件（含不在网络里的刺激对）
    rows = np.array([net.ci.get(u, -1) for u in up])
    inn = rows >= 0
    n = len(net.names)
    X = np.zeros((n, 1), np.float32)
    for _ in range(int(burn_s * SF)):
        X = net._step(X, rng)
    L = int(chunk_s * SF)
    with open(dst + "_ieeg.eeg", "wb") as f:
        for a in range(0, n_tot, L):
            m = min(L, n_tot - a)
            buf = np.empty((m, n), np.float32)
            for t in range(m):
                v = pulses.get(a + t)
                if v is not None:
                    X = X + v[:, None]
                buf[t] = X[:, 0]
                X = net._step(X, rng)
            y = net.measure(buf.T, rng, noise=False)          # (n, m) µV，未加噪声（容积传导已在里面）
            sd = np.where(low[a:a + m], net.sigma_m, net.sigma_m_obs).astype(np.float32)
            y = y + sd[None, :] * rng.standard_normal(y.shape, dtype=np.float32)
            out = np.empty((len(names), m), np.float32)
            out[inn] = y[rows[inn]]
            out[~inn] = np.float32(spont_uv) * rng.standard_normal((int((~inn).sum()), m), dtype=np.float32)
            out.T.astype("<f4").tofile(f)                      # MULTIPLEXED：样本优先
    base = os.path.basename(dst)
    with open(dst + "_ieeg.vhdr", "w", encoding="utf-8") as f:
        f.write("Brain Vision Data Exchange Header File Version 1.0\n\n[Common Infos]\nCodepage=UTF-8\n"
                f"DataFile={base}_ieeg.eeg\nMarkerFile={base}_ieeg.vmrk\nDataFormat=BINARY\nDataOrientation=MULTIPLEXED\n"
                f"NumberOfChannels={len(names)}\nSamplingInterval={1e6 / SF}\n\n[Binary Infos]\nBinaryFormat=IEEE_FLOAT_32\n\n"
                "[Channel Infos]\n" + "".join(f"Ch{i + 1}={nm},,1,µV\n" for i, nm in enumerate(names)))
    with open(dst + "_ieeg.vmrk", "w", encoding="utf-8") as f:
        f.write("Brain Vision Data Exchange Marker File, Version 1.0\n\n[Common Infos]\nCodepage=UTF-8\n"
                f"DataFile={base}_ieeg.eeg\n\n[Marker Infos]\nMk1=New Segment,,1,1,0\n")
    info2 = {**info, "SamplingFrequency": SF, "RecordingDuration": n_tot / SF}
    json.dump(info2, open(dst + "_ieeg.json", "w", encoding="utf-8"), ensure_ascii=False)
    ch2 = ch.copy()
    if "sampling_frequency" in ch2:
        ch2["sampling_frequency"] = SF
    ch2.to_csv(dst + "_channels.tsv", sep="\t", index=False)
    ev2 = ev.copy()
    if "sample_start" in ev2:
        ev2["sample_start"] = (ev2["onset"].astype(float) * SF).round().astype(np.int64) + 1
    ev2.to_csv(dst + "_events.tsv", sep="\t", index=False)
    return dict(n_samples=n_tot, n_pulses=len(pulses), frac_trial=float(low.mean()))


def copy_session_files(src_ieeg_dir: str, dst_ieeg_dir: str, sub: str):
    """electrodes.tsv / coordsystem 等 run 无关的 sidecar 原样复制。"""
    os.makedirs(dst_ieeg_dir, exist_ok=True)
    for fn in os.listdir(src_ieeg_dir):
        if fn.startswith(sub) and ("_electrodes." in fn or "_coordsystem." in fn):
            shutil.copy2(os.path.join(src_ieeg_dir, fn), os.path.join(dst_ieeg_dir, fn))
