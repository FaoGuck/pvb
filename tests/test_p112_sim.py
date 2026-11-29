"""P112（scripts/p112_d4_targets.py、pvb/targets/mep_d4.py）的模拟数据检查（临时目录，不碰项目的 data / out）。

合成一名被试、一个会话：P111 格式的 h5（EEG 64 导 1 000 Hz、EMG 两导 5 000 Hz、脉冲 20 kHz 样本号）。
  - spTMS run 01–04（100 % rMT），奇数 run 刺激左 M1（目标 EMG Right）、偶数 run 右 M1（目标 EMG Left）；每 run 60 个脉冲、间隔 5 s
  - 两导 EMG 都有 TMS 伪迹（0–2 ms 大尖峰）+ 指数拖尾（A ≈ −150 µV、τ ≈ 12 ms）+ 白噪声；目标导联另加已知幅度的双相 MEP（28 / 34 ms）
  - run-04 的 MEP 很小（两侧比 < 2）→ 应按奇偶规律补判为右 M1
  - rest run：Oz 是平的（标准差 ≈ 0）→ 应判为坏导并插值
检查：
  1. fit_tail 单元测试：纯“常数 + 指数”被完全拟合掉；叠加 MEP 后，校正后的峰峰值接近 MEP 真值
  2. 端到端：验证通过（非目标导联校正后 ÷ 噪声 ≈ 1，不校正时远大于 1）；Oz 判为坏导；run-04 侧补判为 R-M1；
     主 MEP 与真值的 Spearman > 0.95、中位比值在 0.9–1.1；不校正（S1）的比值明显偏大；目标表写出；SUMMARY 行
  3. 验证不通过时不写目标表（把拖尾的 τ 改到拟合网格覆盖不了的形状：正弦慢波）
运行：python tests/test_p112_sim.py（约 1–2 分钟）
"""
from __future__ import annotations

import glob
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
from pvb.targets import mep_d4  # noqa: E402

CH = ("Fp1 Fpz Fp2 AF7 AF3 AFz AF4 AF8 F7 F5 F3 F1 Fz F2 F4 F6 F8 FT7 FC5 FC3 FC1 FCz FC2 FC4 FC6 FT8 T7 C5 C3 C1 Cz C2 C4 C6 T8 "
      "TP9 TP7 CP5 CP3 CP1 CPz CP2 CP4 CP6 TP8 TP10 P7 P5 P3 P1 Pz P2 P4 P6 P8 PO7 PO3 POz PO4 PO8 O1 Oz O2 Iz").split()
SUB, SES = "sub-SIM01", "async4ms"
FIN, FE, FM = 20000, 1000, 5000


def mep_wave(t_ms, amp, lat=28.0):
    """双相 MEP：负峰在 lat、正峰在 lat + 6 ms；峰峰值 ≈ amp。"""
    return amp * 0.5 * (-np.exp(-0.5 * ((t_ms - lat) / 1.5) ** 2) + np.exp(-0.5 * ((t_ms - lat - 6) / 2.0) ** 2))


def tail(t_ms, A, tau, kind="exp"):
    y = np.zeros_like(t_ms)
    m = t_ms >= 0
    if kind == "exp":
        y[m] = A * np.exp(-t_ms[m] / tau)
    else:                                                   # 验证应失败的形状：拟合网格表达不了的慢正弦
        y[m] = 60 * np.sin(2 * np.pi * t_ms[m] / 45.0)
    y[(t_ms >= 0) & (t_ms < 2)] += 3000                     # 脉冲伪迹
    return y


def write_run(path: Path, n_pulse: int, rng, task: str, ti: int | None, amps=None, kind="exp", flat=None):
    dur = 3.5 + 5.0 * n_pulse
    n_e, n_m = int(dur * FE), int(dur * FM)
    eeg = rng.normal(0, 8, (len(CH), n_e)).astype(np.float32)
    if flat:
        eeg[CH.index(flat)] = 0.0
    emg = rng.normal(0, 3, (2, n_m))
    pulses = (np.arange(n_pulse) * 5.0 + 3.5) * FIN
    pulses = pulses.astype(np.int64)
    t_full = np.arange(n_m) / FM * 1000
    truth = []
    for k, pk in enumerate(pulses):
        c = int(pk / FIN * FM)
        sl = slice(c - int(0.01 * FM), c + int(0.2 * FM))
        tt = t_full[sl] - t_full[c]
        for ch in (0, 1):                                   # kind = "sine" 只加在非目标导联（目标导联仍是指数拖尾）→ 验证应失败
            emg[ch, sl] += tail(tt, rng.uniform(-200, -100), rng.uniform(8, 16), kind if (ti is None or ch != ti) else "exp")
        if ti is not None:
            a = amps[k]
            emg[ti, sl] += mep_wave(tt, a)
            truth.append(a)
    import h5py
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        f.create_dataset("eeg", data=eeg)
        f.create_dataset("aux", data=np.zeros((3, n_e), np.float32))
        f.create_dataset("emg", data=emg.astype(np.float32))
        f.create_dataset("pulse_sample_20k", data=pulses if task == "spTMS" else np.zeros(0, np.int64))
        f.create_dataset("cut_bounds_20k", data=np.array([0, int(dur * FIN)]))
        f.attrs.update(dict(eeg_ch=json.dumps(CH), aux_ch=json.dumps(["ECG", "VEOG", "HEOG"]), emg_ch=json.dumps(["EMG Right", "EMG Left"]),
                            sfreq_eeg=FE, sfreq_aux=FE, sfreq_emg=FM, sfreq_in=FIN, unit="uV"))
    return np.array(truth)


def make(data: Path, kind="exp", seed=0):
    rng = np.random.default_rng(seed)
    cont = data / "derived/d4/cont" / SUB / f"ses-{SES}"
    truth = {}
    write_run(cont / f"{SUB}_ses-{SES}_task-rest_run-01.h5", 0, rng, "rest", None, flat="Oz")
    for run in (1, 2, 3, 4):
        ti = 0 if run % 2 == 1 else 1
        amps = np.exp(rng.normal(np.log(80), 0.5, 60)) if run != 4 else np.full(60, 8.0)   # ≈ D4 100 % rMT（P110 中位 93 µV）
        truth[run] = write_run(cont / f"{SUB}_ses-{SES}_task-spTMS_run-{run:02d}.h5", 60, rng, "spTMS", ti, amps, kind)
    return truth


def test_fit_tail():
    t = np.arange(-400, 400) / FM * 1000
    cfg = yaml.safe_load(open(CODE / "configs/datasets/p_d4_ds004024.yaml", encoding="utf-8"))["p112"]
    ea = cfg["emg_artifact"]
    y = 7 - 150 * np.exp(-(t - 5) / 12.0)
    f, tau = mep_d4.fit_tail(y[None], t, ea["fit_ms"], ea["t0_ms"], [12.0, 5.0, np.inf])
    win = (t >= 15) & (t <= 55)
    assert np.allclose(f[0, win], y[win], atol=1e-6) and tau[0] == 12.0
    rng = np.random.default_rng(0)
    amp = 40.0                                              # 弱 MEP：拖尾造成的偏差主要在这里（03 第 3.2 节）
    Y = -150 * np.exp(-(t - 5) / 12.0)[None] + mep_wave(t, amp)[None] + rng.normal(0, 2, (20, len(t)))
    f, _ = mep_d4.fit_tail(Y, t, ea["fit_ms"], ea["t0_ms"], ea["tau_ms"])
    corr = mep_d4.ptp(Y - f, t, cfg["mep_window_ms"])
    raw = mep_d4.ptp(Y, t, cfg["mep_window_ms"])
    true = mep_d4.ptp(mep_wave(t, amp)[None], t, cfg["mep_window_ms"])[0]
    print(f"  弱 MEP 真值 {true:.1f} µV：校正后 {np.median(corr):.1f}、不校正 {np.median(raw):.1f}")
    assert abs(np.median(corr) / true - 1) < 0.15 and np.median(raw) / true > 1.5, (np.median(corr), np.median(raw), true)


def run(data, out):
    env = {**os.environ, "PRJ_CODE": str(CODE), "PRJ_DATA": str(data), "PRJ_OUT": str(out), "PRJ_GIT": "simtest", "PRJ_RUN_ID": "sim",
           "MKL_NUM_THREADS": "1"}
    r = subprocess.run([sys.executable, "-X", "utf8", "scripts/p112_d4_targets.py", "--procs", "1"], cwd=CODE, env=env,
                       capture_output=True, text=True, encoding="utf-8")
    print(r.stdout[-3500:]); print(r.stderr[-2500:])
    assert r.returncode == 0
    return open(glob.glob(str(out / "runs/P112_d4_targets/*/log.txt"))[0], encoding="utf-8").read()


def test_e2e(tmp: Path):
    data, out = tmp / "ok/data", tmp / "ok/out"
    truth = make(data)
    log = run(data, out)
    assert "validation=PASS" in log, log[-500:]
    d = Path(glob.glob(str(out / "runs/P112_d4_targets/*/report.md"))[0]).parent
    S = pd.read_csv(d / "sessions.tsv", sep="\t")
    assert "OZ" in S.bads.iloc[0].upper(), S
    R = pd.read_csv(d / "runs.tsv", sep="\t").sort_values("run")
    assert R.side.tolist() == ["L-M1", "R-M1", "L-M1", "R-M1"], R
    assert bool(R.side_filled.iloc[3]) and not R.side_filled.iloc[:3].any(), R
    V = pd.read_csv(d / "validation.tsv", sep="\t")
    assert V.ratio_corr.max() < 1.5 and V.ratio_raw.min() > 2, V
    T = pd.read_parquet(data / "t1/d4/targets" / f"{SUB}_trials.parquet")
    from scipy.stats import spearmanr
    for run_no in (1, 2, 3):
        g = T[T.run == f"{SES}_{run_no:02d}"].sort_values("trial")
        t_ms = np.arange(-400, 400) / FM * 1000
        true_pp = np.array([mep_d4.ptp(mep_wave(t_ms, a)[None], t_ms, (15, 55))[0] for a in truth[run_no]])
        rho = spearmanr(g.mep_uv, true_pp)[0]
        ratio = np.median(g.mep_uv / true_pp)
        true_2040 = np.array([mep_d4.ptp(mep_wave(t_ms, a)[None], t_ms, (20, 40))[0] for a in truth[run_no]])
        ratio_s1 = np.median(g.mep_uv_S1 / true_2040)          # 不校正、20–40
        ratio_s2 = np.median(g.mep_uv_S2 / true_2040)          # 校正、20–40：与 S1 同窗口，差别只来自拖尾
        weak = true_2040 < np.median(true_2040)                # 弱的一半：拖尾偏差主要在这里
        w1, w2 = np.median(g.mep_uv_S1[weak] / true_2040[weak]), np.median(g.mep_uv_S2[weak] / true_2040[weak])
        print(f"  run-{run_no:02d}: Spearman {rho:.3f}  主 MEP / 真值 {ratio:.3f}  20–40 ms：S1 不校正 {ratio_s1:.3f} vs S2 校正 {ratio_s2:.3f}"
              f"（弱的一半 {w1:.3f} vs {w2:.3f}）")
        # 主 MEP 含白噪声峰峰值带来的约 +5–10 % 偏差（与拖尾无关，不校正时也有）
        assert rho > 0.95 and 0.9 < ratio < 1.15 and ratio_s1 > ratio_s2 + 0.03 and w1 > w2 + 0.05
    for c in ["mep_log", "mep_resid", "y_bin", "keep_W3", "keep_W3_S1", "keep_W3_S2", "rej_eeg", "rej_guard"]:
        assert c in T, c
    assert T.keep_W3.mean() > 0.7, T.keep_W3.mean()
    assert "G0_T1_2=FAIL" in log                     # 只有 1 名被试，不可能 ≥ 10 人
    print("e2e OK：", log.splitlines()[-1])


def test_validation_fail(tmp: Path):
    data, out = tmp / "bad/data", tmp / "bad/out"
    make(data, kind="sine", seed=1)
    log = run(data, out)
    assert "validation=FAIL" in log and "G0_T1_2=NA" in log and "frac=nan" not in log, log[-500:]   # 要走“比值超标”这条路径
    assert not (data / "t1/d4/targets").exists() or not list((data / "t1/d4/targets").glob("*.parquet"))
    print("validation-fail OK：不写目标表")


def main():
    test_fit_tail(); print("OK test_fit_tail")
    tmp = Path(tempfile.mkdtemp(prefix="pvb_p112_"))
    test_e2e(tmp)
    test_validation_fail(tmp)
    print("ALL OK", tmp)


if __name__ == "__main__":
    main()
