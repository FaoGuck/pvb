"""P213 模拟器的单元测试（docs/13 第 7 节）。不读真实数据：用 3 × 4 的小网格虚拟几何。

1. h = 0、无测量噪声、长自发活动：测得信号的线性响应 R(τ) = C(τ) C(0)⁻¹ 与真值 B e^{Aτ} B⁻¹ 的非对角元相关 > 0.95
2. 门控：自发活动中 |x| > θ 的样本比例 < 1 %；脉冲后被刺激节点超过 θ 的比例 > 90 %
3. 可复现：固定种子两次运行（标签 + 观测累加量）逐位相同；并跑通 sim_labels → sim_observation → evaluate 整条路径
用法：PRJ_CODE=… python tests/test_p213.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.linalg import expm
from scipy.signal import resample_poly

CODE = Path(os.environ.get("PRJ_CODE", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(CODE)); sys.path.insert(0, str(CODE / "scripts"))
from pvb.sim import patient as pt  # noqa: E402
from pvb.sim.network import SF, Network  # noqa: E402
from pvb.t2 import linresp as lr  # noqa: E402

PRM = dict(tau_ms=[10, 20], lam_mm=10.0, kappa_d=40.0, rho=0.2, link_sd=1.0, s_scale=3.0, radius_frac=0.8, theta_sd=5.0,
           sigma=1.0, spont_uv=60.0, U_sd=150.0, stim_sd=0.25, recv_sd=0.3, eta=0.15, sigma_m=0.0, lam_v_mm=5.0)


def grid_geo(nx=4, ny=3, step=10.0):
    names = [f"G{i:02d}" for i in range(nx * ny)]
    xyz = np.array([[step * (i % nx), step * (i // nx), 0.0] for i in range(nx * ny)])
    return names, xyz


def test_linear_response():
    names, xyz = grid_geo()
    net = Network(names, xyz, [], PRM, h=0.0, seed=1, cond=dict(sigma_m=0.0))
    rng = np.random.default_rng(0)
    ys = net.spontaneous([int(120 * SF)] * 8, rng)                # 8 × 120 s（“长静息”；8 × 30 s 时估计噪声使相关只有 0.93）
    lag = lr.lag_samples(512.0)
    S0, S, n = 0, 0, 0
    for y in ys:
        x = resample_poly(y.astype(np.float64), 1, 4, axis=1)
        x = x - x.mean(axis=1, keepdims=True)
        s0, s = lr.segment_lagcov(x, lag)
        S0, S, n = S0 + s0, S + s, n + x.shape[1]
    C0 = S0 / n
    B = np.diag(net.b)
    off = ~np.eye(len(names), dtype=bool)
    rs = []
    for l, ms in enumerate(lr.LAGS_MS):
        R = (S[l] / n) @ np.linalg.inv(C0)
        T = B @ expm(net.A * ms / 1000.0) @ np.linalg.inv(B)
        rs.append(np.corrcoef(R[off], T[off])[0, 1])
    print("  R(τ) 与真值的相关（10/20/30/50 ms）：", np.round(rs, 3))
    assert min(rs[:3]) > 0.95, rs


def test_gate():
    names, xyz = grid_geo()
    pairs = ["G00-G01", "G05-G06", "G10-G11"]
    net = Network(names, xyz, pairs, PRM, h=0.5, seed=2, cond=dict(sigma_m=0.0))
    rng = np.random.default_rng(1)
    x = net.run(4, int(20 * SF), rng, int(0.3 * SF))               # (n, 4, T) 自发
    frac = float((np.abs(x) > net.theta[:, None, None]).mean())
    print(f"  自发活动超过门控阈值的样本比例 {frac:.2e}")
    assert frac < 0.01
    P = np.zeros((len(names), 30))
    eff = np.exp(rng.normal(0, net.eta, 30) - 0.5 * net.eta ** 2)
    stim = []
    for j in range(30):
        p = pairs[j % 3]
        for e in p.split("-"):
            P[net.ci[e], j] += net.injection(p, eff[j]); stim.append((net.ci[e], j))
    y = net.run(30, 3, rng, int(0.3 * SF), pulse=P, pulse_at=1)
    passed = np.mean([abs(y[i, j, 1]) > net.theta[i] for i, j in stim])
    print(f"  脉冲后被刺激节点超过阈值的比例 {passed:.3f}")
    assert passed > 0.9


def fake_patient():
    names, xyz = grid_geo()
    el = pd.DataFrame(xyz, columns=["x", "y", "z"], index=pd.Index(names, name="NAME"))
    pairs = ["G00-G01", "G02-G03", "G04-G05", "G06-G07", "G08-G09", "G10-G11"]
    rows = []
    for p in pairs:
        mid = el.loc[p.split("-")][["x", "y", "z"]].to_numpy(float).mean(axis=0)
        for c in names:
            if c not in p.split("-"):
                rows.append(("run-1", "sub-SIM", p, c, 10, float(np.linalg.norm(el.loc[c].to_numpy(float) - mid)), 8.0))
    lab = pd.DataFrame(rows, columns=["run_id", "subject", "stim_pair", "channel", "n_trials", "dist_mm", "current_ma"])
    seg = []
    t = 0
    for k in range(60):                                   # 每个刺激对 10 段 × 2.99 s
        p = pairs[k // 10]
        nxt = pairs[(k + 1) // 10] if k + 1 < 60 else ""
        seg.append((k, 0, t, t + int(2.99 * SF), p, nxt, 2.99, "run-1"))
        t += int(5 * SF)
    seg = pd.DataFrame(seg, columns=["pulse_idx", "chunk", "start", "stop", "owner_pair", "next_pair", "length_s", "run_id"])
    return dict(sub="sub-SIM", lab=lab, el=el, runs=[dict(run_id="run-1", seg=seg, chans=names)], names=names, xyz=xyz)


def test_reproducible_and_pipeline():
    cfg = yaml.safe_load(open(CODE / "configs/datasets/p_d5_ds004080.yaml", encoding="utf-8"))
    geo = fake_patient()
    out = []
    for _ in range(2):
        net = pt.make_network(geo, PRM, 0.0, seed=3, cond=dict(sigma_m=5.0))
        lab = pt.sim_labels(net, geo, cfg, np.random.default_rng([3, 1]))
        accs, lags = pt.sim_observation(net, geo, cfg["observation"], "real", np.random.default_rng([3, 2]))
        out.append((lab, accs, lags))
    (l1, a1, g1), (l2, a2, g2) = out
    pd.testing.assert_frame_equal(l1, l2)
    for x, y in zip(a1 + g1, a2 + g2):
        for k in x:
            np.testing.assert_array_equal(np.asarray(x[k]), np.asarray(y[k]))
    print(f"  两次运行逐位相同；标签 {len(l1)} 行，N1 出现率 {l1.n1_detected.mean():.3f}，观测累加量 {len(a1)} 批")
    # 整条路径（小样本：放宽单位数门槛，只看能否跑通、数值有限）
    cfg2 = {**cfg, "amplitude": {**cfg["amplitude"], "min_units": 5}, "folds": {**cfg["folds"], "min_nonempty_folds": 2}}
    info, rows = pt.evaluate(net, geo, l1, cfg2, pt.SETS_ALL, accs=a1, lags=g1, shares=False)
    print("  evaluate：", info.get("note") or "OK", {r["feature_set"]: round(r["value"], 3) for r in rows if r["metric"] == pt.MAIN})
    assert rows, info


def test_bids_writer_noise_windows():
    """路径 E（12-07 修）：试验窗 [−2, +0.6) s 内噪声 = σ_m（刺激试验），窗外 = σ_obs（观测段）。信号置零只看噪声。"""
    import json
    import tempfile
    from pvb.sim import bids_writer as bw
    names, xyz = grid_geo()
    net = Network(names, xyz, ["G00-G01"], {**PRM, "sigma_m": 10.0}, h=0.0, seed=4, cond=dict(sigma_m=300.0))
    net.gain = 0.0
    with tempfile.TemporaryDirectory() as td:
        src, dst = os.path.join(td, "src"), os.path.join(td, "dst")
        os.makedirs(src)
        stem = "sub-x_ses-1_task-SPESclin_run-000001"
        json.dump({"SamplingFrequency": 2048, "RecordingDuration": 20.0}, open(os.path.join(src, stem + "_ieeg.json"), "w"))
        pd.DataFrame({"name": names + ["EKG"], "type": ["ECOG"] * len(names) + ["ECG"]}).to_csv(
            os.path.join(src, stem + "_channels.tsv"), sep="	", index=False)
        on = [3.0, 8.0, 13.0]
        pd.DataFrame({"onset": on, "trial_type": "electrical_stimulation", "electrical_stimulation_site": "G00-G01"}).to_csv(
            os.path.join(src, stem + "_events.tsv"), sep="	", index=False)
        r = bw.write_run(net, src, stem, dst, np.random.default_rng(0), PRM["spont_uv"])
        y = np.fromfile(os.path.join(dst, stem + "_ieeg.eeg"), "<f4").reshape(-1, len(names) + 1)[:, :len(names)]
    m = bw.trial_mask(on, y.shape[0])
    assert abs(r["frac_trial"] - 3 * 2.6 / 20.0) < 1e-3, r
    s_in, s_out = float(y[m].std()), float(y[~m].std())
    print(f"  试验窗占 {r['frac_trial']:.3f}；窗内噪声 SD {s_in:.1f} µV（应 10）、窗外 {s_out:.1f} µV（应 300）")
    assert abs(s_in - 10.0) < 0.5 and abs(s_out - 300.0) < 5.0


if __name__ == "__main__":
    for f in [test_linear_response, test_gate, test_reproducible_and_pipeline, test_bids_writer_noise_windows]:
        print(f.__name__)
        f()
    print("全部通过")
