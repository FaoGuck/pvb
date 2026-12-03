"""P212（pvb/t2/linresp.py）的模拟测试（2026-12-03）。python tests/test_p212.py（约 10–20 s）

  1. 理论：已知 A 的多元 OU 过程（10 个通道，512 Hz，300 s，切成 3 s 的段）→ 累加 → R(τ) = C(τ) C(0)⁻¹ 与真值 e^{Aτ}
     的非对角元相关 > 0.9（τ = 10 ms）；两两、不条件化的 C(τ)_{rj}/√(C_rr C_jj) 明显更低
  2. 防泄漏：两个 owner（A、B）；只允许 A 时，把 B 的累加量换成噪声 → B4 / B4pw 特征逐位不变；允许 A + B 时 → 改变
  3. 索引：blocks 给出的 |R_{r,e1}|（λ 最小）与按公式直接算的值一致（< 1e-8）
  4. 接入 baselines.cv_predict（extra 接口）：目标由真实脉冲响应生成时，B0 + B4 明显好于 B0
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import expm

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
from pvb.t2 import linresp as lr  # noqa: E402

SF, N = 512, 10
CHANS = [f"E{i:02d}" for i in range(N)]
CFG = dict(sfreq=SF, sat_uv=1e12, mask_owner_stim=False, mask_next_stim=False)


class FakeReader:
    def __init__(self, x):
        self.x = x

    def segments(self, picks, starts, n):
        return np.stack([self.x[picks, s:s + n] for s in starts]).astype(np.float32)


def ou(A, T_s, seed):
    rng = np.random.default_rng(seed)
    dt = 1 / SF
    n = int(T_s * SF)
    x = np.zeros((N, n)); s = np.zeros(N)
    noise = rng.normal(0, np.sqrt(dt), (n, N))
    for t in range(n):
        s = s + (A @ s) * dt + noise[t] * 10.0
        x[:, t] = s
    return x


def make_A(seed=0):
    rng = np.random.default_rng(seed)
    A = -50.0 * np.eye(N)                                  # 时间常数 20 ms
    M = rng.normal(0, 25.0, (N, N)) * (rng.random((N, N)) < 0.3)
    np.fill_diagonal(M, 0)
    A = A + M
    assert np.linalg.eigvals(A).real.max() < 0
    return A


def segs_for(x, owner, seg_s=3.0):
    L = int(seg_s * SF)
    st = np.arange(0, x.shape[1] - L, L)
    return pd.DataFrame(dict(start=st, stop=st + L, owner_pair=owner, next_pair=""))


def test_all():
    A = make_A()
    x = ou(A, 300, 1)
    acc = lr.owner_lag_accumulators(FakeReader(x), CHANS, list(range(N)), segs_for(x, "E08-E09"), SF, CFG)
    lp = lr.LagPool([acc])
    C0, C, cover = lp.cov(np.array([True]))
    tau = acc["lags"][0] / SF
    R = C[0] @ np.linalg.inv(C0)
    Rt = expm(A * tau)
    off = ~np.eye(N, dtype=bool)
    rho = np.corrcoef(R[off], Rt[off])[0, 1]
    pw = C[0] / np.sqrt(np.outer(np.diag(C0), np.diag(C0)))
    rho_pw = np.corrcoef(pw[off], Rt[off])[0, 1]
    assert rho > 0.9 and rho_pw < rho - 0.1, (rho, rho_pw)
    print(f"  1 ✓ OU 模拟：R(10 ms) 与真值 e^(Aτ) 的非对角相关 {rho:.3f}；两两相关版本 {rho_pw:.3f}")

    # 2. 防泄漏：两个 owner
    xa, xb = ou(A, 60, 2), ou(A, 60, 3)
    acc_a = lr.owner_lag_accumulators(FakeReader(xa), CHANS, list(range(N)), segs_for(xa, "E00-E01"), SF, CFG)
    acc_b = lr.owner_lag_accumulators(FakeReader(xb), CHANS, list(range(N)), segs_for(xb, "E02-E03"), SF, CFG)
    units = pd.DataFrame(dict(stim_pair=["E04-E05"] * 4 + ["E06-E07"] * 3,
                              channel=["E00", "E01", "E02", "E03", "E08", "E09", "E00"]))
    f1 = lr.LagPool([acc_a, acc_b]).blocks(units, {"E00-E01"})
    nb = copy.deepcopy(acc_b)
    rng = np.random.default_rng(9)
    nb["S0"] = (rng.normal(0, 1e4, nb["S0"].shape)).astype(np.float32); nb["S"] = (rng.normal(0, 1e4, nb["S"].shape)).astype(np.float32)
    f2 = lr.LagPool([acc_a, nb]).blocks(units, {"E00-E01"})
    assert all(np.array_equal(f1[k], f2[k], equal_nan=True) for k in f1), "只允许 A 时，B 的数据影响了特征（泄漏）"
    g1 = lr.LagPool([acc_a, acc_b]).blocks(units, {"E00-E01", "E02-E03"})
    g2 = lr.LagPool([acc_a, nb]).blocks(units, {"E00-E01", "E02-E03"})
    assert not np.allclose(g1["B4"], g2["B4"], equal_nan=True), "允许 A + B 时特征却不变（不灵敏）"
    assert f1["B4"].shape == (7, len(lr.LAGS_MS) * len(lr.LAMBDAS) * 3) and np.isfinite(f1["B4"]).all()
    print(f"  2 ✓ 不可用 owner 换成噪声 → 特征逐位不变；可用 owner 换成噪声 → 改变；B4 {f1['B4'].shape}、B4pw {f1['B4pw'].shape}")

    # 3. 索引：与直接按公式算的值一致（全部通道覆盖率 = 1，集合 = 全部通道）
    lp2 = lr.LagPool([acc_a])
    C0, C, _ = lp2.cov(np.array([True]))
    w, V = np.linalg.eigh(0.5 * (C0 + C0.T)); w = np.maximum(w, 0); lam = lr.LAMBDAS[0]
    inv = V @ np.diag(1 / (w + lam * w.mean())) @ V.T
    R = C[0] @ inv
    r, e1 = lp2.ci["E00"], lp2.ci["E04"]
    F = lp2.blocks(units, {"E00-E01"})["B4"]
    assert abs(F[0, 0] - abs(R[r, e1])) < 1e-8, (F[0, 0], abs(R[r, e1]))
    print(f"  3 ✓ blocks 的 |R_(r,e1)| = {F[0, 0]:.6f}，与公式直接计算一致")

    # 4. 接入 cv_predict（extra 接口）：5 个 owner = 5 个刺激对各一折；目标 = 真实 |e^{Aτ}| + 噪声 → B0 + B4 应明显好于 B0
    from pvb.t2 import baselines as bl
    pairs = ["E00-E01", "E02-E03", "E04-E05", "E06-E07", "E08-E09"]
    accs = []
    for k, p in enumerate(pairs):
        xk = ou(A, 60, 20 + k)
        accs.append(lr.owner_lag_accumulators(FakeReader(xk), CHANS, list(range(N)), segs_for(xk, p), SF, CFG))
    lp5 = lr.LagPool(accs)
    Rt = expm(A * tau)
    rng = np.random.default_rng(4)
    rows = []
    for p in pairs:
        e1, e2 = (int(s[1:]) for s in p.split("-"))
        for r in range(N):
            if r in (e1, e2):
                continue
            rows.append(dict(stim_pair=p, channel=CHANS[r], dist_mm=float(rng.uniform(10, 60)), n1_detected=True,
                             amp_log=abs(Rt[r, e1] - Rt[r, e2]) * 100 + rng.normal(0, 0.05), winmin_uv=-100.0))
    U = pd.DataFrame(rows)
    fold_of = {p: i for i, p in enumerate(pairs)}
    cb = dict(alpha_grid=[0.1, 1.0, 10.0, 100.0])
    FS = {"B0": ["B0"], "B0+B4": ["B0", "B4"]}
    pr, _ = bl.cv_predict(U, fold_of, None, ["B0", "B0+B4"], cb, target="amp_log", task="reg", feature_sets=FS,
                          extra=lambda units, allowed: lp5.blocks(units, allowed))
    s0, s4 = bl.safe_spearman(U.amp_log, pr["B0"]), bl.safe_spearman(U.amp_log, pr["B0+B4"])
    assert np.isfinite(pr["B0+B4"]).all() and s4 > s0 + 0.3, (s0, s4)
    print(f"  4 ✓ 接入 cv_predict：B0 {s0:.3f} → B0 + B4 {s4:.3f}（每个刺激对的特征只来自其他折的 owner）")


if __name__ == "__main__":
    test_all()
    print("OK")
