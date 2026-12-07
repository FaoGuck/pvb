"""P213 模拟器：已知真相的网络动力系统（docs/13 第 1 节，🔒 2026-12-05；探索性）。

每个电极一个节点，2048 Hz 欧拉离散（dt ≈ 0.49 ms，节点时间常数 10–20 ms → dt / τ ≤ 0.05）：
  x ← x + dt · [ −x / τ + (W_d + W_s) x + H · g(x) ] + σ √dt · ξ           （u = 脉冲，作为瞬时增量加在被刺激节点上）
  W_d = κ_d · exp(−d / λ)（距离核，对称）；W_s、H = 稀疏、对数正态、有方向的点对连接（两套独立抽取）
  h（隐藏通路比例）：W_s ← √(1 − h) · S₁，H ← √h · S₂
  g(x) = sign(x) · max(|x| − θ, 0)，θ = theta_sd × 节点自发标准差（由线性部分的 Lyapunov 方程算出）→ 自发活动几乎不经过 H
  测得信号 y = −gain · b_r · x + σ_m · ξ（取负号：兴奋性响应在 ECoG 上是负峰，与 P202 的 N1 = 窗内最小值同一约定）
  刺激：双极刺激对 (e1, e2) 的两个触点都加 +U · s_p · ε（s_p 刺激侧效能，ε 每次刺激的效能抖动，对数正态 sd = η）
  敏感性 S1 饱和：注入量 = U_sat · tanh(原注入量 / U_sat)，U_sat = 全部刺激对原注入量的中位数
  敏感性 S2 容积传导：y ← M y，M_ij = exp(−d_ij / λ_v)（零滞后、自发与响应同样受影响）
实现说明（00 第 14 节 12-05 有记录）：
  ①稳定性：(W_d + W_s + H) 的谱半径超过 radius_frac × min_i(1/τ_i) 时整体按比例缩小（锁定原文“1/τ_min 的 0.8”按保证平稳的方向实现）
  ②双极两个触点都按兴奋注入（锁定原文“e1 处 −U、e2 处 +U”会让一半电极的直接响应为正峰，而 P202 只量负峰；真实数据的
    正反极性本来就合并处理）
  ③随机种子：网络结构（τ、W、H、b、s_p）只由被试号决定（各条件之间配对），噪声由 (条件号, 被试号) 决定
  ④测量噪声分两处（12-05）：刺激试验用校准时的 network.sigma_m（条件不改它 → 已冻结的上限、N1 出现率等不随条件变化）；
    条件的“测量噪声档”只加在观测段（自发活动）上 = 第 2 节要操纵的“观测信噪比”。路径 E 的连续记录：每次刺激的试验窗 [−2, +0.6) s 用刺激试验的 σ_m，其余用观测段的噪声档（12-07 修；bids_writer.write_run）
"""
from __future__ import annotations

import zlib

import numpy as np
from scipy.linalg import solve_continuous_lyapunov

SF = 2048.0
DT = 1.0 / SF


def _sparse(rng, n, rho, link_sd, scale):
    m = rng.random((n, n)) < rho
    np.fill_diagonal(m, False)
    return scale * m * np.exp(rng.normal(0.0, link_sd, (n, n)))


class Network:
    """一名虚拟患者的网络。names：节点（电极）名；xyz：MNI 坐标 (n, 3)；pairs：刺激对名（"E1-E2"）。"""

    def __init__(self, names, xyz, pairs, prm: dict, h: float, seed: int, cond: dict | None = None):
        cond = cond or {}
        rng = np.random.default_rng([int(seed), 213])
        self.names = list(names)
        self.ci = {c: i for i, c in enumerate(self.names)}
        n = len(self.names)
        self.D = np.linalg.norm(np.asarray(xyz, float)[:, None] - np.asarray(xyz, float)[None], axis=2)
        self.tau = rng.uniform(prm["tau_ms"][0], prm["tau_ms"][1], n) / 1000.0
        Wd = prm["kappa_d"] * np.exp(-self.D / prm["lam_mm"])
        np.fill_diagonal(Wd, 0.0)
        S1 = _sparse(rng, n, prm["rho"], prm["link_sd"], prm["s_scale"])
        S2 = _sparse(rng, n, prm["rho"], prm["link_sd"], prm["s_scale"])
        self.b = np.exp(rng.normal(0.0, prm["recv_sd"], n))
        # 刺激侧效能：每个刺激对单独由 (种子, 刺激对名) 决定 → 与网络里列了哪些刺激对无关（路径 E / F 同一网络）
        self.s_pair = {p: float(np.exp(np.random.default_rng([int(seed), 214, zlib.crc32(p.encode())]).normal(0.0, prm["stim_sd"])))
                       for p in sorted(set(pairs))}
        self.h = float(h)
        Ws, H = np.sqrt(1.0 - h) * S1, np.sqrt(h) * S2
        lim = prm["radius_frac"] * float((1.0 / self.tau).min())
        rad = float(np.abs(np.linalg.eigvals(Wd + Ws + H)).max())
        self.scale = min(1.0, lim / rad) if rad > 0 else 1.0
        Wd, Ws, H = Wd * self.scale, Ws * self.scale, H * self.scale
        self.A = -np.diag(1.0 / self.tau) + Wd + Ws
        self.H = H
        self.sigma = float(prm["sigma"])
        Sig = solve_continuous_lyapunov(self.A, -(self.sigma ** 2) * np.eye(n))
        self.sd_x = np.sqrt(np.clip(np.diag(Sig), 1e-12, None))
        self.theta = prm["theta_sd"] * self.sd_x
        self.gain = prm["spont_uv"] / float(np.median(self.sd_x))          # 测得自发标准差的中位 ≈ spont_uv µV
        self.U = prm["U_sd"] * float(np.median(self.sd_x))
        self.eta = float(prm["eta"])
        self.sigma_m = float(prm["sigma_m"])                       # 刺激试验（校准值）
        self.sigma_m_obs = float(cond.get("sigma_m", prm["sigma_m"]))   # 观测段（条件的噪声档）
        self.sat = bool(cond.get("saturation", False))
        self.M = None
        if cond.get("volume", False):
            self.M = np.exp(-self.D / prm["lam_v_mm"])
        if self.sat:
            raw = np.array([self.U * v for v in self.s_pair.values()])
            self.U_sat = float(np.median(raw))
        # 欧拉一步的矩阵（float32 运算）
        self.Ad = (np.eye(n) + DT * self.A).astype(np.float32)
        self.Hd = (DT * self.H).astype(np.float32)
        self.th32 = self.theta.astype(np.float32)[:, None]
        self.c = np.float32(self.sigma * np.sqrt(DT))

    # ---------------------------------------------------------------- 动力学
    def _step(self, X, rng, noise=True):
        Y = self.Ad @ X
        if self.h > 0:
            G = np.sign(X) * np.maximum(np.abs(X) - self.th32, 0.0)
            Y += self.Hd @ G
        if noise:
            Y += self.c * rng.standard_normal(X.shape, dtype=np.float32)
        return Y

    def run(self, m: int, n_steps: int, rng, burn: int, pulse=None, pulse_at: int = -1, noise: bool = True,
            rows=None):
        """m 列并行；先 burn 步预热（从 0 开始），再记录 n_steps 步；第 pulse_at 步（记录区内的索引）之前把 pulse (n, m) 加到状态上。
        返回 x 记录 (len(rows) 或 n, m, n_steps) float32。"""
        n = len(self.names)
        X = np.zeros((n, m), np.float32)
        for _ in range(burn):
            X = self._step(X, rng, noise)
        rows = np.arange(n) if rows is None else np.asarray(rows)
        out = np.empty((n_steps, len(rows), m), np.float32)       # 按时间连续写，最后转置成 (行, 列, 时间)
        for t in range(n_steps):
            if t == pulse_at and pulse is not None:
                X = X + pulse.astype(np.float32)
            out[t] = X[rows]
            X = self._step(X, rng, noise)
        return out.transpose(1, 2, 0)

    def measure(self, x, rng, rows=None, noise: bool = True, obs: bool = False):
        """x (n_rows, ...) 状态 → 测得 µV：−gain · b · x（+ 容积传导）+ 测量噪声。容积传导需要全部节点（rows=None）。"""
        rows = np.arange(len(self.names)) if rows is None else np.asarray(rows)
        b = (self.gain * self.b[rows]).astype(np.float32).reshape((-1,) + (1,) * (x.ndim - 1))
        y = -b * x
        if self.M is not None:
            assert len(rows) == len(self.names), "容积传导要在全部节点上做"
            y = np.tensordot(self.M.astype(np.float32), y, axes=(1, 0))
        sm = self.sigma_m_obs if obs else self.sigma_m
        if noise and sm > 0:
            y = y + np.float32(sm) * rng.standard_normal(y.shape, dtype=np.float32)
        return y

    def injection(self, pair: str, eff: float = 1.0) -> float:
        v = self.U * self.s_pair[pair] * eff
        return float(self.U_sat * np.tanh(v / self.U_sat)) if self.sat else v

    # ---------------------------------------------------------------- 观测段与刺激试验
    def spontaneous(self, lengths, rng, burn_s: float = 0.3):
        """若干段自发活动（测得 µV）。lengths：每段样本数。返回 list[(n, L_i)]。"""
        L = int(max(lengths))
        x = self.run(len(lengths), L, rng, int(burn_s * SF))
        y = self.measure(x, rng, obs=True)               # (n, m, L)
        return [np.ascontiguousarray(y[:, i, : int(l)]) for i, l in enumerate(lengths)]

    def trials(self, pair_trials, rng, pre_s: float = 2.0, post_s: float = 0.6, burn_s: float = 0.3):
        """pair_trials：[(刺激对, 次数)]。返回 {刺激对: (n_trial, n, n_t)}、时间轴 tt（秒，0 = 脉冲）。"""
        cols = [(p, k) for p, nt in pair_trials for k in range(int(nt))]
        n, m = len(self.names), len(cols)
        P = np.zeros((n, m))
        eff = np.exp(rng.normal(0.0, self.eta, m) - 0.5 * self.eta ** 2)
        for j, (p, _) in enumerate(cols):
            v = self.injection(p, eff[j])
            for e in p.split("-"):
                P[self.ci[e], j] += v
        n_pre, n_post = int(round(pre_s * SF)), int(round(post_s * SF))
        x = self.run(m, n_pre + n_post, rng, int(burn_s * SF), pulse=P, pulse_at=n_pre)
        y = self.measure(x, rng)                         # (n, m, n_t)
        tt = (np.arange(n_pre + n_post) - n_pre) / SF
        out: dict = {}
        for j, (p, _) in enumerate(cols):
            out.setdefault(p, []).append(y[:, j, :])
        return {p: np.stack(v) for p, v in out.items()}, tt

    def oracle(self, pairs, win=(0.009, 0.100), post_s: float = 0.15):
        """神谕 O：无噪声、无抖动的确定性响应 → 每个 (刺激对, 节点) 的 log(max(−窗内最小值, 1))。返回 (n_pairs, n)。"""
        pairs = list(pairs)
        n, m = len(self.names), len(pairs)
        P = np.zeros((n, m))
        for j, p in enumerate(pairs):
            for e in p.split("-"):
                P[self.ci[e], j] += self.injection(p, 1.0)
        n_post = int(round(post_s * SF))
        x = self.run(m, n_post + 1, None, 0, pulse=P, pulse_at=1, noise=False)
        y = self.measure(x, None, noise=False)           # (n, m, n_t)
        tt = (np.arange(n_post + 1) - 1) / SF
        w = (tt > win[0]) & (tt <= win[1])
        wmin = y[:, :, w].min(axis=2).T                  # (m, n)
        return np.log(np.maximum(-wmin.astype(np.float64), 1.0))
