"""P211（scripts/p211_variance.py）的模拟测试（2026-12-03）。python tests/test_p211.py（约半分钟）

合成患者：R 个 run × 40 个刺激对 × 60 个记录电极；稳定成分 c_run（运行）、a_p（刺激侧）、b_r（记录侧）、g_pr（交互），
半数试验的噪声 = 刺激对共享的 ν_p^h（同一半里所有记录电极一起涨落）+ 单位自己的 ε^h。距离部分已知（p_B0 = f(d)）。
“真值”用每次模拟里各成分**实际抽到**的方差（有限样本时它和 σ² 不同）。
  1. 份额按方差比例还原（8 个 run）：刺激侧（含运行）、运行、记录侧、交互（容差 0.06）
  2. 刺激对共享的试验噪声（σν = 1.0）不会被算成刺激侧：8 次模拟的平均与真值相差 < 0.05（估计无偏；单次波动会变大）
  3. B3 = 0.6 g + 噪声 → B3 的份额（协方差口径）≈ 0.6 × 交互份额，且加性之后几乎不减（B3 抓到的是交互项）
  4. 稀疏设计（真实数据只计入有响应的单位：每个刺激对 5–40 个电极、很多电极只出现一两次）下交互份额无偏（10 次平均，< 0.05）
     ——第一版的近似杠杆值在这里有偏（12-03 真实数据的合理性检查发现：交互份额随刺激对大小变化）
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
spec = importlib.util.spec_from_file_location("p211", CODE / "scripts" / "p211_variance.py")
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)


def sim(sa=0.3, sb=0.4, sg=0.5, sc=0.25, snu=0.3, seps=0.4, R=8, seed=0):
    rng = np.random.default_rng(seed)
    NP, NC = 40, 60
    c = rng.normal(0, sc, R); a = rng.normal(0, sa, (R, NP)); b = rng.normal(0, sb, NC)
    rows = []
    for ri in range(R):
        for p in range(NP):
            nu = rng.normal(0, snu, 2)
            for ch in range(NC):
                g = rng.normal(0, sg)
                d = rng.uniform(5, 80)
                stable = 5.0 - d / 30 + c[ri] + a[ri, p] + b[ch] + g      # log µV ≈ 5（真实数据的量级；amp() 在 1 µV 处截断）
                yo, ye = stable + nu[0] + rng.normal(0, seps), stable + nu[1] + rng.normal(0, seps)
                rows.append(dict(subject="sub-SIM", run_id=f"run-{ri}", stim_pair=f"P{p:02d}", channel=f"C{ch:02d}", dist_mm=d,
                                 winmin_odd_uv=-np.exp(yo), winmin_even_uv=-np.exp(ye), amp_log=(yo + ye) / 2,
                                 p_B0=5.0 - d / 30, p_B3=5.0 - d / 30 + 0.6 * g + rng.normal(0, 0.3),
                                 tc=c[ri], ta=a[ri, p], tb=b[ch], tg=g))
    df = pd.DataFrame(rows)
    v = {k: df[k].var() for k in ("tc", "ta", "tb", "tg")}
    S = sum(v.values())
    truth = {"share_pair": (v["tc"] + v["ta"]) / S, "share_run": v["tc"] / S, "share_recv": v["tb"] / S,
             "share_interaction": v["tg"] / S}
    return df, truth


def sim_sparse(sa=0.3, sb=0.4, sg=0.5, snu=0.3, seps=0.4, NP=60, NC=120, seed=0):
    """稀疏设计（像真实数据：只计入有响应的单位）：每个刺激对随机 5–40 个记录电极，电极被抽中的概率不均匀
    （少数电极出现在很多刺激对里、很多电极只出现一两次）。一个 run。"""
    rng = np.random.default_rng(seed)
    a = rng.normal(0, sa, NP); b = rng.normal(0, sb, NC)
    w = rng.pareto(1.2, NC) + 0.05; w /= w.sum()
    rows = []
    for p in range(NP):
        k = int(rng.integers(5, 41))
        chs = rng.choice(NC, size=min(k, NC), replace=False, p=w)
        nu = rng.normal(0, snu, 2)
        for ch in chs:
            g = rng.normal(0, sg); d = rng.uniform(5, 80)
            stable = 5.0 - d / 30 + a[p] + b[ch] + g
            yo, ye = stable + nu[0] + rng.normal(0, seps), stable + nu[1] + rng.normal(0, seps)
            rows.append(dict(subject="sub-SIM", run_id="run-0", stim_pair=f"P{p:02d}", channel=f"C{ch:03d}", dist_mm=d,
                             winmin_odd_uv=-np.exp(yo), winmin_even_uv=-np.exp(ye), amp_log=(yo + ye) / 2,
                             p_B0=5.0 - d / 30, p_B3=5.0 - d / 30 + 0.6 * g + rng.normal(0, 0.3), ta=a[p], tb=b[ch], tg=g))
    df = pd.DataFrame(rows)
    v = {k: df[k].var() for k in ("ta", "tb", "tg")}
    S = sum(v.values())
    return df, {"share_additive": (v["ta"] + v["tb"]) / S, "share_interaction": v["tg"] / S}


def main_row(df):
    return m.subject_rows(df)[0]


def test_all():
    df, tr = sim()
    r = main_row(df)
    for k, v in tr.items():
        assert abs(r[k] - v) < 0.06, (k, r[k], v)
    print("  1 ✓ 份额还原：" + "，".join(f"{k} {r[k]:.3f}（真 {v:.3f}）" for k, v in tr.items()))
    est, tru = [], []
    for s in range(8):
        d2, t2 = sim(snu=1.0, R=3, seed=10 + s)
        est.append(main_row(d2)["share_pair"]); tru.append(t2["share_pair"])
    bias = float(np.mean(est) - np.mean(tru))
    assert abs(bias) < 0.05, (np.round(est, 3), np.round(tru, 3))
    print(f"  2 ✓ 刺激对共享噪声 σν = 1.0：刺激侧份额 8 次平均 {np.mean(est):.3f}（真 {np.mean(tru):.3f}，偏差 {bias:+.3f}；"
          f"单次标准差 {np.std(est):.3f}）")
    b3 = 0.6 * tr["share_interaction"]                 # 份额 = cov(q, e) / S = 0.6 var(g) / S
    assert abs(r["share_B3"] - b3) < 0.05 and abs(r["B3_after_additive"] - r["share_B3"]) < 0.04, (r["share_B3"], r["B3_after_additive"], b3)
    print(f"  3 ✓ B3 份额 {r['share_B3']:.3f}（真 {b3:.3f}），加性之后仍有 {r['B3_after_additive']:.3f} → B3 抓到的是交互项")
    est, tru = [], []
    for s in range(10):
        d4, t4 = sim_sparse(seed=100 + s)
        est.append(main_row(d4)["share_interaction"]); tru.append(t4["share_interaction"])
    bias = float(np.mean(est) - np.mean(tru))
    assert abs(bias) < 0.05, (np.round(est, 3), np.round(tru, 3))
    print(f"  4 ✓ 稀疏设计（每对 5–40 个电极、电极出现次数不均）：交互份额 10 次平均 {np.mean(est):.3f}（真 {np.mean(tru):.3f}，"
          f"偏差 {bias:+.3f}；单次标准差 {np.std(est):.3f}）")


if __name__ == "__main__":
    test_all()
    print("OK")
