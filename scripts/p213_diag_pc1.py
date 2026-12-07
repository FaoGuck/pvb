#!/usr/bin/env python
"""P213 PC-1 诊断（2026-12-07；docs/13 第 4.1 节“不满足 → 停下来查”；探索性、不改判据）。

问题：h = 0 低噪声下 B0+B4（0.657）比神谕 O（0.933）低 0.28，差距在哪？在同一批虚拟患者、同一份标签（与路径 F 同种子）上比：
  ①估计 B4，观测段噪声 σ_obs = 300 µV（= 主网格低档，应复现路径 F 的 B0+B4）
  ②估计 B4，σ_obs = 5 µV（低档是否名不副实）
  ③理论 B4：C(0)、C(τ) 换成生成系统的精确值（离散 Lyapunov：Σ = A_d Σ A_dᵀ + c² I；C(τ) = A_d^τ Σ；测得 = G x，G = gain · b），
    无测量噪声 → 估计误差 = 0；仍走同一套特征（|R_e1|、|R_e2|、|R_e1 − R_e2|）与同一预测头
  ④特征形式：B4x = log|R_e1 + R_e2|、log|R_e1|、log|R_e2|（4 个 τ，λ = 0.01）——模拟器里两个触点同号注入（00 第 14 节实现说明 ②），
    锁定的 B4 用的是差 |R_e1 − R_e2|；目标是 log 幅度
  ⑤预测头上限：把 O 本身（log 幅度）当一维特征 Oh 走同一预测头（B0+Oh）——同一折、同一头能把 O 用到多少
只在 h = 0、real 上做。输出：$PRJ_OUT/runs/P213_diag_pc1/<时间>_<git7>/  metrics.csv、report.md
用法：PRJ_DATA=… PRJ_OUT=… python scripts/p213_diag_pc1.py --subjects sub-ccepAgeUMCU06,… --procs 6
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.linalg import solve_discrete_lyapunov

CODE = Path(os.environ.get("PRJ_CODE", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(CODE)); sys.path.insert(0, str(CODE / "scripts"))
from pvb.probing import runs  # noqa: E402
from pvb.sim import patient as pt  # noqa: E402
from pvb.sim.network import SF  # noqa: E402
from pvb.t2 import io_d5, linresp as lr  # noqa: E402

EXP_ID = "P213_diag_pc1"
EPS = 1e-6


def exact_cov(net, chans, lags_ms):
    """测得信号（无测量噪声）的精确 C(0)、C(τ)，按 chans 的顺序。"""
    idx = np.array([net.ci[c] for c in chans])
    Ad = np.eye(len(net.names)) + (1.0 / SF) * net.A
    Sig = solve_discrete_lyapunov(Ad, (net.sigma ** 2 / SF) * np.eye(len(net.names)))
    g = net.gain * net.b
    C0 = (g[:, None] * Sig * g[None, :])[np.ix_(idx, idx)]
    C = []
    for ms in lags_ms:
        P = np.linalg.matrix_power(Ad, int(round(ms * SF / 1000.0)))
        C.append((g[:, None] * (P @ Sig) * g[None, :])[np.ix_(idx, idx)])
    return C0, np.stack(C)


class ExactPool(lr.LagPool):
    """与 LagPool 同一接口，cov 返回精确协方差（覆盖率沿用估计的，使条件化集合相同）。"""
    net = None

    def cov(self, owner_mask):
        _, _, cover = super().cov(owner_mask)
        if not hasattr(self, "_exact"):
            self._exact = exact_cov(self.net, self.chans, lr.LAGS_MS)
        return self._exact[0], self._exact[1], cover


def b4x_blocks(pool, units, allowed):
    """B4x：log|R_e1 + R_e2|、log|R_e1|、log|R_e2|（4 个 τ，λ = 0.01），条件化集合与 LagPool.blocks 相同。"""
    om = np.array([o in allowed for o in pool.owners])
    out = np.full((len(units), 3 * len(pool.lags)), np.nan)
    if not om.any():
        return out
    C0, C, cover = pool.cov(om)
    diag_ok = np.isfinite(np.diag(C0)) & (np.diag(C0) > 0)
    base = np.where((cover >= lr.COVERAGE_MIN) & diag_ok)[0]
    chan_idx = np.array([pool.ci.get(c, -1) for c in units.channel])
    pair_arr = units.stim_pair.to_numpy()
    for pair in pd.unique(pair_arr):
        e = [pool.ci.get(x, -1) for x in io_d5.pair_electrodes(pair)][:2]
        if len(e) < 2 or min(e) < 0 or not diag_ok[e].all():
            continue
        gi = np.where(pair_arr == pair)[0]
        rr = chan_idx[gi]
        need = sorted(set(e) | {int(r) for r in rr if r >= 0 and diag_ok[r]})
        nd = np.array(need)
        st = [i for i in sorted(set(base.tolist()) | set(need)) if i in need or np.isfinite(C0[i, nd]).all()]
        sub = C0[np.ix_(st, st)]
        if not np.isfinite(sub).all():
            continue
        pos = {i: k for k, i in enumerate(st)}
        w, V = np.linalg.eigh(0.5 * (sub + sub.T))
        w = np.maximum(w, 0.0)
        inv_e = V @ ((V[[pos[e[0]], pos[e[1]]], :] / (w + 0.01 * w.mean())).T)
        okr = np.array([r >= 0 and r in pos for r in rr])
        if not okr.any():
            continue
        gr, rk = gi[okr], rr[okr]
        f = []
        for l in range(len(pool.lags)):
            R = np.nan_to_num(C[l][np.ix_(rk, st)]) @ inv_e
            f += [np.log(np.abs(R[:, 0] + R[:, 1]) + EPS), np.log(np.abs(R[:, 0]) + EPS), np.log(np.abs(R[:, 1]) + EPS)]
        out[gr] = np.stack(f, axis=1)
    return out


def run_subject(args):
    sub, k, c213, cfg, data, variants = args
    t0 = time.time()
    prm = c213["network"]
    geo = pt.load_geometry(sub, data, cfg)
    lab = None
    rows = []
    pt.FS.update({"B0+B4x": ["B0", "B4x"], "B0+Oh": ["B0", "Oh"]})
    keep = None
    for variant, sig in [v for v in [("est_s300", 300.0), ("est_s5", 5.0), ("exact", 300.0)] if v[0] in variants]:
        net = pt.make_network(geo, prm, 0.0, seed=k, cond=dict(sigma_m=sig))
        if lab is None:                                    # 与路径 F 的 h = 0、无敏感性同一标签种子
            lab = pt.sim_labels(net, geo, cfg, np.random.default_rng([k, 0, 0, 1]))
        if variant != "exact" or keep is None:            # 理论 B4 只借用估计累加量的覆盖率（σ 300、同一种子）
            # 观测段种子：与主网格 h0.00_real_low（cond_id 0）相同时 σ 300 复现路径 F
            accs, lags = pt.sim_observation(net, geo, cfg["observation"], "real", np.random.default_rng([k, 0, 2]))
            if keep is None:
                keep = (accs, lags)
        if variant == "exact":
            accs, lags = keep
        Pool = lr.LagPool
        if variant == "exact":
            ExactPool.net = net
            Pool = ExactPool
        holder = {}

        def extra(units, allowed, _P=Pool, _lags=lags, _net=net):
            if "pool" not in holder:
                holder["pool"] = _P(_lags)
            o = {"B4x": b4x_blocks(holder["pool"], units, allowed)}
            if "O" not in holder:                          # 神谕只算一次（全部刺激对）
                up = sorted(lab.stim_pair.dropna().unique())
                up = [p for p in up if all(x in _net.ci for x in p.split("-"))]
                holder["O"] = (_net.oracle(up), {p: i for i, p in enumerate(up)})
            O, pi = holder["O"]
            o["Oh"] = np.array([O[pi[p], _net.ci[c]] if p in pi and c in _net.ci else np.nan
                                for p, c in zip(units.stim_pair, units.channel)])[:, None]
            return o

        orig = pt.lr.LagPool
        pt.lr.LagPool = Pool
        try:
            sets = ["B0", "B0+B4", "B0+B4x"] + (["B0+Oh"] if variant == "est_s300" else [])
            info, rr = pt.evaluate(net, geo, lab, cfg, sets, accs=accs, lags=lags, extra_blocks=extra, shares=False)
        finally:
            pt.lr.LagPool = orig
        rows += [{**r, "variant": variant} for r in rr]
    return rows, f"OK {sub} {time.time() - t0:.0f} s"


def pc1p_report(df: pd.DataFrame, f_run: Path, d: Path):
    """PC-1′（事后，00 第 14 节 2026-12-07）：主网格 h = 0 的 6 个（观测量, 噪声）条件，路径 F 的估计 B0+B4 vs 理论 B0+B4。"""
    from scipy.stats import wilcoxon
    from pvb.stats.group import bh_fdr
    F = pd.read_csv(f_run / "metrics.csv")
    X = df[(df.variant == "exact")]
    ex = X.pivot_table(index=["subject", "metric"], columns="feature_set", values="value")
    rows = []
    for c in sorted(F.cond.unique()):
        if not c.startswith("h0.00_"):
            continue
        f = F[F.cond == c].pivot_table(index=["subject", "metric"], columns="feature_set", values="value")
        for met in [pt.MAIN, pt.SECOND]:
            fe = f.xs(met, level="metric"); xe = ex.xs(met, level="metric")
            s = sorted(set(fe.index) & set(xe.index))
            est, thy, b0, O = fe.loc[s, "B0+B4"], xe.loc[s, "B0+B4"], xe.loc[s, "B0"], xe.loc[s, "O"]
            assert np.allclose(fe.loc[s, "B0"], b0), "B0 应与路径 F 相同（同一标签）"
            ratio = (est - b0) / (thy - b0)
            dd = (est - thy).to_numpy(float)
            rows.append(dict(cond=c, metric=met, n=len(s), B0=b0.median(), est=est.median(), theory=thy.median(), O=O.median(),
                             ratio=ratio.median(), d_med=np.median(dd), p=wilcoxon(dd).pvalue,
                             theory_ge_O_005=bool(thy.median() >= O.median() - 0.05), est_ge_O_005=bool(est.median() >= O.median() - 0.05)))
    R = pd.DataFrame(rows)
    R["q"] = bh_fdr(R.p.to_numpy(float))
    R.to_csv(d / "pc1p.tsv", sep="\t", index=False)
    L = ["# P213 PC-1′（事后参照：理论 B4；00 第 14 节 2026-12-07）", "",
         f"- 路径 F：{f_run.name}；理论 B4：本目录（{X.subject.nunique()} 人，h = 0，同一标签）",
         "- ratio = (估计 − B0) / (理论 − B0) 的患者中位；d = 估计 − 理论；q = 12 个检验一起 BH-FDR", "",
         R.round(4).to_string(index=False), ""]
    (d / "pc1p.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/p213.yaml")
    ap.add_argument("--subjects", required=True)
    ap.add_argument("--procs", type=int, default=6)
    ap.add_argument("--variants", default="est_s300,est_s5,exact")
    ap.add_argument("--f-run", default="", help="给了就按 00 第 14 节 12-07 的 PC-1′ 写 pc1p.md：路径 F 的估计 B4 vs 本次理论 B4")
    a = ap.parse_args()
    import p213_calibrate as cal
    c213 = yaml.safe_load(open(CODE / a.config, encoding="utf-8"))
    cfg = yaml.safe_load(open(CODE / c213["dataset_config"], encoding="utf-8"))
    data = Path(os.environ["PRJ_DATA"])
    subs_all = cal.subject_list(data, cfg, c213)
    subs = subs_all if a.subjects == "all" else a.subjects.split(",")
    variants = a.variants.split(",")
    d = runs.new_run_dir(Path(os.environ["PRJ_OUT"]), EXP_ID)
    log = runs.Log(d)
    M = []
    with ProcessPoolExecutor(max_workers=a.procs) as ex:
        for rows, msg in ex.map(run_subject, [(s, subs_all.index(s), c213, cfg, data, variants) for s in subs]):
            M += rows; log(msg)
    df = pd.DataFrame(M)
    df.to_csv(d / "metrics.csv", index=False)
    L = ["# P213 PC-1 诊断（探索性）", ""]
    for met in [pt.MAIN, pt.SECOND]:
        t = df[df.metric == met].pivot_table(index=["variant", "subject"], columns="feature_set", values="value")
        L += [f"## {met}：患者中位（{len(subs)} 人）", "", t.groupby(level="variant").median().round(3).to_string(), ""]
    (d / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    if a.f_run:
        pc1p_report(df, Path(a.f_run), d)
    runs.mark_done(d) if hasattr(runs, "mark_done") else (d / "DONE").write_text(time.strftime("%Y-%m-%dT%H:%M:%S"))


if __name__ == "__main__":
    main()
