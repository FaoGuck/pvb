"""P213：借真实患者几何的虚拟患者 → 与真实管线同格式的标签 / 观测累加量 → 同一批库函数评估（docs/13 第 1.1、3 节，路径 F）。

几何与计划（第 1.1 节）：真实患者的电极 MNI 坐标；标签长表的 (run, 刺激对, 记录电极, 刺激次数, 距离) 原样保留，只换成模拟的数值；
  观测段 = 真实的 P204 段表（owner / next_pair / 长度原样；512 Hz 的 run 把样本号换算到 2048 Hz）。
标签（与 scripts/p202_ccep_labels.py 同一套步骤）：试验 → ccep.average（两次减基线）→ 刺激电极置 NaN → ccep.detect_n1；
  奇 / 偶两半各自同样处理；winmin = N1 窗 (tmin, tmax] 内的最小值。
观测（与 P204 / P212 同一批函数）：observation.owner_accumulators、linresp.owner_lag_accumulators，读取器换成模拟数据。
评估（与 P205b / P212 同一批函数）：folds.adjacency_threshold / eval_mask / assign_folds、baselines.ObsPool / cv_predict、
  linresp.LagPool.blocks、fm.within_pair_spearman；P211 份额用 scripts/p211_variance.subject_rows。
观测量（第 2 节）：real = 真实段表；x5 = 同一段表重复 5 次（独立抽取）；rest = 真实段表 + 10 段 × 60 s 连续自发活动
  （挂在第一个 run 上，owner 按该 run 的刺激对轮流分配，使各折可用的量按比例增加；next_pair 为空）。
"""
from __future__ import annotations

import glob
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from pvb.sim.network import SF, Network
from pvb.t2 import baselines as bl, ccep, fm, folds as fo, linresp as lr, observation as obs

OFFSET = 10 ** 10                                       # 重复 / 静息段的样本号偏移（只作读取器的键）


class ArrayReader:
    """与 io_d5.RawReader 同一个接口：segments(picks, starts, n_samp) → (len(starts), len(picks), n_samp)。"""

    def __init__(self, data: dict):
        self.d = data

    def segments(self, picks, starts, n_samp):
        return np.stack([self.d[int(s)][np.asarray(picks), : int(n_samp)] for s in starts])


def load_geometry(sub: str, data: Path, cfg: dict) -> dict:
    lab = pd.read_parquet(data / cfg["labels_dir"] / f"{sub}_labels.parquet")
    od = data / "t2" / "d5" / "observation"
    el = pd.read_parquet(od / f"{sub}_electrodes.parquet").set_index("NAME")
    runs = []
    for f in sorted(glob.glob(str(od / sub / "*_segments.parquet"))):
        seg = pd.read_parquet(f)
        rid = Path(f).name[: -len("_segments.parquet")]
        z = np.load(str(od / sub / f"{rid}_obs.npz"), allow_pickle=False)
        sf = float(np.median((seg.stop - seg.start) / seg.length_s))
        k = SF / sf
        seg = seg.assign(start=(seg.start * k).round().astype(np.int64), stop=(seg.stop * k).round().astype(np.int64))
        runs.append(dict(run_id=rid, seg=seg, chans=[str(c) for c in z["channels"]]))
    want = set(lab.channel) | {e for p in lab.stim_pair.unique() for e in p.split("-")} | {c for r in runs for c in r["chans"]}
    xyz = el.reindex(sorted(want))[["x", "y", "z"]]
    xyz = xyz[np.isfinite(xyz.to_numpy(float)).all(axis=1)]
    return dict(sub=sub, lab=lab, el=el, runs=runs, names=list(xyz.index), xyz=xyz.to_numpy(float))


def make_network(geo: dict, prm: dict, h: float, seed: int, cond: dict | None = None) -> Network:
    pairs = [p for p in geo["lab"].stim_pair.unique() if all(e in set(geo["names"]) for e in p.split("-"))]
    return Network(geo["names"], geo["xyz"], pairs, prm, h, seed, cond)


def sim_labels(net: Network, geo: dict, cfg: dict, rng, pairs_per_batch: int = 6) -> pd.DataFrame:
    """真实标签长表的每一行换成模拟值（列与 P202 相同的那几列）。刺激电极不在网络里的刺激对整行 NaN（之后被评估集去掉）。"""
    n1c = cfg["n1"]
    lab = geo["lab"]
    vals = {}
    for rid, g in lab.groupby("run_id", sort=True):
        nt = g.groupby("stim_pair").n_trials.first()
        pairs = [p for p in nt.index if all(e in net.ci for e in p.split("-"))]
        for i in range(0, len(pairs), pairs_per_batch):
            tr, tt = net.trials([(p, nt[p]) for p in pairs[i:i + pairs_per_batch]], rng)
            w_n1 = (tt > n1c["tmin"]) & (tt <= n1c["tmax"])
            for p, trials in tr.items():
                trials = trials.astype(np.float64)
                avg = ccep.average(trials, tt, cfg)
                halves = [ccep.average(trials[0::2], tt, cfg), ccep.average(trials[1::2], tt, cfg)]
                stim_idx = [net.ci[e] for e in p.split("-")]
                for x in [avg] + halves:
                    x[stim_idx] = np.nan
                d = ccep.detect_n1(avg, tt, n1c)
                dh = [ccep.detect_n1(x, tt, n1c) for x in halves]
                with np.errstate(all="ignore"), warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)      # 刺激电极整行 NaN
                    wm = [np.nanmin(x[:, w_n1], axis=1) for x in [avg] + halves]
                vals[(rid, p)] = (d, dh, wm)
    cols = {k: np.full(len(lab), np.nan) for k in ["n1_amp_uv", "base_sd_uv", "winmin_uv", "winmin_odd_uv", "winmin_even_uv"]}
    det = {k: np.zeros(len(lab), bool) for k in ["n1_detected", "n1_detected_odd", "n1_detected_even"]}
    for i, (rid, p, ch) in enumerate(zip(lab.run_id, lab.stim_pair, lab.channel)):
        v = vals.get((rid, p))
        c = net.ci.get(ch, -1)
        if v is None or c < 0:
            continue
        d, dh, wm = v
        det["n1_detected"][i], det["n1_detected_odd"][i], det["n1_detected_even"][i] = d["detected"][c], dh[0]["detected"][c], dh[1]["detected"][c]
        cols["n1_amp_uv"][i], cols["base_sd_uv"][i] = d["amp_uv"][c], d["sd_uv"][c]
        cols["winmin_uv"][i], cols["winmin_odd_uv"][i], cols["winmin_even_uv"][i] = wm[0][c], wm[1][c], wm[2][c]
    keep = ["run_id", "subject", "stim_pair", "channel", "n_trials", "dist_mm", "current_ma"]
    out = lab[keep].copy().reset_index(drop=True)
    for k, v in {**det, **cols}.items():
        out[k] = v
    return out


def segment_plan(geo: dict, amount: str) -> list[tuple[dict, pd.DataFrame]]:
    """每个 run：(run, 段表)。amount ∈ {real, x5, rest}。"""
    out = []
    for k, run in enumerate(geo["runs"]):
        seg = run["seg"]
        reps = 5 if amount == "x5" else 1
        tabs = [seg.assign(start=seg.start + r * OFFSET, stop=seg.stop + r * OFFSET) for r in range(reps)]
        if amount == "rest" and k == 0:
            owners = sorted(seg.owner_pair.unique())
            L = int(60 * SF)
            rest = pd.DataFrame(dict(pulse_idx=-1, chunk=np.arange(10), start=8 * OFFSET + np.arange(10) * 2 * L,
                                     owner_pair=[owners[i % len(owners)] for i in range(10)], next_pair=""))
            rest["stop"] = rest.start + L
            rest["length_s"] = 60.0
            rest["run_id"] = run["run_id"]
            tabs.append(rest[seg.columns])
        out.append((run, pd.concat(tabs, ignore_index=True)))
    return out


def sim_observation(net: Network, geo: dict, cfg_obs: dict, amount: str, rng, batch: int = 48) -> tuple[list, list]:
    """→ (ObsPool 用的累加量列表, LagPool 用的累加量列表)。按长度分批模拟、立即累加、丢弃原始信号。"""
    accs, lags = [], []
    for run, seg in segment_plan(geo, amount):
        chans = [c for c in run["chans"] if c in net.ci]
        picks = [net.ci[c] for c in chans]
        seg = seg.assign(n=seg.stop - seg.start).sort_values("n", kind="stable")
        for i in range(0, len(seg), batch):
            s = seg.iloc[i:i + batch]
            ys = net.spontaneous(s.n.to_numpy(), rng)
            rd = ArrayReader({int(a): y for a, y in zip(s.start, ys)})
            tab = s.drop(columns="n")
            accs.append(obs.owner_accumulators(rd, chans, picks, tab, SF, cfg_obs))
            lags.append(lr.owner_lag_accumulators(rd, chans, picks, tab, SF, cfg_obs))
    return accs, lags


def eval_units(lab_sim: pd.DataFrame, geo: dict, cfg: dict, pool_owners=()):
    """与 scripts/p206_eval.load_subject 逐行相同的评估集与折（标签换成模拟值）。"""
    el = geo["el"]
    thr = fo.adjacency_threshold(el[["x", "y", "z"]].to_numpy(float), cfg["folds"]["adjacent_factor"])
    keep = fo.eval_mask(lab_sim, el, thr)
    u = lab_sim[keep & np.isfinite(lab_sim.dist_mm) & lab_sim.winmin_uv.notna()].reset_index(drop=True)
    pairs = sorted(set(u.stim_pair) | set(pool_owners))
    fold_of = fo.assign_folds(pairs, cfg["folds"]["k"], cfg["folds"]["seed"])
    return u, fold_of


def amp_target(winmin_uv) -> np.ndarray:                # 与 p205b_amplitude.py / p206_eval.amp_target 相同
    return np.log(np.maximum(-np.asarray(winmin_uv, float), 1.0))


SETS_ALL = ["B0", "B0+B2", "B3", "B0+B4", "B3+B4", "B0+B4pw"]
FS = {**bl.FEATURE_SETS, "B0+B4": ["B0", "B4"], "B3+B4": ["B0", "B1", "B2", "B4"], "B0+B4pw": ["B0", "B4pw"]}
MAIN, SECOND = "spearman_amp_resp", "spearman_amp_within_pair"


def evaluate(net: Network, geo: dict, lab_sim: pd.DataFrame, cfg: dict, sets: list[str], accs=None, lags=None,
             extra_blocks=None, shares: bool = True) -> tuple[dict, list[dict]]:
    """一名虚拟患者：评估集与折（同 P205b）→ 题 B 的 cv_predict（同一预测头）→ 指标；另算神谕 O、上限、N1 出现率、P211 份额。
    extra_blocks(units, allowed) → {块名: 数组}（第二阶段的 M-VAR / M-NN 用），与 B4 的块合并。返回 (info, rows)。"""
    import warnings
    pool = bl.ObsPool(accs) if accs else None
    lp = lr.LagPool(lags) if lags else None
    u, fold_of = eval_units(lab_sim, geo, cfg, pool.owners if pool else ())
    info = dict(subject=geo["sub"], n_units=len(u), n1_rate=float(u.n1_detected.mean()) if len(u) else np.nan,
                scale=net.scale)
    n_ne = len(set(fold_of[p] for p in u.stim_pair.unique()))
    if n_ne < cfg["folds"].get("min_nonempty_folds", cfg["folds"]["k"]):
        return {**info, "note": f"不可评估：非空折 {n_ne}"}, []
    r = u[u.n1_detected.astype(bool)].reset_index(drop=True)
    cb = {**cfg["baselines"], **cfg["amplitude"]}
    if len(r) < cb["min_units"]:
        return {**info, "note": f"有 N1 的单位太少（{len(r)}）"}, []
    r = r.assign(amp_log=amp_target(r.winmin_uv))

    def extra(units, allowed):
        out = {}
        if lp is not None:
            out.update(lp.blocks(units, allowed))
        if extra_blocks is not None:
            out.update(extra_blocks(units, allowed))
        return out

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        pr, _ = bl.cv_predict(r, fold_of, pool, sets, cb, target="amp_log", task="reg", source=u, feature_sets=FS,
                              extra=extra if (lp is not None or extra_blocks is not None) else None)
    wpm = cfg["p206"]["within_pair_min"]
    rows = []

    def add(model, fs, pred):
        rows.append(dict(subject=geo["sub"], model=model, feature_set=fs, metric=MAIN, value=bl.safe_spearman(r.amp_log, pred)))
        rows.append(dict(subject=geo["sub"], model=model, feature_set=fs, metric=SECOND,
                         value=fm.within_pair_spearman(r, r.amp_log, pred, wpm)[0]))

    rows.append(dict(subject=geo["sub"], model="ceiling", feature_set="split_half", metric=MAIN,
                     value=bl.safe_spearman(r.winmin_odd_uv, r.winmin_even_uv)))
    rows.append(dict(subject=geo["sub"], model="ceiling", feature_set="split_half", metric=SECOND,
                     value=fm.within_pair_spearman(r, r.winmin_odd_uv, r.winmin_even_uv, wpm)[0]))
    for s in sets:
        add("base", s, pr[s])
    up = sorted(r.stim_pair.unique())
    O = net.oracle(up)
    pi = {p: i for i, p in enumerate(up)}
    add("oracle", "O", np.array([O[pi[p], net.ci[c]] for p, c in zip(r.stim_pair, r.channel)]))
    info.update(note="", n_resp=len(r))
    if shares:
        import p211_variance as p211                     # scripts/ 在 sys.path 上（脚本入口负责）
        g = r.assign(p_B0=pr["B0"], p_B3=pr["B3"] if "B3" in pr else pr["B0"])
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)              # P211 留一均值在只有 1 个单位的组上除 0（与真实数据相同）
            main = [x for x in p211.subject_rows(g) if x["variant"] == "main" and x["bin"] == "all"][0]
        for k in ["share_pair", "share_recv", "share_additive", "share_interaction", "share_B3", "S"]:
            if k in main:
                info[k] = main[k]
    return info, rows
