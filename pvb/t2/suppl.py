"""C 组 T2 补充实验（docs/15 第 7 节 🔒 2026-12-08：P214 数据量曲线、P215-T2 重叠、P4 敏感性）共用的读取、变体与抽样。

实现选择写在 docs/15c 第 0 节（在算任何数字之前）。与 scripts/p206_eval.load_subject 的关系：variant=None 时逐行相同
（同一评估集、同一观测池、同一折）；变体只改一处：
  n1tight / n1loose  用 P202 已存的 n1_amp_uv、base_sd_uv 按新的 thresh_sd 重判 n1_detected（k = 3.4 时与已存的逐行相同，断言）
  distnear           B0 的距离改为记录电极到较近的刺激电极的 MNI 欧氏距离（评估集不变）
  tail25 / tail30    观测池（B2）与模型表征换成 data/t2/d5/p4/tail{25,30}/ 下按新 T_tail 重算的版本；
                     **折仍按默认观测池的 owner 划分**（新 T_tail 下个别刺激对可能没有观测段，折不能因此改变）
P214 的抽样 keep_pairs：每个折内按刺激对抽 ceil(frac · n) 个（≥ 1），种子 = (seed, crc32(患者名))；
没抽中的刺激对在训练里当它不存在（baselines.cv_predict 的 keep_pairs）。
"""
from __future__ import annotations

import glob
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from pvb.t2 import baselines as bl, folds as fo

N1_K = {"n1tight": 3.9, "n1loose": 2.9}
TAIL_DIR = {"tail25": "t2/d5/p4/tail25", "tail30": "t2/d5/p4/tail30"}
TAIL_S = {"tail25": 2.5, "tail30": 3.0}
VARIANTS = ["n1tight", "n1loose", "distnear", "tail25", "tail30"]
PRETRAINED = ["brainbert", "popt", "mvpformer_s", "mvpformer_m", "chronos", "moment"]


def amp_target(winmin_uv) -> np.ndarray:                # 与 p205b_amplitude.py / p206_eval.py 相同
    return np.log(np.maximum(-np.asarray(winmin_uv, float), 1.0))


def relabel_n1(lab: pd.DataFrame, k: float, n1: dict) -> np.ndarray:
    """P202 的判定（pvb/t2/ccep.detect_n1）在已存的峰幅度与 SD 上重做：amp < 0、|amp| ≥ k × max(SD, 下限)、|amp| ≤ 上限。"""
    a = lab.n1_amp_uv.to_numpy(float)
    sd = np.maximum(lab.base_sd_uv.to_numpy(float), n1["sd_floor_uv"])
    with np.errstate(invalid="ignore"):
        return np.isfinite(a) & (a < 0) & (np.abs(a) >= k * sd) & (np.abs(a) <= n1["max_abs_uv"])


def nearest_stim_dist(units: pd.DataFrame, el: pd.DataFrame) -> np.ndarray:
    """记录电极到较近的那个刺激电极的 MNI 欧氏距离（mm）。el 以电极名为索引、含 x / y / z。"""
    xyz = el[["x", "y", "z"]]
    e = units.stim_pair.str.split("-", n=1, expand=True)
    R = xyz.reindex(units.channel.to_numpy()).to_numpy(float)
    d1 = np.linalg.norm(R - xyz.reindex(e[0].to_numpy()).to_numpy(float), axis=1)
    d2 = np.linalg.norm(R - xyz.reindex(e[1].to_numpy()).to_numpy(float), axis=1)
    return np.fmin(d1, d2)


def _owners(files: list[str]) -> set:
    out = set()
    for f in files:
        with np.load(f, allow_pickle=False) as z:
            out |= set(z["owners"].tolist())
    return out


def load_subject(sub: str, cfg: dict, data: Path, variant: str | None = None):
    """→ u（P205 评估集）、pool（B2 观测池）、pairs、fold_of。variant=None 时与 p206_eval.load_subject 逐行相同。"""
    lab = pd.read_parquet(data / cfg["labels_dir"] / f"{sub}_labels.parquet")
    obs0 = data / "t2" / "d5" / "observation"
    el = pd.read_parquet(obs0 / f"{sub}_electrodes.parquet").set_index("NAME")
    if variant in N1_K:
        same = relabel_n1(lab, cfg["n1"]["thresh_sd"], cfg["n1"]) == lab.n1_detected.astype(bool).to_numpy()
        assert same.all(), f"{sub}: k = {cfg['n1']['thresh_sd']} 的重判与 P202 不一致（{(~same).sum()} 行）"
        lab = lab.assign(n1_detected=relabel_n1(lab, N1_K[variant], cfg["n1"]))
    thr = fo.adjacency_threshold(el[["x", "y", "z"]].to_numpy(float), cfg["folds"]["adjacent_factor"])
    keep = fo.eval_mask(lab, el, thr)
    u = lab[keep & np.isfinite(lab.dist_mm) & lab.winmin_uv.notna()].reset_index(drop=True)
    if variant == "distnear":
        u = u.assign(dist_mid_mm=u.dist_mm, dist_mm=nearest_stim_dist(u, el))
    files0 = sorted(glob.glob(str(obs0 / sub / "*_obs.npz")))
    obs_dir = data / TAIL_DIR[variant] / "observation" if variant in TAIL_DIR else obs0
    files = sorted(glob.glob(str(obs_dir / sub / "*_obs.npz")))
    pool = bl.ObsPool([dict(np.load(f, allow_pickle=False)) for f in files]) if files else None
    owners0 = (set(pool.owners) if pool else set()) if obs_dir == obs0 else _owners(files0)
    pairs = sorted(set(u.stim_pair) | owners0)
    fold_of = fo.assign_folds(pairs, cfg["folds"]["k"], cfg["folds"]["seed"])
    if pool is not None:                                # T_tail 变长只会让观测段变短、owner 变少，不会多出 owner
        extra = set(pool.owners) - set(fold_of)
        assert not extra, f"{sub}: 变体观测池有默认池没有的 owner {sorted(extra)[:3]}"
    return u, pool, pairs, fold_of


def evaluable(u: pd.DataFrame, fold_of: dict, cfg: dict) -> tuple[bool, str]:
    n_ne = len(set(fold_of[p] for p in u.stim_pair.unique()))
    min_ne = cfg["folds"].get("min_nonempty_folds", cfg["folds"]["k"])
    return (n_ne >= min_ne), f"非空折 {n_ne} < {min_ne}"


def resp_units(u: pd.DataFrame) -> pd.DataFrame:
    r = u[u.n1_detected.astype(bool)].reset_index(drop=True)
    return r.assign(amp_log=amp_target(r.winmin_uv))


def fm_dir(cfg: dict, data: Path, model: str, variant: str | None = None) -> Path:
    return data / (TAIL_DIR[variant] + "/fm" if variant in TAIL_DIR else cfg["p206"]["fm_dir"]) / model


def keep_pairs(pairs: list[str], fold_of: dict, frac: float, seed: int, sub: str) -> set | None:
    """P214：每个折内抽 ceil(frac · n) 个刺激对（≥ 1）。frac ≥ 1 → None（全部）。"""
    if frac >= 1:
        return None
    rng = np.random.default_rng([int(seed), zlib.crc32(sub.encode())])
    keep: set = set()
    for f in sorted({fold_of[p] for p in pairs}):
        ps = sorted(p for p in pairs if fold_of[p] == f)
        n = max(1, int(np.ceil(frac * len(ps))))
        keep |= set(rng.choice(ps, n, replace=False).tolist())
    return keep


def r2(y, s) -> float:
    """交叉验证 R²（外层预测拼接）：1 − SSE / SST。"""
    y, s = np.asarray(y, float), np.asarray(s, float)
    ok = np.isfinite(y) & np.isfinite(s)
    if ok.sum() < 3:
        return float("nan")
    sst = float(((y[ok] - y[ok].mean()) ** 2).sum())
    return float(1 - ((y[ok] - s[ok]) ** 2).sum() / sst) if sst > 0 else float("nan")
