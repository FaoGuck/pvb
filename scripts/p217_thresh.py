#!/usr/bin/env python
"""P217 ②：N1 阈值 ±0.5 SD 下重算 P211 方差分解（docs/21 第 6.2 节 🔒 2026-12-14；只报告份额与 CI，没有判据）。

阈值一变，“响应电极”集合就变，P205b 的折外 B0 / B3 预测要在新集合上重算。每名患者（P205b 的 74 名）：
  1. pvb/t2/suppl.load_subject(variant)：P4 的 n1tight / n1loose 重判（thresh_sd 3.4 → 3.9 / 2.9，用 P202 已存的峰幅度与 SD；
     k = 3.4 的重判与已存标签逐行相同，那里有断言）；评估集、折、观测池与 P205b 相同
  2. 可评估规则与 P205b 相同（非空折、有 N1 的单位 ≥ min_units）
  3. bl.cv_predict(…, ["B0", "B3"], target="amp_log", task="reg", source=u)：与 P205b 同一预测头、同一 α 网格
  4. p211_variance.subject_rows：方差分解（主分析、距离分段、三个敏感性）原样复用
  5. 组水平：患者中位数 + 自助 95 % CI（B = 10000、种子 0，与 p211 相同；中位数用排序实现，本机 np.median 会访问冲突）
自检：k = 3.4（variant=None）时 ①p_B0 / p_B3 与 P205b preds.parquet；②逐患者份额与 P211 subjects.tsv；③组中位数与 CI 与
P211 group.tsv —— 单位集合、NaN 位置相同，数值最大差 ≤ 1e-9（12-15 实测约 1e-12：P205b 在云上 Linux 算，本机 BLAS 舍入不同，
做不到严格逐位）。任何一项不过 → 报错退出，不写阈值变体结果。
本地只读分析（PowerShell：& D:\\miniconda\\envs\\sleep_staging\\python.exe -X utf8 scripts/p217_thresh.py）。
输出：$PRJ_OUT/summary/p217_subjects.tsv、p217_group.csv、p217_thresh.md
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

CODE = Path(os.environ.get("PRJ_CODE", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(CODE))
from pvb.t2 import baselines as bl, suppl as sp  # noqa: E402

P205B = "runs/P205b_amplitude_d5/20261127-0808_b0df3a4"
P211 = "runs/P211_variance_d5/20261203-2237_3deff7e"
VARIANTS = {"k3.4": None, "k2.9": "n1loose", "k3.9": "n1tight"}


def _p211():
    spec = importlib.util.spec_from_file_location("p211_variance", CODE / "scripts" / "p211_variance.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def run_one(sub: str, cfg: dict, data: str, vname: str):
    t0 = time.time()
    variant = VARIANTS[vname]
    cb = {**cfg["baselines"], **cfg["amplitude"]}
    u, pool, pairs, fold_of = sp.load_subject(sub, cfg, Path(data), variant)
    info = dict(subject=sub, thresh=vname, n_units=len(u))
    ok, why = sp.evaluable(u, fold_of, cfg)
    if not ok:
        return info | {"note": f"不可评估：{why}"}, None, []
    r = sp.resp_units(u)
    info["n_resp"] = len(r)
    if len(r) < cb["min_units"]:
        return info | {"note": f"有 N1 的单位 < {cb['min_units']}"}, None, []
    pred, _ = bl.cv_predict(r, fold_of, pool, ["B0", "B3"], cb, target="amp_log", task="reg", source=u)
    g = r.assign(p_B0=pred["B0"], p_B3=pred["B3"])
    rows = [dict(thresh=vname, **x) for x in _p211().subject_rows(g)]
    keep = ["subject", "run_id", "stim_pair", "channel", "p_B0", "p_B3"]
    return info | {"seconds": round(time.time() - t0, 1)}, g[keep], rows


def boot_median(v: np.ndarray, B: int = 10000, seed: int = 0) -> tuple[float, float, float]:
    """与 p211_variance.boot_median 相同的抽样与统计量，只是中位数 / 分位数用排序实现。"""
    v = v[np.isfinite(v)]
    n = len(v)
    if n < 3:
        return (np.nan,) * 3
    rng = np.random.default_rng(seed)
    S = np.sort(v[rng.integers(0, n, (B, n))], axis=1)
    bs = S[:, n // 2] if n % 2 else 0.5 * (S[:, n // 2 - 1] + S[:, n // 2])
    return med(v), pct(bs, 0.025), pct(bs, 0.975)


def med(x) -> float:
    x = np.sort(np.asarray(x, float)); n = len(x)
    return float(x[n // 2]) if n % 2 else float(0.5 * (x[n // 2 - 1] + x[n // 2]))


def pct(x, q) -> float:
    x = np.sort(np.asarray(x, float))
    pos = (len(x) - 1) * q
    lo = int(np.floor(pos)); hi = min(lo + 1, len(x) - 1)
    return float(x[lo] + (x[hi] - x[lo]) * (pos - lo))


def group_table(T: pd.DataFrame, shares: list[str]) -> pd.DataFrame:
    G = []
    for (th, var, b), h in T.groupby(["thresh", "variant", "bin"], sort=False):
        for k in shares + ["S"]:
            md, lo, hi = boot_median(h[k].to_numpy(float))
            G.append(dict(thresh=th, variant=var, bin=b, quantity=k, n=int(np.isfinite(h[k]).sum()), median=md, ci_lo=lo, ci_hi=hi))
    return pd.DataFrame(G)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/datasets/p_d5_ds004080.yaml")
    ap.add_argument("--procs", type=int, default=6)
    ap.add_argument("--subjects", default="")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(CODE / a.config, encoding="utf-8"))
    out = Path(os.environ["PRJ_OUT"]); data = os.environ["PRJ_DATA"]
    P5 = pd.read_parquet(out / P205B / "preds.parquet")
    subs = [s for s in a.subjects.split(",") if s] or yaml.safe_load(open(out / P205B / "config.yaml", encoding="utf-8"))["_subjects"]
    p211 = _p211()
    info, preds, rows = [], {}, []
    with ProcessPoolExecutor(max_workers=a.procs) as ex:
        futs = {ex.submit(run_one, s, cfg, data, v): (s, v) for v in VARIANTS for s in subs}
        for fu in as_completed(futs):
            s, v = futs[fu]
            i, p, r = fu.result()                       # 不容错：自检要求每名患者都算出来
            info.append(i); rows += r
            if p is not None:
                preds[(v, s)] = p
            print(f"{v} {s} n_resp={i.get('n_resp')} {i.get('note', '')} {i.get('seconds', '')}", flush=True)
    I = pd.DataFrame(info).sort_values(["thresh", "subject"])
    T = pd.DataFrame(rows).sort_values(["thresh", "subject"], kind="stable").reset_index(drop=True)   # 自助按下标抽 → 患者顺序要与 P211 相同
    # ---- 自检：k = 3.4 与原结果逐位一致 ----
    key = ["subject", "run_id", "stim_pair", "channel"]
    Q = pd.concat([preds[k] for k in preds if k[0] == "k3.4"])
    m = P5.merge(Q, on=key, how="outer", suffixes=("_o", "_n"), indicator=True, validate="one_to_one")
    assert (m._merge == "both").all(), f"单位集合不同：{m._merge.value_counts().to_dict()}"
    TOL, diffs = 1e-9, {}
    def chk(name, x, y):                                # 云上 Linux 与本机 BLAS 舍入不同 → 只能做到 ~1e-12，不是逐位
        x, y = np.asarray(x, float), np.asarray(y, float)
        assert (np.isnan(x) == np.isnan(y)).all(), f"{name}：NaN 位置不同"
        dmax = float(np.nanmax(np.abs(x - y))) if np.isfinite(x).any() else 0.0
        assert dmax <= TOL, f"{name} 与原结果不一致（最大差 {dmax:.3g}）"
        diffs[name] = max(diffs.get(name, 0.0), dmax)
    for c in ["p_B0", "p_B3"]:
        chk("P205b " + c, m[c + "_o"], m[c + "_n"])
    S0 = pd.read_csv(out / P211 / "subjects.tsv", sep="\t")
    S1 = T[T.thresh == "k3.4"].drop(columns="thresh")
    j = S0.merge(S1, on=["subject", "variant", "bin"], how="outer", suffixes=("_o", "_n"), indicator=True)
    assert (j._merge == "both").all(), "P211 逐患者行对不上"
    num = [c for c in S0.columns if c not in ("subject", "variant", "bin") and pd.api.types.is_numeric_dtype(S0[c])]
    for c in num:
        chk("P211 逐患者", j[c + "_o"], j[c + "_n"])
    G = group_table(T, p211.SHARES)
    G0 = pd.read_csv(out / P211 / "group.tsv", sep="\t")
    jg = G0.merge(G[G.thresh == "k3.4"], on=["variant", "bin", "quantity"], suffixes=("_o", "_n"))
    assert len(jg) == len(G0)
    for c in ["median", "ci_lo", "ci_hi"]:
        chk("P211 组水平", jg[c + "_o"], jg[c + "_n"])
    dtxt = "；".join(f"{k} 最大差 {v:.1e}" for k, v in diffs.items())
    print("自检通过：" + dtxt, flush=True)
    # ---- 输出 ----
    sm = out / "summary"
    T.to_csv(sm / "p217_subjects.tsv", sep="\t", index=False)
    G.to_csv(sm / "p217_group.csv", index=False)
    I.to_csv(sm / "p217_units.tsv", sep="\t", index=False)
    L = ["# P217 ②：N1 阈值敏感性下的 P211 方差分解（docs/21 第 6.2 节 🔒；只报份额与 CI，无判据）", "",
         f"- P205b {P205B.split('/')[-1]}、P211 {P211.split('/')[-1]}；脚本 scripts/p217_thresh.py",
         f"- 自检（k = 3.4 重算 vs 原结果，容差 1e-9）✅：{dtxt}。不是严格逐位：P205b 在云上 Linux 算、本次在本机 Windows 算，"
         "BLAS 舍入不同；单位集合、NaN 位置、折与 α 选择都相同", "",
         "## 每个阈值的患者数与响应单位数", "", "| 阈值 | 可评估患者 | 响应单位（合计） | 响应单位（患者中位） |", "|---|---|---|---|"]
    for th in VARIANTS:
        h = I[(I.thresh == th) & I.note.isna()] if "note" in I else I[I.thresh == th]
        L.append(f"| {th} | {len(h)} | {int(h.n_resp.sum())} | {med(h.n_resp):.0f} |")
    L += ["", "## 份额（患者中位 [自助 95 % CI]）", "", "| 量 | 段 | " + " | ".join(VARIANTS) + " |", "|---|---|" + "---|" * len(VARIANTS)]
    show = [("main", "all", q) for q in ["share_pair", "share_recv", "share_run", "share_additive", "share_interaction", "share_B3",
                                         "B3_after_additive"]]
    show += [("main", b, "share_interaction") for b in ["0-20", "20-40", "40-inf"]]
    show += [(v, "all", "share_interaction") for v in ["S1_ols_distance", "S2_pairs_ge20", "S3_within_pair"]]
    Gi = G.set_index(["thresh", "variant", "bin", "quantity"])
    for var, b, q in show:
        cells = []
        for th in VARIANTS:
            k = (th, var, b, q)
            cells.append(f"{Gi.loc[k, 'median']:.3f} [{Gi.loc[k, 'ci_lo']:.3f}, {Gi.loc[k, 'ci_hi']:.3f}]（n={int(Gi.loc[k, 'n'])}）"
                         if k in Gi.index and np.isfinite(Gi.loc[k, "median"]) else "—")
        L.append(f"| {q if var == 'main' else var + ' · ' + q} | {b} | " + " | ".join(cells) + " |")
    (sm / "p217_thresh.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
