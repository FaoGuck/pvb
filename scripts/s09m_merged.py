#!/usr/bin/env python
"""S9m：T1 合并主检验（D1 + D4，按数据集分层）。写法在 00 第 14 节 2026-12-02（看 D4 数字之前锁定）。

用法（本地即可，几分钟）:
    PRJ_OUT=D:/proj_LLM/proj/proj_PVB/out python scripts/s09m_merged.py --cfg configs/stats/s09_t1_merged.yaml --variant main
    （--variant sval：D4 用 S_val 的运行；判定只看 main）
输入: $PRJ_OUT/runs/<运行>/metrics.csv、preds.parquet（各数据集的运行写在配置的 datasets.<名>.runs）
输出: $PRJ_OUT/summary/t1m_<variant>_{tests.csv,d4alone.csv,report.md}

做法（与锁定原文一一对应）:
  ②比较族 = 配置的 main（提升 > 0，单侧）+ comparisons（a − b 的提升差，双侧）+ partial（偏 Spearman > 0，单侧）
    = S2R configs/stats/s09_p1.yaml 的原清单去掉 EEGNet；逐被试数值的算法与 scripts/s09_stats.py 完全相同（直接调用它的函数）
  ③每个数据集内对逐被试差值 d 单独排秩（|d| 的秩，d = 0 的被试去掉），T_s = 正号秩和，
    Z = Σ w_s (T_s − E_s) / √(Σ w_s² Var_s)，E_s = n(n+1)/4，Var_s = n(n+1)(2n+1)/24，w_s = 1/(n_s + 1)；
    p = 分层内随机翻转符号 100 000 次（每个比较都用种子 0）的 (#{Z* ≥ Z} + 1)/(B + 1)（单侧）或 |Z*| ≥ |Z|（双侧）；正态近似另列；
    另报合并符号检验（二项，正号个数）
  ④同一目标内 main + comparisons + partial 全部一起 BH-FDR（用置换 p）
  ⑤样本：配置的 exclude（D4 主分析去掉 keep_W3 < 200 的 CON015），判定只看 variant=main
  ⑥D4 单独：中位数、自助 95 % CI（10 000 次）、配对秩二列相关、与 D1 中位数是否同号
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import stats as sst

CODE = Path(os.environ.get("PRJ_CODE", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(CODE))
from pvb.stats import group as gs  # noqa: E402

_spec = importlib.util.spec_from_file_location("s09_stats", CODE / "scripts" / "s09_stats.py")
s09 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(s09)
TARGETS = s09.TARGETS


def stratified_signed_rank(ds: list[np.ndarray], alternative: str, n_flip: int = 100_000, seed: int = 0) -> dict:
    """van Elteren 型分层符号秩检验。ds = 每个数据集的逐被试差值。返回 Z、置换 p、正态 p、各层 n。"""
    ranks, ws, E, V = [], [], 0.0, 0.0
    obs_pos = []
    for d in ds:
        d = np.asarray(d, float)
        d = d[np.isfinite(d) & (d != 0)]
        n = len(d)
        if n == 0:
            continue
        r = sst.rankdata(np.abs(d))
        w = 1.0 / (n + 1)
        ranks.append((r, w))
        obs_pos.append(d > 0)
        E += w * n * (n + 1) / 4
        V += w * w * n * (n + 1) * (2 * n + 1) / 24
    if not ranks or V == 0:
        return {"Z": np.nan, "p": np.nan, "p_norm": np.nan}
    sd = np.sqrt(V)
    z_obs = (sum(w * r[p].sum() for (r, w), p in zip(ranks, obs_pos)) - E) / sd
    rng = np.random.default_rng(seed)
    zs = np.zeros(n_flip)
    for r, w in ranks:
        zs += w * (rng.random((n_flip, len(r))) < 0.5) @ r
    zs = (zs - E) / sd
    if alternative == "greater":
        p = (np.sum(zs >= z_obs - 1e-12) + 1) / (n_flip + 1)
        pn = sst.norm.sf(z_obs)
    else:
        p = (np.sum(np.abs(zs) >= abs(z_obs) - 1e-12) + 1) / (n_flip + 1)
        pn = 2 * sst.norm.sf(abs(z_obs))
    return {"Z": float(z_obs), "p": float(p), "p_norm": float(pn)}


def sign_test(d: np.ndarray, alternative: str) -> tuple[int, int, float]:
    d = d[np.isfinite(d) & (d != 0)]
    k, n = int((d > 0).sum()), len(d)
    return k, n, float(sst.binomtest(k, n, 0.5, alternative=alternative).pvalue) if n else np.nan


def per_dataset_values(M: pd.DataFrame, cfg: dict, ds: str, out: Path, run_map: dict) -> dict:
    """{(kind, a, b, target): Series(subject → d)}，逐被试数值与 s09_stats 相同。"""
    sel = {k: s09.select(M, v) for k, v in cfg["main"].items()}
    # 被试名统一去掉 "sub-" 前缀再比（结果表里是 sub-CON015，配置里写 CON015；12-02 第一次运行因此没排除掉，已修）
    excl = {str(x).removeprefix("sub-") for x in cfg.get("exclude", {}).get(ds, [])}
    def keep(s):
        k = s[~s.index.astype(str).str.removeprefix("sub-").isin(excl)]
        assert len(s) - len(k) == len(excl & set(s.index.astype(str).str.removeprefix("sub-"))), "排除名单没有全部匹配"
        return k
    V = {}
    for lab, S in sel.items():
        for t in TARGETS:
            s = S[S["target"] == t].set_index("subject")["gain"]
            if len(s):
                V[("main", lab, "", t)] = keep(s)
    for a, b in cfg["comparisons"]:
        for t in TARGETS:
            sa = sel[a][sel[a]["target"] == t].set_index("subject")["gain"]
            sb = sel[b][sel[b]["target"] == t].set_index("subject")["gain"]
            j = sa.index.intersection(sb.index)
            if len(j):
                V[("paired", a, b, t)] = keep(sa[j] - sb[j])
    for pc in cfg.get("partial", []):
        ea, eh = cfg["main"][pc["eeg"]], cfg["main"][pc["history"]]
        P = []
        for spec, col in ((ea, "eeg"), (eh, "hist")):
            p = pd.read_parquet(out / "runs" / run_map[spec["exp"]] / "preds.parquet")
            p = p[(p["predictor"] == spec["predictor"]) & (p["target"] == "y_cont") & (p["pca"].astype(str) == str(cfg["pca"]))]
            P.append(p[["subject", "aligned_idx", "y_true", "y_pred"]].rename(columns={"y_pred": col}))
        d = P[0].merge(P[1].drop(columns="y_true"), on=["subject", "aligned_idx"])
        r = d.groupby("subject").apply(lambda g: gs.partial_spearman(g["y_true"].to_numpy(), g["eeg"].to_numpy(),
                                                                    g["hist"].to_numpy()), include_groups=False)
        V[("partial", pc["eeg"], f"| {pc['history']}", "y_cont")] = keep(r)
    return V


def run(cfg: dict, variant: str, out: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    dsets = cfg["variants"][variant]                       # 例如 {d1: d1, d4: d4_sval}
    vals = {}
    for name, key in dsets.items():
        rm = cfg["datasets"][key]["runs"]
        M = s09.load_metrics(out, rm, cfg["pca"])
        vals[name] = per_dataset_values(M, cfg, name, out, rm)
    keys = list(vals["d1"].keys())
    rows, alone = [], []
    for k in keys:
        kind, a, b, t = k
        alt = "two-sided" if kind == "paired" else "greater"
        parts = [vals[n][k].to_numpy() for n in dsets if k in vals[n]]
        st = stratified_signed_rank(parts, alt, cfg.get("n_flip", 100_000), cfg.get("seed", 0))
        allv = np.concatenate(parts)
        kpos, nz, psign = sign_test(allv, alt)
        row = {"kind": kind, "a": a, "b": b, "target": t, "n_total": len(allv), **st,
               "sign_pos": kpos, "sign_n": nz, "p_sign": psign}
        for n in dsets:
            v = vals[n].get(k)
            row[f"n_{n}"] = 0 if v is None else len(v)
            row[f"median_{n}"] = np.nan if v is None or not len(v) else float(np.median(v))
        rows.append(row)
        v4 = vals["d4"].get(k)
        if v4 is not None and len(v4):
            g = gs.summarize(v4.to_numpy(), alt, cfg.get("seed", 0))
            m1 = row["median_d1"]
            alone.append({"kind": kind, "a": a, "b": b, "target": t, "n": g["n"], "median": g["median"],
                          "ci_lo": g["ci_lo"], "ci_hi": g["ci_hi"], "n_pos": g["n_pos"], "r_rb": g["r_rb"],
                          "median_d1": m1, "same_sign_as_d1": bool(np.sign(g["median"]) == np.sign(m1))})
    T = pd.DataFrame(rows)
    T["q"] = np.nan
    for t in TARGETS:
        kk = T["target"] == t
        T.loc[kk, "q"] = gs.bh_fdr(T.loc[kk, "p"].to_numpy())
    return T, pd.DataFrame(alone)


def fmt(x, d=3):
    return "—" if pd.isna(x) else (f"{x:.2g}" if abs(x) < 0.001 and x != 0 else f"{x:.{d}f}")


def report(T, A, cfg, variant, path):
    runs = "；".join(f"{k}: " + ", ".join(f"{e}={r.split('/')[-1]}" for e, r in cfg["datasets"][k]["runs"].items())
                    for k in cfg["variants"][variant].values())
    L = [f"# S9m：T1 合并主检验（D1 + D4，按数据集分层）— {variant}", "",
         f"- 写法：00 第 14 节 2026-12-02（锁定）；排除：{cfg.get('exclude', {})}；判定只看 main", f"- 运行：{runs}",
         f"- 分层符号秩（van Elteren，w = 1/(n+1)）；p = 分层内翻转符号 {cfg.get('n_flip', 100000)} 次；q = 同一目标内全部比较一起 BH-FDR", ""]
    for t in TARGETS:
        L += [f"## {t}", "", "| 类型 | 比较 | n（D1 / D4） | 中位数 D1 / D4 | Z | p | q | p（正态） | 符号检验 |", "|---|---|---|---|---|---|---|---|---|"]
        for _, r in T[T["target"] == t].iterrows():
            lab = r.a if r.kind == "main" else (f"{r.a} − {r.b}" if r.kind == "paired" else f"偏相关 {r.a} {r.b}")
            L.append(f"| {r.kind} | {lab} | {r.n_d1} / {r.n_d4} | {r.median_d1:+.3f} / {r.median_d4:+.3f} | {fmt(r.Z, 2)} | "
                     f"{fmt(r.p)} | {fmt(r.q)} | {fmt(r.p_norm)} | {r.sign_pos}/{r.sign_n}，p={fmt(r.p_sign)} |")
        L.append("")
        L += [f"### D4 单独（{t}）：方向 + 效应量", "", "| 比较 | n | 中位数 [95% CI] | 正 | r | 与 D1 同号 |", "|---|---|---|---|---|---|"]
        for _, r in A[A["target"] == t].iterrows():
            lab = r.a if r.kind == "main" else (f"{r.a} − {r.b}" if r.kind == "paired" else f"偏相关 {r.a} {r.b}")
            L.append(f"| {lab} | {r.n} | {r['median']:+.3f} [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}] | {r.n_pos}/{r.n} | {fmt(r.r_rb, 2)} | "
                     f"{'是' if r.same_sign_as_d1 else '否'} |")
        L.append("")
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cfg", default="configs/stats/s09_t1_merged.yaml")
    ap.add_argument("--variant", default="main")
    ap.add_argument("--out-root", help="默认 $PRJ_OUT")
    args = ap.parse_args()
    out = Path(args.out_root or os.environ["PRJ_OUT"])
    cfg = yaml.safe_load(open(CODE / args.cfg, encoding="utf-8"))
    gs.boot_median_ci.__defaults__ = (cfg.get("n_boot", 10000), 0.95, cfg.get("seed", 0))
    T, A = run(cfg, args.variant, out)
    sd = out / "summary"
    sd.mkdir(parents=True, exist_ok=True)
    pre = f"t1m_{args.variant}"
    T.to_csv(sd / f"{pre}_tests.csv", index=False)
    A.to_csv(sd / f"{pre}_d4alone.csv", index=False)
    report(T, A, cfg, args.variant, sd / f"{pre}_report.md")
    print(f"[S9m] variant={args.variant} tests={len(T)} d4alone={len(A)} → {sd}")


if __name__ == "__main__":
    main()
