#!/usr/bin/env python
"""T1 上限（docs/15d）：D1 / D4 上的 MEP“可达上限”。本地几十秒，只读质控表与已有运行的 metrics.csv。

用法:
    PRJ_OUT=D:/proj_LLM/proj/proj_PVB/out python -X utf8 scripts/t1_ceiling.py --cfg configs/stats/t1_ceiling.yaml
定义（2026-12-09 确认，看数据之前写死，见配置注释）:
    B（主）非因果邻居 oracle：block 内前后各 k 个保留试验（不含自己）的 y_cont 均值 → Spearman（y_cont）/ AUC（y_bin）；
        提升 = 指标 − block 内置换均值（与模型的“提升”同口径）
    A（辅）局部窗口分半信度：w 个试验一窗，窗内奇 / 偶两半均值跨窗口的 Spearman ρ，Spearman–Brown 校正
输出: $PRJ_OUT/summary/t1_ceiling.csv（逐被试 × 方法 × 参数 × 目标）、t1_ceiling_vs_predictors.csv（逐被试对照）、t1_ceiling.md
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import rankdata, spearmanr

CODE = Path(os.environ.get("PRJ_CODE", Path(__file__).resolve().parents[1]))
OUT = Path(os.environ.get("PRJ_OUT", CODE.parent / "out"))
ROOT = CODE.parents[1]                       # D:/proj_LLM/proj
_spec = importlib.util.spec_from_file_location("s09_stats", CODE / "scripts" / "s09_stats.py")
s09 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(s09)


def sub_seed(s: str) -> int:
    return zlib.crc32(s.encode()) % 100003


def block_median_split(y, blocks):         # 与 pvb/probing/cv.py 相同（并列归 0）；这里抄一份免得导入 torch
    out = np.zeros(len(y))
    for b in np.unique(blocks):
        m = blocks == b
        out[m] = (y[m] > np.median(y[m])).astype(float)
    return out


def auc(score, lab):
    pos = lab == 1
    n1, n0 = pos.sum(), (~pos).sum()
    r = rankdata(score)
    return (r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def neighbor_mean(y, blocks, k):
    """每个试验：同 block 内前后各 k 个（不含自己）的均值；没有邻居 → nan。"""
    out = np.full(len(y), np.nan)
    for b in np.unique(blocks):
        idx = np.flatnonzero(blocks == b)
        v = y[idx]
        n = len(v)
        c = np.concatenate([[0.0], np.cumsum(v)])
        i = np.arange(n)
        lo, hi = np.maximum(i - k, 0), np.minimum(i + k, n - 1)
        cnt = hi - lo                                # 窗内个数 − 自己
        s = c[hi + 1] - c[lo] - v
        with np.errstate(invalid="ignore", divide="ignore"):
            out[idx] = np.where(cnt > 0, s / np.maximum(cnt, 1), np.nan)
    return out


def oracle_metrics(y, blocks, k):
    pred = neighbor_mean(y, blocks, k)
    ok = ~np.isnan(pred)
    yb = block_median_split(y, blocks)
    return spearmanr(y[ok], pred[ok])[0], auc(pred[ok], yb[ok]), int(ok.sum())


def shuffle_in_blocks(y, blocks, rng):
    z = y.copy()
    for b in np.unique(blocks):
        idx = np.flatnonzero(blocks == b)
        z[idx] = y[rng.permutation(idx)]
    return z


def sb(r):
    return 2 * r / (1 + r) if r > 0 else r


def split_half(y, blocks, w, rng=None):
    """返回 (ρ, SB, 窗口数)。rng=None → 奇 / 偶位次；否则每窗随机各取一半。"""
    wins = []
    for b in np.unique(blocks):
        v = y[blocks == b]
        nw = len(v) // w
        if nw:
            wins.append(v[: nw * w].reshape(nw, w))
    if not wins or sum(len(x) for x in wins) < 3:
        return np.nan, np.nan, sum(len(x) for x in wins)
    W = np.vstack(wins)                                   # (窗口数, w)，逐窗一次算完（逐个 .mean() 在本机 numpy 上会崩）
    if rng is None:
        a, b_ = W[:, 0::2].mean(axis=1), W[:, 1::2].mean(axis=1)
    else:
        order = np.argsort(rng.random(W.shape), axis=1)
        S = np.take_along_axis(W, order, axis=1)
        a, b_ = S[:, : w // 2].mean(axis=1), S[:, w // 2:].mean(axis=1)
    r = spearmanr(a, b_)[0]
    return r, sb(r), len(W)


def boot_ci(v, n_boot, rng):
    v = np.asarray(v, float)
    v = v[~np.isnan(v)]
    bs = np.median(rng.choice(v, (n_boot, len(v)), replace=True), axis=1)
    return np.median(v), np.quantile(bs, 0.025), np.quantile(bs, 0.975)


def run_subject(qc_dir, sub, cfg):
    q = pd.read_parquet(qc_dir / f"sub-{sub}_qc.parquet")
    q = q[q[cfg["keep_column"]].astype(bool)].sort_values("aligned_idx")
    y = q[cfg["column"]].to_numpy(float)
    blocks = q["block"].to_numpy()
    rows = []
    rng = np.random.default_rng(int(cfg["seed"]) * 100003 + sub_seed(sub))
    oc = cfg["oracle"]
    nulls = [shuffle_in_blocks(y, blocks, rng) for _ in range(oc["n_perm"])]   # 同一被试各 k 共用同一组置换
    for k in [oc["k_main"]] + list(oc["k_extra"]):
        rho, a, n = oracle_metrics(y, blocks, k)
        null = np.array([oracle_metrics(z, blocks, k)[:2] for z in nulls])
        for tgt, val, nv in (("y_cont", rho, null[:, 0]), ("y_bin", a, null[:, 1])):
            rows.append(dict(subject=sub, method="B_oracle", param=f"k={k}", main=k == oc["k_main"], target=tgt,
                             metric="spearman" if tgt == "y_cont" else "auc", value=val, null_mean=nv.mean(),
                             gain=val - nv.mean(), p_perm=(1 + (nv >= val).sum()) / (1 + len(nv)), n=n,
                             n_trials=len(y), n_blocks=len(np.unique(blocks))))
    sh = cfg["split_half"]
    for w in [sh["w_main"]] + list(sh["w_extra"]):
        r, s, nw = split_half(y, blocks, w)
        rr = np.array([split_half(y, blocks, w, rng)[:2] for _ in range(sh["n_random"])])
        rows.append(dict(subject=sub, method="A_split_half", param=f"w={w}", main=w == sh["w_main"], target="y_cont",
                         metric="spearman_rho", value=r, sb=s, rho_random=np.nanmean(rr[:, 0]),
                         sb_random=np.nanmean(rr[:, 1]), n=nw, n_trials=len(y), n_blocks=len(np.unique(blocks))))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", default="configs/stats/t1_ceiling.yaml")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(CODE / a.cfg if not Path(a.cfg).is_absolute() else a.cfg, encoding="utf-8"))
    rows = []
    for ds, d in cfg["datasets"].items():
        qc_dir = (ROOT / d["qc_dir"]).resolve()
        subs = sorted(p.name[4:-11] for p in qc_dir.glob("sub-*_qc.parquet"))
        assert subs, f"{ds}: {qc_dir} 下没有质控表"
        for s in subs:
            r = run_subject(qc_dir, s, cfg)
            for x in r:
                x["dataset"] = ds
                x["excluded"] = s in d["exclude"]
            rows += r
    R = pd.DataFrame(rows)
    R["subject"] = "sub-" + R["subject"]
    (OUT / "summary").mkdir(parents=True, exist_ok=True)
    R.to_csv(OUT / "summary" / "t1_ceiling.csv", index=False)

    # ---- 对照：合并主检验的同一批运行 ----
    sc = yaml.safe_load(open(CODE / cfg["compare"]["stats_cfg"], encoding="utf-8"))
    var = sc["variants"][cfg["compare"]["variant"]]
    C = []
    for ds in ("d1", "d4"):
        M = s09.load_metrics(OUT, sc["datasets"][var[ds]]["runs"], sc["pca"])
        for pname in cfg["compare"]["predictors"]:
            ps = s09.select(M, sc["main"][pname]).groupby(["subject", "target"], as_index=False)[["value", "gain"]].mean()
            ps["dataset"], ps["predictor"] = ds, pname
            C.append(ps)
    C = pd.concat(C, ignore_index=True)
    C["subject"] = "sub-" + C["subject"].astype(str).str.removeprefix("sub-")   # D1 运行里被试名不带 sub-
    Rin = R[~R["excluded"]]
    C = C[~C["subject"].str.removeprefix("sub-").isin(sum((d["exclude"] for d in cfg["datasets"].values()), []))]
    Bm = Rin[(Rin["method"] == "B_oracle") & Rin["main"]][["dataset", "subject", "target", "value", "gain"]].copy()
    Bm["predictor"] = "ceiling_B_k5"
    V = pd.concat([C[["dataset", "subject", "target", "predictor", "value", "gain"]], Bm], ignore_index=True)
    V.to_csv(OUT / "summary" / "t1_ceiling_vs_predictors.csv", index=False)

    # ---- 核对：保留试验数与合并主检验的运行一致 ----
    chk = []
    for ds in ("d1", "d4"):
        M = s09.load_metrics(OUT, {"E110": sc["datasets"][var[ds]]["runs"]["E110"]}, sc["pca"])
        n_run = M[M["predictor"] == "prev1"].assign(subject=lambda d: "sub-" + d["subject"].astype(str).str.removeprefix("sub-")).groupby("subject")["n_trials"].first()
        n_me = Rin[Rin["dataset"] == ds].groupby("subject")["n_trials"].first()
        j = pd.concat([n_run.rename("run"), n_me.rename("me")], axis=1).dropna()
        chk.append((ds, len(j), int((j["run"] != j["me"]).sum())))

    # ---- 报告 ----
    rng = np.random.default_rng(cfg["seed"])
    L = ["# T1 上限（docs/15d；`scripts/t1_ceiling.py`）", "",
         "定义见 `configs/stats/t1_ceiling.yaml`。B = 非因果邻居 oracle（主），A = 局部窗口分半信度 + SB（辅）。"
         "中位数后括号为被试 bootstrap 95% CI。D4 不含 CON015。", "",
         "核对（保留试验数与合并主检验 E110 运行一致）：" + "；".join(f"{d} {n} 人，不一致 {k}" for d, n, k in chk), "",
         "## B 非因果邻居 oracle", "",
         "| 数据集 | 参数 | 目标 | n | 指标中位数 | 提升中位数（相对置换） | 置换 p<0.05 人数 |", "|---|---|---|---|---|---|---|"]
    for (ds, prm, tg), g in Rin[Rin["method"] == "B_oracle"].groupby(["dataset", "param", "target"], sort=False):
        m, lo, hi = boot_ci(g["value"], cfg["n_boot"], rng)
        gm, glo, ghi = boot_ci(g["gain"], cfg["n_boot"], rng)
        L.append(f"| {ds} | {prm} | {tg} | {len(g)} | {m:.3f} ({lo:.3f}–{hi:.3f}) | {gm:+.3f} ({glo:+.3f}–{ghi:+.3f}) | {(g['p_perm'] < 0.05).sum()} |")
    L += ["", "## A 局部窗口分半信度（y_cont）", "",
          "| 数据集 | 参数 | n | 窗口数中位 | ρ 中位数 | SB 中位数 | 随机分半 SB 中位数 |", "|---|---|---|---|---|---|---|"]
    for (ds, prm), g in Rin[Rin["method"] == "A_split_half"].groupby(["dataset", "param"], sort=False):
        m, lo, hi = boot_ci(g["value"], cfg["n_boot"], rng)
        sm, slo, shi = boot_ci(g["sb"], cfg["n_boot"], rng)
        L.append(f"| {ds} | {prm} | {len(g)} | {g['n'].median():.0f} | {m:.3f} ({lo:.3f}–{hi:.3f}) | {sm:.3f} ({slo:.3f}–{shi:.3f}) | {g['sb_random'].median():.3f} |")
    L += ["", "## 与合并主检验预测器对照（同被试，中位数）", "",
          "| 数据集 | 目标 | 预测器 | 指标中位数 | 提升中位数 |", "|---|---|---|---|---|"]
    for (ds, tg), g in V.groupby(["dataset", "target"]):
        for pn, h in g.groupby("predictor", sort=False):
            L.append(f"| {ds} | {tg} | {pn} | {h['value'].median():.3f} | {h['gain'].median():+.3f} |")
    L += ["", "## 逐被试（B k=5 与 prev1、classical_W4 的提升，y_cont）", "",
          "| 数据集 | 被试 | 试验数 | 上限 B 指标 | 上限 B 提升 | prev1 提升 | classical_W4 提升 | A SB(w=10) |", "|---|---|---|---|---|---|---|---|"]
    P = V[V["target"] == "y_cont"].pivot_table(index=["dataset", "subject"], columns="predictor", values="gain")
    Bv = Bm[Bm["target"] == "y_cont"].set_index(["dataset", "subject"])["value"]
    A10 = Rin[(Rin["method"] == "A_split_half") & Rin["main"]].set_index(["dataset", "subject"])
    for (ds, s), r in P.iterrows():
        L.append(f"| {ds} | {s} | {A10.loc[(ds, s), 'n_trials']} | {Bv[(ds, s)]:.3f} | {r['ceiling_B_k5']:+.3f} | {r['prev1']:+.3f} | "
                 f"{r['classical_W4']:+.3f} | {A10.loc[(ds, s), 'sb']:.3f} |")
    ex = R[R["excluded"] & (R["method"] == "B_oracle") & R["main"]]
    if len(ex):
        L += ["", "单列（不进汇总）：" + "；".join(f"{r.subject} {r.target} {r.value:.3f}（提升 {r.gain:+.3f}，n={r.n_trials}）" for r in ex.itertuples())]
    (OUT / "summary" / "t1_ceiling.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print("SUMMARY_T1CEIL", "；".join(f"{d}:{n}人 不一致{k}" for d, n, k in chk))


if __name__ == "__main__":
    main()
