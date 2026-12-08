#!/usr/bin/env python
"""P119 / P119b / P123 / P215-T1 的组水平汇总（docs/15 第 6.3、7 节，2026-12-08 锁定）。本地即可，几分钟。

用法：PRJ_OUT=D:/proj_LLM/proj/proj_PVB/out PRJ_DATA=D:/proj_LLM/proj/proj_PVB/data \
      python scripts/p119_stats.py --cfg configs/stats/p119_t1sup.yaml
输出：$PRJ_OUT/summary/p119_{tests.csv, curve.csv, seq.csv, overlap_readout.csv, overlap_varpart.csv, desc_phase.csv, report.md}

统计（照 12-02 合并主检验，scripts/s09m_merged.py 的函数直接调用）：
  逐被试提升 = 指标 − 置换零分布均值；组水平 = 按数据集分层的符号秩（van Elteren，w = 1/(n+1)），分层内翻转符号 100 000 次（种子 0）；
  D4 主分析排除 CON015；D4 单独报中位数与自助 95 % CI
P119 族（每个目标一族，BH-FDR，4 项）：①P2、P4 的提升 > 0（单侧）；②P5 − prev1 > 0（单侧，6.3 原文“> 0”）；③P4 − classical_W1（双侧）
     族外（探索性 / 描述）：P1、P3、P5、prev1、classical_W1 的提升；μ 高幅值一半的 P1、P2；按自检误差分两组的 P1、P2；
     波谷 − 波峰、8 个相位分箱的 MEP 残差（描述，不检验）
P119b 族（每个目标一族，BH-FDR，3 项）：Δ = (模型 − classical_W4)@100 % − (模型 − classical_W4)@25 %（双侧）；每档先对 3 个抽样种子的提升取平均
P123、P215-T1：探索性，只描述（P123 另列分层符号秩 p，不校正）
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

CODE = Path(os.environ.get("PRJ_CODE", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(CODE))
from pvb.stats import group as gs  # noqa: E402

_spec = importlib.util.spec_from_file_location("s09m_merged", CODE / "scripts" / "s09m_merged.py")
S9M = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(S9M)
TARGETS = ["y_cont", "y_bin"]
DS = ["d1", "d4"]


def run_dir(out: Path, spec: str) -> Path:
    """spec = “<exp_id>/<运行>” 或 “<exp_id>”（取最新一个有 DONE 的）。"""
    p = out / "runs" / spec
    if (p / "metrics.csv").exists() or (p / "varpart.csv").exists():
        return p
    c = sorted(d for d in p.iterdir() if (d / "DONE").exists())
    if not c:
        raise FileNotFoundError(f"{p} 下没有完成的运行")
    return c[-1]


class Gains:
    def __init__(self, out: Path, cfg: dict):
        self.cfg, self.out, self.M, self.used = cfg, out, {}, {}
        self.excl = {ds: {str(x).removeprefix("sub-") for x in cfg.get("exclude", {}).get(ds, [])} for ds in DS}

    def metrics(self, ds, exp):
        k = (ds, exp)
        if k not in self.M:
            rd = run_dir(self.out, self.cfg["runs"][ds][exp])
            self.used[k] = rd.relative_to(self.out / "runs").as_posix()
            m = pd.read_csv(rd / "metrics.csv")
            m = m[m["pca"].astype(str) == "none"].copy()
            if "frac" not in m:
                m["frac"], m["frac_seed"] = 1.0, 0
            m["gain"] = m["value"] - m["null_mean"]
            m = m[~m["subject"].astype(str).str.removeprefix("sub-").isin(self.excl[ds])]
            self.M[k] = m
        return self.M[k]

    def g(self, ds, exp, pred, target, frac=1.0, col="gain") -> pd.Series:
        m = self.metrics(ds, exp)
        r = m[(m["predictor"] == pred) & (m["target"] == target) & (np.isclose(m["frac"], frac))]
        if r.empty:
            raise ValueError(f"找不到 {ds} {exp} {pred} {target} {frac}")
        return r.groupby("subject")[col].mean()           # 抽样种子（和随机初始化种子）取平均


def test(parts: dict, alt: str, cfg: dict) -> dict:
    st = S9M.stratified_signed_rank([parts[d].to_numpy() for d in DS], alt, cfg.get("n_flip", 100_000), cfg.get("seed", 0))
    row = {**st}
    for d in DS:
        v = parts[d].to_numpy()
        row[f"n_{d}"], row[f"median_{d}"] = len(v), float(np.median(v)) if len(v) else np.nan
    s4 = gs.summarize(parts["d4"].to_numpy(), alt, cfg.get("seed", 0))
    row.update(d4_ci_lo=s4["ci_lo"], d4_ci_hi=s4["ci_hi"], d4_same_sign=bool(np.sign(row["median_d4"]) == np.sign(row["median_d1"])))
    return row


def p119(G: Gains, cfg) -> pd.DataFrame:
    rows = []
    for t in TARGETS:
        fam = []
        defs = [("①", "P2_phase_amp", None, "greater"), ("①", "P4_state", None, "greater"),
                ("②", "P5_state_prev1", "prev1", "greater"), ("③", "P4_state", "classical_W1", "two-sided")]
        for lab, a, b, alt in defs:
            parts = {d: G.g(d, "E119", a, t) - (G.g(d, "E119", b, t) if b else 0) for d in DS}
            parts = {d: v.dropna() for d, v in parts.items()}
            fam.append({"exp": "P119", "family": "主", "item": lab, "a": a, "b": b or "", "target": t, "alt": alt, **test(parts, alt, cfg)})
        q = gs.bh_fdr(np.array([r["p"] for r in fam]))
        for r, qq in zip(fam, q):
            r["q"] = qq
        rows += fam
        ex = []
        for a in ["P1_phase", "P3_locpow", "P5_state_prev1", "prev1", "classical_W1"]:
            ex.append({"exp": "P119", "family": "探索", "item": "提升", "a": a, "b": "", "target": t, "alt": "greater",
                       **test({d: G.g(d, "E119", a, t) for d in DS}, "greater", cfg)})
        for a in ["P1_phase", "P2_phase_amp"]:
            ex.append({"exp": "P119", "family": "分层 μ 高", "item": "提升", "a": a, "b": "", "target": t, "alt": "greater",
                       **test({d: G.g(d, "E119mu", a, t) for d in DS}, "greater", cfg)})
        q = gs.bh_fdr(np.array([r["p"] for r in ex]))
        for r, qq in zip(ex, q):
            r["q"] = qq
        rows += ex
    return pd.DataFrame(rows)


def selfcheck_groups(G: Gains, data: Path, cfg) -> pd.DataFrame:
    """每个被试：保留试验里 phase_check_amp ≥ 中位数的一半的自检误差中位数（度）；≤ 35° 与 > 35° 两组的 P1、P2 提升。"""
    rows = []
    for d in DS:
        ds_dir = Path(cfg["classical_dir"][d])
        for p in sorted(ds_dir.glob("sub-*_classical.parquet")):
            s = p.name[: -len("_classical.parquet")]
            if s.removeprefix("sub-") in G.excl[d]:
                continue
            f = pd.read_parquet(p, columns=["aligned_idx", "phase_check_err", "phase_check_amp"])
            q = pd.read_parquet(Path(cfg["qc_dir"][d]) / f"{s}_qc.parquet", columns=["aligned_idx", "keep_W3"])
            f = f.merge(q[q["keep_W3"].astype(bool)][["aligned_idx"]], on="aligned_idx")
            hi = f[f["phase_check_amp"] >= f["phase_check_amp"].median()]
            rows.append({"dataset": d, "subject": s, "err_hi_deg": float(np.degrees(hi["phase_check_err"].median())),
                         "err_all_deg": float(np.degrees(f["phase_check_err"].median()))})
    E = pd.DataFrame(rows)
    E["group"] = np.where(E["err_hi_deg"] <= 35, "≤35°", ">35°")
    out = []
    for d in DS:
        for t in TARGETS:
            for a in ["P1_phase", "P2_phase_amp"]:
                g = G.g(d, "E119", a, t)
                e = E[E["dataset"] == d].set_index("subject")
                for grp in ["≤35°", ">35°"]:
                    v = g[g.index.isin(e.index[e["group"] == grp])]
                    out.append({"dataset": d, "target": t, "predictor": a, "group": grp, "n": len(v),
                                "median_gain": float(np.median(v)) if len(v) else np.nan, "n_pos": int((v > 0).sum())})
    return E, pd.DataFrame(out)


def desc_phase(cfg) -> tuple[pd.DataFrame, pd.DataFrame]:
    """描述（不检验）：每人 mep_resid 在波谷（|φ| > 3π/4）与波峰（|φ| < π/4）的均值差；8 个相位分箱的均值（减去该人总均值）。
    全部保留试验与 μ 幅值高的一半各算一次。"""
    rows, trials = [], []
    edges = np.linspace(-np.pi, np.pi, 9)
    for d in DS:
        for p in sorted(Path(cfg["classical_dir"][d]).glob("sub-*_classical.parquet")):
            s = p.name[: -len("_classical.parquet")]
            if s.removeprefix("sub-") in {str(x).removeprefix("sub-") for x in cfg.get("exclude", {}).get(d, [])}:
                continue
            f = pd.read_parquet(p, columns=["aligned_idx", "mu_phase", "mu_amp"])
            q = pd.read_parquet(Path(cfg["qc_dir"][d]) / f"{s}_qc.parquet", columns=["aligned_idx", "keep_W3", "mep_resid"])
            x = q[q["keep_W3"].astype(bool)].merge(f, on="aligned_idx")
            trials.append(x[["aligned_idx", "mu_phase", "mu_amp", "mep_resid"]].assign(dataset=d, subject=s,
                                                                                     mu_high=x["mu_amp"] >= x["mu_amp"].median()))
            for sub_lab, xx in (("all", x), ("mu_high", x[x["mu_amp"] >= x["mu_amp"].median()])):
                y = xx["mep_resid"] - xx["mep_resid"].mean()
                ph = xx["mu_phase"].to_numpy()
                r = {"dataset": d, "subject": s, "subset": sub_lab, "n": len(xx),
                     "trough_minus_peak": float(y[np.abs(ph) > 3 * np.pi / 4].mean() - y[np.abs(ph) < np.pi / 4].mean())}
                b = np.clip(np.digitize(ph, edges) - 1, 0, 7)
                for k in range(8):
                    r[f"bin{k}"] = float(y[b == k].mean()) if (b == k).any() else np.nan
                rows.append(r)
    return pd.DataFrame(rows), pd.concat(trials, ignore_index=True)


def p119b(G: Gains, cfg) -> tuple[pd.DataFrame, pd.DataFrame]:
    fr = [0.25, 0.5, 0.75, 1.0]
    preds = {"classical_W1": "E119b_cls", "classical_W4": "E119b_cls", "prev1": "E119b_cls",
             "reve_W4": "E119b_fm", "labram_W4": "E119b_fm", "cbramod_W4": "E119b_fm"}
    curve = []
    for d in DS:
        for t in TARGETS:
            for p, e in preds.items():
                for f in fr:
                    v = G.g(d, e, p, t, f)
                    curve.append({"dataset": d, "target": t, "predictor": p, "frac": f, "n": len(v),
                                  "median_gain": float(v.median()), "median_value": float(G.g(d, e, p, t, f, "value").median()),
                                  "n_train_mean": float(G.metrics(d, e)[(G.metrics(d, e)["predictor"] == p) &
                                                                        np.isclose(G.metrics(d, e)["frac"], f)]["n_train_mean"].median())})
            for m in ["reve_W4", "labram_W4", "cbramod_W4"]:
                for f in fr:
                    gap = G.g(d, "E119b_fm", m, t, f) - G.g(d, "E119b_cls", "classical_W4", t, f)
                    curve.append({"dataset": d, "target": t, "predictor": f"{m} − classical_W4", "frac": f, "n": len(gap),
                                  "median_gain": float(gap.median())})
    rows = []
    for t in TARGETS:
        fam = []
        for m in ["reve_W4", "labram_W4", "cbramod_W4"]:
            parts = {}
            for d in DS:
                gap = {f: G.g(d, "E119b_fm", m, t, f) - G.g(d, "E119b_cls", "classical_W4", t, f) for f in (0.25, 1.0)}
                parts[d] = (gap[1.0] - gap[0.25]).dropna()
            fam.append({"exp": "P119b", "family": "主", "item": "Δ差距(100%−25%)", "a": m, "b": "classical_W4", "target": t,
                        "alt": "two-sided", **test(parts, "two-sided", cfg),
                        **{f"gap25_median_{d}": float(np.median(G.g(d, "E119b_fm", m, t, 0.25) - G.g(d, "E119b_cls", "classical_W4", t, 0.25)))
                           for d in DS},
                        **{f"gap100_median_{d}": float(np.median(G.g(d, "E119b_fm", m, t, 1.0) - G.g(d, "E119b_cls", "classical_W4", t, 1.0)))
                           for d in DS}})
        q = gs.bh_fdr(np.array([r["p"] for r in fam]))
        for r, qq in zip(fam, q):
            r["q"] = qq
        rows += fam
    return pd.DataFrame(rows), pd.DataFrame(curve)


def check_frac1(G: Gains, cfg) -> pd.DataFrame:
    """合理性：P119b 的 100 % 与 T1 合并主检验已有运行的同一预测器逐被试比较（同协议，应几乎相同；GPU 数值差 ~1e-3）。"""
    ref = cfg.get("reference", {})
    rows = []
    for d in DS:
        for p, (e_new, e_old, p_old) in {"classical_W4": ("E119b_cls", "E106b", "classical_W4"),
                                          "prev1": ("E119b_cls", "E110", "prev1"),
                                          "reve_W4": ("E119b_fm", "E106", "reve_W4"),
                                          "classical_W1@E119": ("E119", "E106b", "classical_W1"),
                                          "prev1@E119": ("E119", "E110", "prev1")}.items():
            if e_old not in ref.get(d, {}):
                continue
            m = pd.read_csv(G.out / "runs" / ref[d][e_old] / "metrics.csv")
            m = m[(m["predictor"] == p_old) & (m["pca"].astype(str) == "none")]
            for t in TARGETS:
                a = m[m["target"] == t].set_index("subject")["value"]
                b = G.g(d, e_new, p.split("@")[0], t, 1.0, "value")
                j = a.index.intersection(b.index)
                rows.append({"dataset": d, "predictor": p, "target": t, "n": len(j), "max_abs_diff": float((a[j] - b[j]).abs().max())})
    return pd.DataFrame(rows)


def p123(G: Gains, cfg) -> pd.DataFrame:
    rows = []
    preds = sorted(G.metrics("d1", "E123")["predictor"].unique(), key=lambda x: list(cfg["p123_order"]).index(x)
                   if x in cfg["p123_order"] else 99)
    for t in TARGETS:
        for a in preds:
            parts = {d: G.g(d, "E123", a, t) for d in DS}
            r = test(parts, "greater", cfg)
            r.update({f"value_median_{d}": float(G.g(d, "E123", a, t, col="value").median()) for d in DS})
            rows.append({"exp": "P123", "family": "探索", "a": a, "target": t, **r})
    return pd.DataFrame(rows)


def autocorr(cfg) -> pd.DataFrame:
    """描述：block 内 y_cont（mep_resid，保留试验）与原值 ln MEP 的滞后 k（1–10）Spearman 自相关，逐被试。"""
    from scipy import stats as sst
    rows = []
    for d in DS:
        excl = {str(x).removeprefix("sub-") for x in cfg.get("exclude", {}).get(d, [])}
        for p in sorted(Path(cfg["qc_dir"][d]).glob("sub-*_qc.parquet")):
            s = p.name[: -len("_qc.parquet")]
            if s.removeprefix("sub-") in excl:
                continue
            q = pd.read_parquet(p).sort_values("aligned_idx").reset_index(drop=True)
            ok = q["emg_valid"].astype(bool) & (q["mep_raw_uv"] > 0)
            q["lnraw"] = np.where(ok, np.log(q["mep_raw_uv"].where(q["mep_raw_uv"] > 0, 1.0)), np.nan)
            q["yc"] = q["mep_resid"].where(q["keep_W3"].astype(bool))
            for k in range(1, 11):
                r = {"dataset": d, "subject": s, "lag": k}
                for col in ("yc", "lnraw"):
                    a = q[col]
                    b = q.groupby("block")[col].shift(k)
                    mm = a.notna() & b.notna()
                    r[col] = float(sst.spearmanr(a[mm], b[mm])[0]) if mm.sum() > 10 else np.nan
                rows.append(r)
    return pd.DataFrame(rows)


def p215(G: Gains, cfg):
    R, V = [], []
    for d in DS:
        rd = run_dir(G.out, cfg["runs"][d]["E215"])
        G.used[(d, "E215")] = rd.relative_to(G.out / "runs").as_posix()
        r = pd.read_csv(rd / "readout.csv")
        v = pd.read_csv(rd / "varpart.csv")
        r = r[~r["subject"].str.removeprefix("sub-").isin(G.excl[d])].assign(dataset=d)
        v = v[~v["subject"].str.removeprefix("sub-").isin(G.excl[d])].assign(dataset=d)
        R.append(r)
        V.append(v)
    R, V = pd.concat(R), pd.concat(V)
    Rs = R.assign(band=R["feature"].str.split("_").str[-1]).groupby(["dataset", "model", "window", "band"])["r2"].median().unstack("band")
    Vs = V.groupby(["dataset", "model", "window"])[["r2_classical", "r2_model", "r2_both", "shared", "unique_model",
                                                   "unique_classical", "rho_classical", "rho_model", "rho_both"]].median()
    return R, V, Rs, Vs


def fmt(x, d=3):
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else (f"{x:.2g}" if abs(x) < 0.001 and x != 0 else f"{x:+.{d}f}")


def tbl(T: pd.DataFrame) -> list[str]:
    L = ["| 族 | 项 | 比较 | 目标 | 方向 | 中位数 D1 / D4 | n | Z | p | q | D4 95% CI | D4 同号 |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in T.iterrows():
        lab = r["a"] + (f" − {r['b']}" if r.get("b") else "")
        L.append(f"| {r['family']} | {r.get('item', '')} | {lab} | {r['target']} | {'>0' if r['alt'] == 'greater' else '≠0'} | "
                 f"{fmt(r['median_d1'])} / {fmt(r['median_d4'])} | {r['n_d1']}+{r['n_d4']} | {r['Z']:.2f} | {fmt(r['p'])} | "
                 f"{fmt(r.get('q', np.nan))} | [{fmt(r['d4_ci_lo'])}, {fmt(r['d4_ci_hi'])}] | {'是' if r['d4_same_sign'] else '否'} |")
    return L


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cfg", default="configs/stats/p119_t1sup.yaml")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(CODE / a.cfg, encoding="utf-8"))
    out = Path(os.environ["PRJ_OUT"])
    gs.boot_median_ci.__defaults__ = (cfg.get("n_boot", 10000), 0.95, cfg.get("seed", 0))
    G = Gains(out, cfg)
    sd = out / "summary"
    sd.mkdir(parents=True, exist_ok=True)
    T1 = p119(G, cfg)
    E, SG = selfcheck_groups(G, Path(os.environ.get("PRJ_DATA", "")), cfg)
    DP, TR = desc_phase(cfg)
    TR.to_parquet(out / "summary" / "p119_trials_phase.parquet", index=False)   # 逐试验相位、μ 幅值、MEP 残差（作图用）
    T2, C = p119b(G, cfg)
    CK = check_frac1(G, cfg)
    T3 = p123(G, cfg)
    AC = autocorr(cfg)
    R, V, Rs, Vs = p215(G, cfg)
    pd.concat([T1, T2, T3], ignore_index=True).to_csv(sd / "p119_tests.csv", index=False)
    C.to_csv(sd / "p119_curve.csv", index=False)
    E.to_csv(sd / "p119_selfcheck.csv", index=False)
    SG.to_csv(sd / "p119_selfcheck_groups.csv", index=False)
    DP.to_csv(sd / "p119_desc_phase.csv", index=False)
    CK.to_csv(sd / "p119_check_frac1.csv", index=False)
    AC.to_csv(sd / "p123_autocorr.csv", index=False)
    R.to_csv(sd / "p215t1_readout.csv", index=False)
    V.to_csv(sd / "p215t1_varpart.csv", index=False)

    L = ["# P119 / P119b / P123 / P215-T1 汇总（scripts/p119_stats.py）", "",
         "- 运行：" + "；".join(f"{d}/{e}={r}" for (d, e), r in sorted(G.used.items())),
         f"- 排除：{cfg.get('exclude')}；分层符号秩，翻转符号 {cfg.get('n_flip', 100000)} 次；q = 同族 BH-FDR", "",
         "## P119（主族 = ①②③，每个目标一族）", ""] + tbl(T1) + ["", "### 按相位自检误差分组（高 μ 幅值一半的误差中位数 ≤ 35° / > 35°）", "",
         "```", SG.to_string(index=False), "```", "", "被试误差：", "```",
         E.groupby(["dataset", "group"]).agg(n=("subject", "size"), err_hi_med=("err_hi_deg", "median")).to_string(), "```", "",
         "### 描述：波谷 − 波峰（mep_resid，被试中位数）与 8 个相位分箱（被试中位数；bin0 = [−π, −3π/4)）", "", "```",
         DP.groupby(["dataset", "subset"])[["trough_minus_peak"] + [f"bin{k}" for k in range(8)]].median().round(4).to_string(), "```", "",
         "## P119b（主族 = 3 个模型的 Δ差距，每个目标一族）", ""] + tbl(T2) + ["",
         "差距中位数（模型 − classical_W4 的提升差）@25 % / @100 %：", "```",
         T2[["a", "target", "gap25_median_d1", "gap100_median_d1", "gap25_median_d4", "gap100_median_d4"]].round(4).to_string(index=False), "```", "",
         "### 曲线（提升中位数）", "```", C.pivot_table(index=["dataset", "target", "predictor"], columns="frac", values="median_gain").round(4).to_string(),
         "```", "", "### 合理性：100 % 与已有运行逐被试最大绝对差", "```", CK.to_string(index=False), "```", "",
         "## P123（探索性；p 不校正）", ""] + tbl(T3.assign(item="提升", b="", alt="greater", q=np.nan)) + ["",
         "### y_cont 与 ln MEP 原值的 block 内滞后自相关（被试中位数）", "```",
         AC.groupby(["dataset", "lag"])[["yc", "lnraw"]].median().round(3).unstack("dataset").to_string(), "```", "",
         "## P215-T1（探索性）", "", "### ① 嵌入读出局部频带功率的交叉验证 R²（被试中位数）", "```", Rs.round(3).to_string(), "```", "",
         "### ② y_cont 方差分解（被试中位数）", "```", Vs.round(4).to_string(), "```"]
    (sd / "p119_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"[P119 stats] → {sd / 'p119_report.md'}")


if __name__ == "__main__":
    main()
