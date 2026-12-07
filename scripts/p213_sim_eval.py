#!/usr/bin/env python
"""P213 第一阶段（路径 F）：模拟网格上的 B0–B4 与神谕（docs/13 第 2–4 节，🔒 2026-12-05；探索性）。

条件（configs/p213.yaml 的 grid）：h × 观测量 {real, x5, rest} × 测量噪声 {low, high}，另加敏感性 S1（饱和）、S2（容积传导）。
每个（条件, 虚拟患者）一个任务：
  网络结构种子 = 被试序号（各条件配对）；标签的噪声种子 = (h, 敏感性, 被试)（12-05：试验噪声 = 校准值，与噪声档无关）（同一 h、噪声下不同观测量共用同一份标签，
  使观测量之间的比较是配对的）；观测段的噪声种子 = (条件号, 被试)
  → pvb/sim/patient.py：sim_labels（P202 同一套步骤）→ sim_observation（P204 / P212 同一批累加函数）→ evaluate
  （P205b / P212 同一评估集、折、预测头；SETS_ALL + 神谕 O + 上限；P211 份额）
用法：PRJ_CODE=… PRJ_DATA=… PRJ_OUT=… python scripts/p213_sim_eval.py --conds grid --subjects all --procs 56
      冒烟：--conds h0.0_real_low --subjects 1
      随机底线（12-07，事后 / 探索性）：--noise-seeds 1,2,3 --noise-levels 300,600 --exp-id P213_floor
        → 每个条件再按噪声种子复制一份（条件名加 _n<种子>）：网络结构不变，标签与观测段的随机抽取换掉；种子 0 = 原路径 F（逐位相同）
输出：$PRJ_OUT/runs/P213_sim_d5/<时间>_<git7>/  metrics.csv、subjects.tsv、conds.tsv、DONE（组水平与判据由 scripts/p213_summary.py 算）
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

CODE = Path(os.environ.get("PRJ_CODE", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(CODE)); sys.path.insert(0, str(CODE / "scripts"))
from pvb.probing import runs  # noqa: E402
from pvb.sim import patient as pt  # noqa: E402

EXP_ID = "P213_sim_d5"


def conditions(c213: dict) -> list[dict]:
    g = c213["grid"]
    out = []
    for h in g["h"]:
        for am in g["amount"]:
            for nz in g["sigma_m"]:
                out.append(dict(cond=f"h{float(h):.2f}_{am}_{nz}", h=float(h), amount=am, noise=nz, sens=""))
    for name, s in g.get("sensitivity", {}).items():
        out.append(dict(cond=name, h=float(s["h"]), amount=s["amount"], noise=s["noise"], sens=name,
                        saturation=bool(s.get("saturation", False)), volume=bool(s.get("volume", False))))
    for i, c in enumerate(out):
        c["cond_id"] = i
    return out


def choose_noise(tab: pd.DataFrame) -> tuple[float, float]:
    """第 2 节“两档，使 h = 0 时 B0+B2 − B0 分别约 0.20 / 0.08”的落地规则（12-05 写死，在跑主网格之前）：
    tab = 每个试探 σ 的 g（B0+B2 − B0 患者中位）。低档 = |g − 0.20| 最小的 σ；高档 = 比低档大的 σ 里 |g − 0.08| 最小的
    （没有比低档大的 → 取最大的 σ）。"""
    t = tab.sort_values("sigma").reset_index(drop=True)
    lo = float(t.loc[(t["g"] - 0.20).abs().idxmin(), "sigma"])
    up = t[t["sigma"] > lo]
    hi = float(up.loc[(up["g"] - 0.08).abs().idxmin(), "sigma"]) if len(up) else float(t["sigma"].max())
    return lo, hi


def run_task(args):
    c, sub, k, c213, cfg, data = args
    t0 = time.time()
    prm = c213["network"]
    sig = float(c213["grid"]["sigma_m"][c["noise"]])
    hi = int(round(c["h"] * 100))
    geo = pt.load_geometry(sub, data, cfg)
    net = pt.make_network(geo, prm, c["h"], seed=k, cond=dict(sigma_m=sig, saturation=c.get("saturation", False),
                                                               volume=c.get("volume", False)))
    sens_i = 0 if not c["sens"] else 1 + sorted(c213["grid"].get("sensitivity", {})).index(c["sens"])
    ns = [int(c["noise_seed"])] if c.get("noise_seed") else []           # 0 / 无 = 原种子（逐位复现路径 F）
    lab = pt.sim_labels(net, geo, cfg, np.random.default_rng([k, hi, sens_i, 1] + ns))
    accs, lags = pt.sim_observation(net, geo, cfg["observation"], c["amount"], np.random.default_rng([k, c["cond_id"], 2] + ns))
    info, rows = pt.evaluate(net, geo, lab, cfg, pt.SETS_ALL, accs=accs, lags=lags, shares=True)
    tag = {key: c[key] for key in ["cond", "h", "amount", "noise", "sens"]}
    if "noise_seed" in c:
        tag["noise_seed"] = int(c["noise_seed"])
    info = {**tag, **info, "seconds": round(time.time() - t0, 1)}
    rows = [{**tag, **r} for r in rows]
    v = {(r["feature_set"], r["metric"]): r["value"] for r in rows}
    msg = (f"OK  {c['cond']:22s} {sub}  B0 {v.get(('B0', pt.MAIN), np.nan):.3f}  B0+B2 {v.get(('B0+B2', pt.MAIN), np.nan):.3f}  "
           f"B0+B4 {v.get(('B0+B4', pt.MAIN), np.nan):.3f}  B3+B4 {v.get(('B3+B4', pt.MAIN), np.nan):.3f}  "
           f"O {v.get(('O', pt.MAIN), np.nan):.3f}  {info['seconds']} s") if rows else f"SKIP {c['cond']} {sub} {info.get('note')}"
    return info, rows, msg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/p213.yaml")
    ap.add_argument("--conds", default="grid", help="grid = 全部；或逗号分隔的条件名")
    ap.add_argument("--subjects", default="all", help="all 或前 N 名（整数）")
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--noise-probe", default="", help="逗号分隔的观测段噪声 σ（µV）；给了就先在 h = 0、real 上试探，按 choose_noise 定低 / 高两档")
    ap.add_argument("--probe-subjects", type=int, default=8)
    ap.add_argument("--noise-seeds", default="", help="逗号分隔的噪声种子；给了就把每个条件按种子复制（随机底线）")
    ap.add_argument("--noise-levels", default="", help="低,高 两档 σ（µV），不跑噪声试探时用（如路径 F 定下的 300,600）")
    ap.add_argument("--exp-id", default=EXP_ID)
    a = ap.parse_args()
    import p213_calibrate as cal
    c213 = yaml.safe_load(open(CODE / a.config, encoding="utf-8"))
    cfg = yaml.safe_load(open(CODE / c213["dataset_config"], encoding="utf-8"))
    data = Path(os.environ["PRJ_DATA"])
    subs_all = cal.subject_list(data, cfg, c213)
    subs = subs_all if a.subjects == "all" else subs_all[: int(a.subjects)]
    d = runs.new_run_dir(Path(os.environ["PRJ_OUT"]), a.exp_id)
    if a.noise_levels:
        lo, hi_ = [float(x) for x in a.noise_levels.split(",")]
        c213["grid"]["sigma_m"] = {"low": lo, "high": hi_}
    log = runs.Log(d)
    I, M = [], []
    if a.noise_probe:
        sig = [float(x) for x in a.noise_probe.split(",") if x]
        c213["grid"]["sigma_m"] = {f"s{v:g}": v for v in sig}
        P = [dict(cond=f"probe_s{v:g}", h=0.0, amount="real", noise=f"s{v:g}", sens="", cond_id=1000 + i) for i, v in enumerate(sig)]
        ps = subs_all[: a.probe_subjects]
        log(f"噪声试探：σ = {sig} µV × {len(ps)} 人（h = 0、real）")
        with ProcessPoolExecutor(max_workers=max(1, min(a.procs, len(P) * len(ps)))) as ex:
            for info, rows, msg in ex.map(run_task, [(c, s, subs_all.index(s), c213, cfg, data) for c in P for s in ps]):
                I.append(info); M += rows; log(msg)
        mp = pd.DataFrame(M)
        mp = mp[(mp["model"] == "base") & (mp["metric"] == pt.MAIN)].pivot_table(index=["cond", "subject"], columns="feature_set", values="value")
        tab = (mp["B0+B2"] - mp["B0"]).groupby(level="cond").median().rename("g").reset_index()
        tab["sigma"] = tab["cond"].str.replace("probe_s", "").astype(float)
        lo, hi = choose_noise(tab)
        tab.to_csv(d / "noise_probe.tsv", sep="\t", index=False)
        log("噪声试探（B0+B2 − B0 患者中位）：" + "；".join(f"σ {r.sigma:g} → {r.g:+.3f}" for r in tab.sort_values("sigma").itertuples()))
        log(f"→ 低档 σ = {lo:g} µV、高档 σ = {hi:g} µV（choose_noise）")
        c213["grid"]["sigma_m"] = {"low": lo, "high": hi}
        (d / "noise_levels.yaml").write_text(yaml.safe_dump({"low": lo, "high": hi}), encoding="utf-8")
    C = conditions(c213)
    if a.conds != "grid":
        want = set(a.conds.split(","))
        C = [c for c in C if c["cond"] in want]
        assert C, f"没有匹配的条件：{a.conds}"
    if a.noise_seeds:
        C = [{**c, "cond": f"{c['cond']}_n{ns}", "noise_seed": int(ns)} for c in C for ns in a.noise_seeds.split(",") if ns != ""]
    runs.write_snapshot(d, {**c213, "_args": vars(a), "_subjects": subs, "_conds": [c["cond"] for c in C]})
    pd.DataFrame(C).to_csv(d / "conds.tsv", sep="\t", index=False)
    log(f"{a.exp_id}: {len(C)} 个条件 × {len(subs)} 名虚拟患者 = {len(C) * len(subs)} 个任务；{a.procs} 进程")
    # 大任务先跑（x5 / rest 最慢），减少尾部空等
    order = {"x5": 0, "rest": 1, "real": 2}
    tasks = sorted([(c, s, subs_all.index(s), c213, cfg, data) for c in C for s in subs], key=lambda t: order[t[0]["amount"]])
    with ProcessPoolExecutor(max_workers=max(1, min(a.procs, len(tasks)))) as ex:
        futs = {ex.submit(run_task, t): (t[0]["cond"], t[1]) for t in tasks}
        for fu in as_completed(futs):
            cond, sub = futs[fu]
            try:
                info, rows, msg = fu.result()
            except Exception as e:  # noqa: BLE001
                info, rows, msg = dict(cond=cond, subject=sub, note=f"FAIL {e!r}"[:300]), [], f"FAIL {cond} {sub} {e!r}"
            I.append(info); M += rows; log(msg)
            if len(I) % 50 == 0:                                       # 中途落盘（超时也有部分结果）
                pd.DataFrame(M).to_csv(d / "metrics.csv", index=False)
    info = pd.DataFrame(I).sort_values(["cond", "subject"])
    info.to_csv(d / "subjects.tsv", sep="\t", index=False)
    met = pd.DataFrame(M)
    if len(met):
        met.assign(exp_id=a.exp_id, git_commit=runs.git_commit()).to_csv(d / "metrics.csv", index=False)
    n_fail = int(info.get("note", pd.Series(dtype=str)).fillna("").str.startswith("FAIL").sum())
    n_ok = int((info.get("note", pd.Series(dtype=str)).fillna("") == "").sum())
    log(f"SUMMARY exp={a.exp_id} tasks={len(tasks)} ok={n_ok} fail={n_fail}")
    runs.mark_done(d)


if __name__ == "__main__":
    main()
