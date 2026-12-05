#!/usr/bin/env python
"""P213 第 1.3 节：校准模拟器（只校准与观测无关的量；docs/13 🔒，探索性）。本地 CPU。

在 h = calibration.h、观测量 real（校准不用观测段）、σ_m = network.sigma_m 下，对网络参数做坐标搜索，使虚拟患者的
  B0（题 B Spearman 中位）、split-half 上限中位、P211 交互项 / 记录侧 / 刺激侧份额、N1 出现率 对上真实值（configs/p213.yaml 的 targets）。
不跑 B2 / B3 / B4（校准里 P211 的 q 置 0，B3 份额不看）→ 这些基线在模拟里的表现不是调出来的。
目标函数确定（网络种子 = 被试序号，噪声种子固定），所以坐标搜索可复现。
用法：PRJ_CODE=… PRJ_DATA=… PRJ_OUT=… python scripts/p213_calibrate.py --n-subjects 6 --procs 6 [--rounds 2]
输出：$PRJ_OUT/runs/P213_calibrate/<时间>_<git7>/  evals.tsv（每次评估）、best.yaml、report.md、DONE；最后在全部 20 人上复核一次
"""
from __future__ import annotations

import argparse
import copy
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

CODE = Path(os.environ.get("PRJ_CODE", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(CODE)); sys.path.insert(0, str(CODE / "scripts"))
from pvb.probing import runs  # noqa: E402
from pvb.sim import patient as pt  # noqa: E402

EXP_ID = "P213_calibrate"
SEARCH = ["kappa_d", "s_scale", "rho", "U_sd", "eta", "stim_sd", "recv_sd"]
MULT = [0.5, 0.75, 1.33, 2.0]


def subject_list(data: Path, cfg: dict, c213: dict) -> list[str]:
    import glob
    allp = sorted(Path(f).name[: -len("_labels.parquet")] for f in glob.glob(str(data / cfg["labels_dir"] / "*_labels.parquet")))
    s = c213["subjects"]
    allp = [x for x in allp if x >= s["first"] and x not in set(s.get("exclude", []))]
    return allp[: int(s["n"])]


def one(args):
    sub, k, prm, h, cfg, data = args
    geo = pt.load_geometry(sub, data, cfg)
    net = pt.make_network(geo, prm, h, seed=k)
    rng = np.random.default_rng([k, 0, 1])
    lab = pt.sim_labels(net, geo, cfg, rng)
    info, rows = pt.evaluate(net, geo, lab, cfg, ["B0"], shares=True)
    v = {(x["model"], x["feature_set"], x["metric"]): x["value"] for x in rows}
    return dict(subject=sub, n1_rate=info.get("n1_rate"), note=info.get("note", ""), scale=net.scale,
                B0=v.get(("base", "B0", pt.MAIN), np.nan), ceiling=v.get(("ceiling", "split_half", pt.MAIN), np.nan),
                oracle=v.get(("oracle", "O", pt.MAIN), np.nan),
                **{k2: info.get(k2, np.nan) for k2 in ["share_interaction", "share_recv", "share_pair", "S"]})


def summarize(df: pd.DataFrame) -> dict:
    ok = df[df.note.fillna("") == ""]
    return dict(n_ok=len(ok), n1_rate=float(df.n1_rate.median()), B0=float(ok.B0.median()), ceiling=float(ok.ceiling.median()),
                oracle=float(ok.oracle.median()), share_interaction=float(ok.share_interaction.median()),
                share_recv=float(ok.share_recv.median()), share_pair=float(ok.share_pair.median()),
                scale_min=float(df.scale.min()))


def in_tol(s: dict, t: dict, n_sub: int) -> bool:
    """第 1.3 节锁定的验收：每一项都在容差内（loss 只用来在搜索中排序；最终参数 = 全部达标的组合里 loss 最小的）。"""
    return bool(abs(s["B0"] - t["B0"][0]) <= t["B0"][1] and abs(s["ceiling"] - t["ceiling"][0]) <= t["ceiling"][1]
                and abs(s["n1_rate"] - t["n1_rate"][0]) <= t["n1_rate"][1]
                and t["share_interaction"][0] <= s["share_interaction"] <= t["share_interaction"][1]
                and t["share_recv"][0] <= s["share_recv"] <= t["share_recv"][1]
                and s["share_pair"] <= t["share_pair_max"] and s["n_ok"] == n_sub)


def loss(s: dict, t: dict, n_sub: int) -> float:
    def pt_(x, v, tol):
        return ((x - v) / tol) ** 2 if np.isfinite(x) else 100.0

    def rng_(x, lo, hi):
        if not np.isfinite(x):
            return 100.0
        w = (hi - lo) / 2
        return (max(lo - x, 0, x - hi) / w) ** 2
    L = pt_(s["B0"], *t["B0"]) + pt_(s["ceiling"], *t["ceiling"]) + pt_(s["n1_rate"], *t["n1_rate"])
    L += rng_(s["share_interaction"], *t["share_interaction"]) + rng_(s["share_recv"], *t["share_recv"])
    L += (max(s["share_pair"] - t["share_pair_max"], 0) / 0.05) ** 2 if np.isfinite(s["share_pair"]) else 100.0
    L += 10.0 * (n_sub - s["n_ok"])                    # 不可评估的虚拟患者要罚
    return float(L)                                    # 稳定性缩放（scale）按比例缩小全部耦合、不改各成分的比例 → 不罚，只报告


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/p213.yaml")
    ap.add_argument("--n-subjects", type=int, default=6)
    ap.add_argument("--procs", type=int, default=6)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--init-from", default="", help="上一次校准的 evals.tsv：从其中 loss 最小的参数续跑（本地进程偶发崩溃后用）")
    ap.add_argument("--search", default=",".join(SEARCH))
    a = ap.parse_args()
    c213 = yaml.safe_load(open(CODE / a.config, encoding="utf-8"))
    cfg = yaml.safe_load(open(CODE / c213["dataset_config"], encoding="utf-8"))
    data = Path(os.environ["PRJ_DATA"])
    subs_all = subject_list(data, cfg, c213)
    subs = subs_all[: a.n_subjects]
    h, t = c213["calibration"]["h"], c213["calibration"]["targets"]
    d = runs.new_run_dir(Path(os.environ["PRJ_OUT"]), EXP_ID)
    runs.write_snapshot(d, {**c213, "_args": vars(a), "_subjects": subs})
    log = runs.Log(d)
    log(f"{EXP_ID}: 校准用 {len(subs)} 人 {subs}；h = {h}；搜索 {SEARCH} × 倍数 {MULT} × {a.rounds} 轮")
    ev = []
    from concurrent.futures.process import BrokenProcessPool
    pool = {"ex": ProcessPoolExecutor(max_workers=a.procs)}
    search = [k for k in a.search.split(",") if k]

    def evaluate(prm, tag, ss):
        t0 = time.time()
        args = [(s, subs_all.index(s), prm, h, cfg, data) for s in ss]
        for attempt in range(3):                       # 本地 sleep_staging 环境偶发子进程崩溃：重建进程池重试（结果确定，不影响数值）
            try:
                res = list(pool["ex"].map(one, args)); break
            except BrokenProcessPool:
                log(f"  （子进程崩溃，重建进程池重试 {attempt + 1}）")
                pool["ex"] = ProcessPoolExecutor(max_workers=a.procs)
        else:
            raise RuntimeError("进程池连续崩溃 3 次")
        df = pd.DataFrame(res)
        s = summarize(df)
        L = loss(s, t, len(ss))
        ev.append(dict(tag=tag, loss=L, in_tol=in_tol(s, t, len(ss)), **s, **{k: prm[k] for k in SEARCH}))
        pd.DataFrame(ev).to_csv(d / "evals.tsv", sep="\t", index=False)
        log(f"{tag:28s} loss {L:8.3f}  B0 {s['B0']:.3f} ceil {s['ceiling']:.3f} O {s['oracle']:.3f} n1 {s['n1_rate']:.3f} "
            f"int {s['share_interaction']:.3f} recv {s['share_recv']:.3f} pair {s['share_pair']:.3f} scale {s['scale_min']:.2f} "
            f"ok {s['n_ok']}/{len(ss)}  {time.time() - t0:.0f} s")
        return L, df

    best = copy.deepcopy(c213["network"])
    if a.init_from:
        e0 = pd.read_csv(a.init_from, sep="	").sort_values("loss").iloc[0]
        best.update({k: float(e0[k]) for k in SEARCH if k in e0})
        log(f"从 {a.init_from} 续跑：{ {k: best[k] for k in SEARCH} }（上次 loss {e0['loss']:.3f}）")
    bL, _ = evaluate(best, "init", subs)
    for rd in range(a.rounds):
        for k in search:
            for m in MULT:
                prm = copy.deepcopy(best); prm[k] = float(best[k] * m)
                L, _ = evaluate(prm, f"r{rd} {k}×{m}", subs)
                if L < bL:
                    bL, cand = L, prm
                    best = cand
                    log(f"  → 采用 {k} = {best[k]:.4g}")
    # 最终参数（第 1.3 节）：全部达标的组合里 loss 最小的；没有达标的才取 loss 最小
    E = pd.DataFrame(ev)
    if E.in_tol.any():
        e0 = E[E.in_tol].sort_values("loss").iloc[0]
        best.update({k: float(e0[k]) for k in SEARCH})
        log(f"最终取全部达标组合里 loss 最小的：{e0.tag}（loss {e0.loss:.3f}）")
    else:
        log("没有全部达标的组合 → 取 loss 最小（校准未完全达标，要在报告里写明）")
    # 复核：全部 20 人
    L20, df20 = evaluate(best, "final_all20", subs_all)
    df20.to_csv(d / "final_subjects.tsv", sep="\t", index=False)
    (d / "best.yaml").write_text(yaml.safe_dump({"network": best}, allow_unicode=True, sort_keys=False), encoding="utf-8")
    s = summarize(df20)
    rep = [f"# {EXP_ID}", "", f"- 校准用 {len(subs)} 人；复核 {len(subs_all)} 人", f"- 最终参数：{best}", "",
           "| 量 | 真实 | 模拟（20 人中位） |", "|---|---|---|",
           f"| B0 | {t['B0'][0]} | {s['B0']:.3f} |", f"| 上限 | {t['ceiling'][0]} | {s['ceiling']:.3f} |",
           f"| N1 出现率 | {t['n1_rate'][0]} | {s['n1_rate']:.3f} |",
           f"| 交互项份额 | {t['share_interaction']} | {s['share_interaction']:.3f} |",
           f"| 记录侧份额 | {t['share_recv']} | {s['share_recv']:.3f} |",
           f"| 刺激侧份额 | ≤ {t['share_pair_max']} | {s['share_pair']:.3f} |",
           f"| 神谕 O（参考，不校准） | — | {s['oracle']:.3f} |", "", f"- loss（20 人）{L20:.3f}；可评估 {s['n_ok']}/{len(subs_all)}；"
           f"**20 人上全部在容差内：{'是' if in_tol(s, t, len(subs_all)) else '否'}**"]
    (d / "report.md").write_text("\n".join(rep) + "\n", encoding="utf-8")
    log("\n".join(rep))
    pool["ex"].shutdown()
    runs.mark_done(d)


if __name__ == "__main__":
    main()
