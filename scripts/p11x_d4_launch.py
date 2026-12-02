#!/usr/bin/env python
"""P115 / P116 的启动器（2026-12-02）：在一个云任务里按需要启动多个 s07 / s08 进程，到时间预算就收尾（超时被杀什么都不回传）。

  --stage embed   P115：s07_embed.py --dataset d4，4 个进程各占一张卡同时跑：REVE（最慢）按试验数把被试分成两半占两张卡，
                  LaBraM、CBraMod 各一张；参数与 D1 的 S7 相同（窗口 W4 W2 W1、三种池化、随机初始化种子 0–4）
  --stage probe   P116：s08_probe.py 依次跑 --exps 给的几个实验配置（每个都用全部 GPU，s08 自己按被试分进程）
每个子进程的输出写到 $PRJ_OUT/logs/<PRJ_RUN_ID>_<名字>.log（会回传），结束后把它们的 SUMMARY 行汇总打印。
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

CODE = Path(os.environ["PRJ_CODE"])
RUN_ID = os.environ.get("PRJ_RUN_ID", "local")


def n_gpus() -> int:
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=30).stdout
        return sum(1 for ln in out.splitlines() if ln.startswith("GPU "))
    except Exception:  # noqa: BLE001
        return 0


def split_by_trials(ep: Path) -> tuple[list[str], list[str]]:
    import pandas as pd
    n = {p.name[4:-len("_trials.parquet")]: int((pd.read_parquet(p)["aligned_idx"] >= 0).sum()) for p in ep.glob("sub-*_trials.parquet")}
    a, b, sa, sb = [], [], 0, 0
    for s in sorted(n, key=lambda k: (-n[k], k)):          # 大的先分，贪心平衡两组的试验数
        if sa <= sb:
            a.append(s); sa += n[s]
        else:
            b.append(s); sb += n[s]
    return sorted(a), sorted(b)


def launch(jobs: list[tuple[str, list[str], str | None]], budget_s: float, parallel: bool, py: str) -> dict[str, int]:
    logs = Path(os.environ["PRJ_OUT"]) / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    t_end = time.time() + budget_s
    rcs = {}

    def start(name, args, gpu):
        env = dict(os.environ)
        if gpu is not None:
            env["CUDA_VISIBLE_DEVICES"] = gpu
        env["PRJ_RUN_ID"] = f"{RUN_ID}_{name}"
        f = open(logs / f"{RUN_ID}_{name}.log", "w", encoding="utf-8")
        print(f"[launch] {name}: gpu={gpu} {' '.join(args)}", flush=True)
        return subprocess.Popen([py, *args], cwd=CODE, env=env, stdout=f, stderr=subprocess.STDOUT), f

    def wait(procs):
        while procs:
            for name in list(procs):
                p, f = procs[name]
                if p.poll() is not None:
                    rcs[name] = p.returncode; f.close(); del procs[name]
                    print(f"[launch] {name} 结束 rc={rcs[name]}", flush=True)
            if procs and time.time() > t_end:
                for name, (p, f) in procs.items():
                    p.terminate()
                time.sleep(30)
                for name, (p, f) in list(procs.items()):
                    if p.poll() is None:
                        p.kill()
                    rcs[name] = 124; f.close()
                    print(f"[launch] {name} 到时间预算被终止（rc=124）；已写出的文件照常回传", flush=True)
                procs.clear()
            time.sleep(5)

    if parallel:
        wait({name: start(name, args, gpu) for name, args, gpu in jobs})
    else:
        for name, args, gpu in jobs:
            if time.time() > t_end:
                rcs[name] = 125
                print(f"[launch] {name} 没有开始：时间预算用完（rc=125）", flush=True)
                continue
            wait({name: start(name, args, gpu)})
    for name, *_ in jobs:
        lf = logs / f"{RUN_ID}_{name}.log"
        tail = [ln for ln in lf.read_text(encoding="utf-8", errors="replace").splitlines() if ln.startswith("SUMMARY")] if lf.exists() else []
        print(f"[launch] {name} rc={rcs.get(name)}  " + (" | ".join(tail) or "（没有 SUMMARY 行，见日志）"), flush=True)
    return rcs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["embed", "probe"], required=True)
    ap.add_argument("--exps", default="", help="probe：逗号分隔的实验配置（相对代码根目录）")
    ap.add_argument("--budget-min", type=float, default=100)
    ap.add_argument("--subjects", default="", help="embed：只做这些被试（逗号分隔，如 CON001），调试用")
    a = ap.parse_args()
    py = sys.executable
    ng = n_gpus()
    if a.stage == "embed":
        ep = Path(os.environ["PRJ_DATA"]) / "interim" / "d4" / "epochs_pre"
        if a.subjects:
            ra = rb = [s for s in a.subjects.split(",") if s]
            rb = []
        else:
            ra, rb = split_by_trials(ep)
        g = lambda i: str(i % ng) if ng else None  # noqa: E731
        s07 = ["scripts/s07_embed.py", "--dataset", "d4"]
        jobs = [("reve_a", s07 + ["--models", "reve", "--subjects", *ra, "--tag", "reve_a"], g(0))]
        if rb:
            jobs.append(("reve_b", s07 + ["--models", "reve", "--subjects", *rb, "--tag", "reve_b"], g(1)))
        sub_all = ["--subjects", *a.subjects.split(",")] if a.subjects else []
        jobs += [("labram", s07 + ["--models", "labram", *sub_all, "--tag", "labram"], g(2)),
                 ("cbramod", s07 + ["--models", "cbramod", *sub_all, "--tag", "cbramod"], g(3))]
        print(f"[launch] P115 GPU {ng} 张；REVE 分组 {ra} | {rb}", flush=True)
        rcs = launch(jobs, a.budget_min * 60, parallel=True, py=py)
    else:
        exps = [e for e in a.exps.split(",") if e]
        jobs = [(Path(e).stem, ["scripts/s08_probe.py", "--exp", e], None) for e in exps]
        print(f"[launch] P116 GPU {ng} 张；实验 {exps}", flush=True)
        rcs = launch(jobs, a.budget_min * 60, parallel=False, py=py)
    ok = sum(1 for v in rcs.values() if v == 0)
    print(f"SUMMARY_LAUNCH stage={a.stage} ok={ok}/{len(rcs)} rcs={rcs}", flush=True)
    sys.exit(0 if ok == len(rcs) else 1)


if __name__ == "__main__":
    main()
