"""P120 一卡多进程的吞吐实测（只为定全量卡数，不出结果）。

在同一张卡上依次跑几组 scripts/p120_layersel.py（每组 = 进程数 P、P 个单元），同时每 15 s 记一次 nvidia-smi。
吞吐提升 = P × 单进程单元秒数 / 这一组的总墙钟；单进程秒数来自 pvb-p120-smoke-1（REVE W4 1477 s、CBraMod W4 474 s，sub-283）。
每个进程的 CPU 线程数 = cpu_per_gpu // P（OMP / MKL / torch），避免多个进程抢同一批核。
输出：$PRJ_OUT/runs/P120_bench/<时间>_<git7>/{smi.csv, bench.csv, log.txt, sub/<组名>/runs/...}；最后一行 SUMMARY_P120BENCH
用法：python scripts/p120_bench.py --groups "reve:3:283,711,718" "cbramod:4:283,711,718,728" [--cpu-per-gpu 15]
"""
import argparse
import csv
import os
import subprocess
import sys
import time
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
from pvb.probing import runs  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="configs/experiments/P120_layersel_d1.yaml")
    ap.add_argument("--window", default="W4")
    ap.add_argument("--groups", nargs="+", required=True, help="模型:进程数:被试1,被试2,…")
    ap.add_argument("--cpu-per-gpu", type=int, default=15)
    ap.add_argument("--extra", nargs=argparse.REMAINDER, default=[], help="原样传给 p120_layersel.py（本地冒烟用）")
    a = ap.parse_args()
    out_root = Path(os.environ.get("PRJ_OUT", CODE.parent / "out"))
    rd = runs.new_run_dir(out_root, "P120_bench")
    log = open(rd / "log.txt", "a", encoding="utf-8")

    def say(s):
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    try:
        smi = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,index,utilization.gpu,memory.used",
                                "--format=csv,noheader", "-l", "15"], stdout=open(rd / "smi.csv", "w"),
                               stderr=subprocess.DEVNULL)
    except FileNotFoundError:
        smi = None
    rows = []
    for g in a.groups:
        model, procs, subs = g.split(":")
        procs, subs = int(procs), subs.split(",")
        nthr = str(max(1, a.cpu_per_gpu // procs))
        env = {**os.environ, "OMP_NUM_THREADS": nthr, "MKL_NUM_THREADS": nthr, "P120_TORCH_THREADS": nthr}
        label = f"{model}_p{procs}"
        cmd = [sys.executable, "-X", "utf8", str(CODE / "scripts" / "p120_layersel.py"), "--exp", a.exp,
               "--models", model, "--windows", a.window, "--subjects", *subs, "--procs", str(procs),
               "--out-root", str(rd / "sub" / label), *a.extra]
        t_start = time.strftime("%H:%M:%S")
        t0 = time.time()
        rc = subprocess.call(cmd, env=env, cwd=str(CODE))
        wall = time.time() - t0
        rows.append({"group": label, "model": model, "procs": procs, "units": len(subs), "threads": nthr,
                     "start": t_start, "wall_s": round(wall), "rc": rc})
        say(f"[BENCH] {label} units={len(subs)} threads={nthr} start={t_start} wall={wall:.0f}s rc={rc}")
    if smi:
        smi.terminate()
    with open(rd / "bench.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    say("SUMMARY_P120BENCH " + " ".join(f"{r['group']}={r['wall_s']}s/{r['units']}u" for r in rows) + f" run_dir={rd}")


if __name__ == "__main__":
    main()
