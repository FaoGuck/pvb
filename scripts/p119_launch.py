#!/usr/bin/env python
"""P119 / P119b / P123 / P215-T1 的启动器（2026-12-08）：在一个云任务里依次跑 --jobs 给的几个“脚本:配置”，到时间预算就收尾
（超时被杀什么都不回传）。复用 scripts/p11x_d4_launch.py 的 launch()（只 import，不改它）。
--jobs  逗号分隔，每项 “scripts/p119_probe.py:configs/experiments/E119_state_d1.yaml”
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

CODE = Path(os.environ["PRJ_CODE"])
sys.path.insert(0, str(CODE / "scripts"))
import p11x_d4_launch as L  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--budget-min", type=float, default=100)
    a = ap.parse_args()
    jobs = []
    for item in [x for x in a.jobs.split(",") if x]:
        script, cfg = item.split(":")
        jobs.append((Path(cfg).stem, [script, "--exp", cfg], None))
    print(f"[launch] P119 组 GPU {L.n_gpus()} 张；{[j[0] for j in jobs]}", flush=True)
    rcs = L.launch(jobs, a.budget_min * 60, parallel=False, py=sys.executable)
    ok = sum(1 for v in rcs.values() if v == 0)
    print(f"SUMMARY_LAUNCH stage=p119 ok={ok}/{len(rcs)} rcs={rcs}", flush=True)
    sys.exit(0 if ok == len(rcs) else 1)


if __name__ == "__main__":
    main()
