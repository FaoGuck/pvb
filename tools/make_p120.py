"""P120 T1 层与池化扫描（docs/15 第 7 节，2026-12-08 锁定）：生成 2 份实验配置 + 工作流。不手写。

配置：从合并主检验用的 E106_window_d1_tie.yaml / E106_window_d4.yaml 机械改出（试验、目标、交叉验证、正则网格、打平规则、
  置换与种子逐字不变 → 与 E106b 的经典 W1 / W4 逐被试配对），只改：exp_id；predictors 换成 select（3 个模型 ×
  全部层 × {meanpool, c4}）；windows = [W1, W4]；pca = [none]（合并检验只用 none）；D4 加 exclude_subjects: [CON015]
  （12-02 锁定：CON015 单列、不进检验，不跑省钱）
工作流：每个任务一个数据集 × 一组模型，按 --budget-min 到点收尾回传；分组与卡数按实测耗时在下面 TASKS 里定
用法：python tools/make_p120.py [--smoke]   （--smoke：只生成 1 人、REVE + CBraMod、W4、n_perm 1000 的计时任务）
"""
import argparse
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
EXP, WF = ROOT / "configs" / "experiments", ROOT / "workflows"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_p117 import B, rep  # noqa: E402

SELECT = {m: {"dir": m, "pools": ["meanpool", "c4"], "layers": "all"} for m in ("reve", "labram", "cbramod")}
SRC = {"d1": "E106_window_d1_tie", "d4": "E106_window_d4"}
D = {"d1": ("data/interim/d1/qc", f"{B}/s2r/data/interim/d1/qc/   # 只读借用 S2R（与合并主检验相同）",
            "data/features/d1", f"{B}/s2r/data/features/d1/   # 只读借用 S2R：全层表征（W1 / W4 × meanpool / c4）"),
     "d4": ("data/interim/d4/qc", f"{B}/pvb/data/interim/d4/qc/   # P113 qc 表（与合并主检验相同）",
            "data/features/d4", f"{B}/pvb/data/features/d4/   # P115 全层表征")}


def make_cfgs():
    for ds, src in SRC.items():
        text = (EXP / f"{src}.yaml").read_text(encoding="utf-8")
        cfg = yaml.safe_load(text)
        assert cfg["exp_id"] == src
        cfg["exp_id"] = f"P120_layersel_{ds}"
        del cfg["predictors"]
        cfg["select"] = SELECT
        cfg["windows"] = ["W1", "W4"]
        cfg["cv"]["pca"] = ["none"]
        if ds == "d4":
            cfg["exclude_subjects"] = ["CON015"]
        hdr = (f"# P120 T1 层与池化扫描（docs/15 第 7 节，2026-12-08 锁定）。由 tools/make_p120.py 从 {src}.yaml 生成，不要手改\n"
               "# 除 exp_id、predictors → select、windows、pca 只做 none" + ("、排除 CON015" if ds == "d4" else "") +
               f" 外，与 {src} 完全相同（试验、目标、正则网格、打平规则、置换与种子）\n"
               "# 运行：scripts/p120_layersel.py --exp configs/experiments/" + f"P120_layersel_{ds}.yaml\n")
        (EXP / f"P120_layersel_{ds}.yaml").write_text(hdr + yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False),
                                                      encoding="utf-8", newline="\n")


def task(name, ds, args, inner, TASK, step="scripts/p120_layersel.py"):
    d1, u1, d2, u2 = D[ds]
    t = TASK
    t = rep(t, "  - name: run\n", f"  - name: {name}\n")
    t = rep(t, "export PRJ_RUN_ID={{workflow_id}}\n", "export PRJ_RUN_ID={{workflow_id}}_" + name + "\n")
    t = rep(t, "      PRJ_STEP: scripts/s00_hello.py          # ★1", f"      PRJ_STEP: {step}")
    t = rep(t, '      PRJ_ARGS: ""   # ★2', f'      PRJ_ARGS: "{args}"')
    t = rep(t, "      PRJ_DATA_IN: data/audit/d1        # ★3", f"      PRJ_DATA_IN: {d1}")
    t = rep(t, "      PRJ_DATA_IN2: data/audit/d1_copy   # ★3b", f"      PRJ_DATA_IN2: {d2}")
    t = rep(t, "PYTHONPATH=$PRJ_CODE MPLBACKEND=Agg $PY $PRJ_STEP $PRJ_ARGS",
            f"PYTHONPATH=$PRJ_CODE MPLBACKEND=Agg timeout {inner}m $PY $PRJ_STEP $PRJ_ARGS")
    t = rep(t, f"    - url: {B}/s2r/data/audit/d1/   # ★4（hello：只读借用 S2R 的小目录）\n", f"    - url: {u1}\n")
    t = rep(t, f"    - url: {B}/s2r/data/audit/d1/   # ★4b（hello：同一个小目录再拉一次）\n", f"    - url: {u2}\n")
    return t


def make_wf(name: str, tasks: list, gpu: int, head: str, step="scripts/p120_layersel.py"):
    src = (WF / "pvb-run2.yaml").read_text(encoding="utf-8")
    TASK = src[src.index("  - name: run\n"): src.index("  timeout:\n")]
    T = [task(n, ds, args, inner, TASK, step) for n, ds, args, inner in tasks]
    total = sum(inner + 20 for *_, inner in tasks)
    body = (f"workflow:\n  name: {name}\n  resources:\n    default:\n      gpu: {gpu}\n      cpu: {15 * gpu}\n"
            f"      memory: {90 * gpu}Gi\n      storage: 150Gi\n      platform: l20\n  tasks:\n" + "".join(T) +
            f"  timeout:\n    exec_timeout: {total}m\n")
    (WF / f"{name}.yaml").write_text(head + f"# exec_timeout 按全部任务合计（{total} min）\n" + body, encoding="utf-8", newline="\n")


# 全量：按实测耗时定（tools/make_p120.py 里改这里再生成）。(任务名, 数据集, 模型, 窗口)
GPU, BUDGET, INNER = 4, 105, 120
FULL = [("d1_reve_w4", "d1", "reve", "W4"), ("d1_reve_w1", "d1", "reve", "W1"),
        ("d1_lc", "d1", "labram cbramod", "W1 W4"),
        ("d4_reve", "d4", "reve", "W1 W4"), ("d4_lc", "d4", "labram cbramod", "W1 W4")]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--bench", action="store_true")
    a = ap.parse_args()
    make_cfgs()
    if a.bench:
        # bench-1（7560f89，不开 MPS）：REVE 3 进程 1445 s/单元、CBraMod 4 进程 451 s/单元，与单进程几乎相同（分时轮流）
        # bench-2：开 MPS 再测（先 CBraMod 4 进程，与 bench-1 直接对比；再 REVE 4 进程、CBraMod 8 进程看能堆到多少）
        args = ("--groups cbramod:4:283,711,718,728 reve:4:283,711,718,728 "
                "cbramod:8:283,711,718,728,734,735,739,743 --extra --mps")
        make_wf("pvb-p120-bench", [("bench", "d1", args, 120)], 1,
                "# pvb-p120-bench：P120 一卡多进程 + CUDA MPS 吞吐实测（1 卡，D1 W4；同时记 nvidia-smi）。由 tools/make_p120.py --bench 生成，不要手改\n"
                "# 对照：单进程单元 REVE 1477 s、CBraMod 474 s；不开 MPS 时 CBraMod 4 进程 4 人墙钟 1804 s → 定全量每卡进程数与卡数\n",
                step="scripts/p120_bench.py")
        print("工作流 workflows/pvb-p120-bench.yaml")
    elif a.smoke:
        args = "--exp configs/experiments/P120_layersel_d1.yaml --subjects 283 --models reve cbramod --windows W4 --procs 2"
        make_wf("pvb-p120-smoke", [("timing", "d1", args, 60)], 2,
                "# pvb-p120-smoke：P120 计时（D1 1 人 × REVE、CBraMod × W4，1000 次置换，2 进程各一卡）。由 tools/make_p120.py --smoke 生成，不要手改\n"
                "# 核对：SUMMARY_P120 units_ok=2/2；log 里每单元秒数 → 定全量的分组与卡数\n")
        print("配置 2 份；工作流 workflows/pvb-p120-smoke.yaml")
    else:
        tasks = [(n, ds, f"--exp configs/experiments/P120_layersel_{ds}.yaml --models {m} --windows {w} --budget-min {BUDGET}", INNER)
                 for n, ds, m, w in FULL]
        make_wf("pvb-p120-full", tasks, GPU,
                "# pvb-p120-full：P120 T1 层与池化扫描（docs/15 第 7 节）。由 tools/make_p120.py 生成，不要手改\n"
                f"# {len(FULL)} 个任务同时跑、各 {GPU} 卡；启动器预算 {BUDGET} min（之后不再开始新单元）、外层 timeout {INNER} min\n"
                "# 核对：每个任务 SUMMARY_P120 units_ok=全部、skipped=0\n")
        print("配置 2 份；工作流 workflows/pvb-p120-full.yaml")
