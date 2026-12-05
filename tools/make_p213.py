"""生成 P213 模拟正对照第一阶段的工作流 pvb-p213-sim（docs/13 🔒 2026-12-05，探索性）。不手写 YAML：
以 workflows/pvb-p2full-t2.yaml（已在平台跑通）的 t2raw 任务为模板（与 tools/make_p212.py 的 eval 任务同一改法），一个任务：
  sim   scripts/p213_sim_eval.py --conds grid --subjects all --procs 56
        输入只要 data/t2/d5/ccep_labels（标签长表 = 几何与刺激计划）与 data/t2/d5/observation（段表、通道表、电极坐标）；
        不拷 ds004080 原始数据。路径 E（端到端 BIDS）在本地跑（scripts/p213_path_e.py）
预计：32 个条件 × 20 名虚拟患者 = 640 个任务，按本地实测单任务耗时估（见 docs/13 第 8 节与 05 交接）；4 卡节点只用 CPU。
用法：python tools/make_p213.py [--inner 150]
"""
import argparse
from pathlib import Path

WF = Path(__file__).resolve().parents[1] / "workflows"
src = (WF / "pvb-p2full-t2.yaml").read_text(encoding="utf-8")
T_RAW = src[src.index("  - name: t2raw\n"): src.index("  - name: t2base\n")]
B = "s3://tenant-vww8n20rmcahx6ur-20260904-1fbu"


def rep(s, a, b):
    assert s.count(a) == 1, a[:70]
    return s.replace(a, b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inner", type=int, default=150, help="脚本外层 timeout（分钟）；exec_timeout = inner + 30")
    ap.add_argument("--args", default="--conds grid --subjects all --procs 56")
    ap.add_argument("--name", default="pvb-p213-sim")
    a = ap.parse_args()
    t = T_RAW
    t = rep(t, "  - name: t2raw\n", "  - name: sim\n")
    t = rep(t, "export PRJ_RUN_ID={{workflow_id}}_t2raw", "export PRJ_RUN_ID={{workflow_id}}_sim")
    t = rep(t, "      PRJ_STEP: scripts/p2full_t2.py          # ★1", "      PRJ_STEP: scripts/p213_sim_eval.py")
    t = rep(t, '      PRJ_ARGS: "--stage raw --procs 32"      # ★2（P202 → P203 → P204，全部患者）', f'      PRJ_ARGS: "{a.args}"')
    t = rep(t, "          PYTHONPATH=$PRJ_CODE MPLBACKEND=Agg $PY $PRJ_STEP $PRJ_ARGS\n",
            f"          PYTHONPATH=$PRJ_CODE MPLBACKEND=Agg MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "
            f"timeout {a.inner}m $PY $PRJ_STEP $PRJ_ARGS\n")
    t = rep(t, "      PRJ_DATA_IN: data/raw/ds004080   # 只用于日志", "      PRJ_DATA_IN: data/t2/d5   # 只用于日志")
    t = rep(t, "        D5=$ROOT/data/raw/ds004080\n        mkdir -p $D5 && cp -as {{input:2}}/. $D5/ && DATA_OK=OK\n",
            "        T2=$ROOT/data/t2/d5\n"
            "        mkdir -p $T2/ccep_labels $T2/observation && cp -as {{input:2}}/. $T2/ccep_labels/ && "
            "cp -as {{input:3}}/. $T2/observation/ && DATA_OK=OK\n")
    i = t.index("        echo \"data_in: $(ls -d $D5/sub-*")
    j = t.index("\n", i) + 1
    t = t[:i] + ("        echo \"data_in: 标签 $(ls $T2/ccep_labels/*_labels.parquet | wc -l) 人；"
                 "段表 $(find -L $T2/observation -name '*_segments.parquet' | wc -l) 个 run（应为 74 人、117 个 run）\"\n") + t[j:]
    t = rep(t, f"    - url: {B}/pvb/data/raw/ds004080/   # 全量 ≈ 269 GiB（Bucket 内网）\n",
            f"    - url: {B}/pvb/data/t2/d5/ccep_labels/   # P202 标签（几何与刺激计划）\n"
            f"    - url: {B}/pvb/data/t2/d5/observation/   # P204 段表、通道表、电极坐标\n")
    head = (f"# {a.name}：P213 模拟正对照第一阶段（路径 F；docs/13 🔒 2026-12-05，探索性）\n"
            "# 由 tools/make_p213.py 从 pvb-p2full-t2.yaml 的 t2raw 任务生成，不要手改\n"
            f"# 参数：{a.args}；脚本 timeout {a.inner} min\n"
            "# 核对：data_in 行 74 人 / 117 个 run；SUMMARY exp=P213_sim_d5 tasks=… ok=… fail=0；之后本地 scripts/p213_summary.py\n")
    body = (f"workflow:\n  name: {a.name}\n  resources:\n    default:\n      gpu: 4\n      cpu: 60\n      memory: 360Gi\n"
            "      storage: 100Gi\n      platform: l20\n  tasks:\n" + t + f"  timeout:\n    exec_timeout: {a.inner + 30}m\n")
    (WF / f"{a.name}.yaml").write_text(head + body, encoding="utf-8", newline="\n")
    print("ok", WF / f"{a.name}.yaml")


if __name__ == "__main__":
    main()
