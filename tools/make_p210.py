"""生成 P210 可达上限诊断的工作流（2026-12-03，docs/10 🔒）。以 workflows/pvb-run2.yaml（两个数据目录，已跑通）为模板，
task() 的改法照抄 tools/make_p116b_merged.py；不手写 YAML。
  pvb-p210-structure   第一阶段：S1 / S2 / S3（不含模型），输入只要 P202 标签 + P204 观测池（≈ 3 GB），CPU，56 进程
                       预计 ≈ 10 min、4 卡节点 ≈ ¥2
第二阶段（B3 + S + M）要 t2/d5/fm/，等 pvb-p206x-ext-chain-1 结束后再生成（避免同时大量读 Bucket）。
用法：python tools/make_p210.py
"""
from pathlib import Path

WF = Path(__file__).resolve().parents[1] / "workflows"
src = (WF / "pvb-run2.yaml").read_text(encoding="utf-8")
TASK = src[src.index("  - name: run\n"): src.index("  timeout:\n")]
B = "s3://tenant-vww8n20rmcahx6ur-20260904-1fbu"


def rep(s, a, b):
    assert s.count(a) == 1, a[:70]
    return s.replace(a, b)


def task(name, args, inner):
    t = TASK
    t = rep(t, "  - name: run\n", f"  - name: {name}\n")
    t = rep(t, "export PRJ_RUN_ID={{workflow_id}}\n", "export PRJ_RUN_ID={{workflow_id}}_" + name + "\n")
    t = rep(t, "      PRJ_STEP: scripts/s00_hello.py          # ★1", "      PRJ_STEP: scripts/p210_structure.py")
    t = rep(t, '      PRJ_ARGS: ""   # ★2', f'      PRJ_ARGS: "{args}"')
    t = rep(t, "      PRJ_DATA_IN: data/audit/d1        # ★3", "      PRJ_DATA_IN: data/t2/d5/ccep_labels")
    t = rep(t, "      PRJ_DATA_IN2: data/audit/d1_copy   # ★3b", "      PRJ_DATA_IN2: data/t2/d5/observation")
    t = rep(t, "      PIP_CONFIG_FILE: /dev/null\n",
            "      PIP_CONFIG_FILE: /dev/null\n" + "".join(f'      {k}_NUM_THREADS: "1"\n' for k in ("OMP", "MKL", "OPENBLAS")))
    t = rep(t, "PYTHONPATH=$PRJ_CODE MPLBACKEND=Agg $PY $PRJ_STEP $PRJ_ARGS",
            f"PYTHONPATH=$PRJ_CODE MPLBACKEND=Agg timeout {inner}m $PY $PRJ_STEP $PRJ_ARGS")
    t = rep(t, f"    - url: {B}/s2r/data/audit/d1/   # ★4（hello：只读借用 S2R 的小目录）\n",
            f"    - url: {B}/pvb/data/t2/d5/ccep_labels/   # P202 标签\n")
    t = rep(t, f"    - url: {B}/s2r/data/audit/d1/   # ★4b（hello：同一个小目录再拉一次）\n",
            f"    - url: {B}/pvb/data/t2/d5/observation/   # P204 观测池与电极表\n")
    return t


head = ("# pvb-p210-structure：P210 T2 可达上限诊断第一阶段（S1 刺激电流、S2 患者内结构先验、S3 人群先验；docs/10 🔒 2026-12-03，探索性）\n"
        "# 由 tools/make_p210.py 从 pvb-run2.yaml 生成，不要手改；73 人、只做题 B；CPU 56 进程\n"
        "# 预计 ≈ 10 min、≈ ¥2；核对 SUMMARY exp=P210_structure_d5 subjects=73/74 fail=0；B3 的患者中位应 = P205b / P206 的 0.496\n")
body = ("workflow:\n  name: pvb-p210-structure\n  resources:\n    default:\n      gpu: 4\n      cpu: 60\n      memory: 360Gi\n"
        "      storage: 50Gi\n      platform: l20\n  tasks:\n" + task("base", "--subjects all --procs 56", 50) + "  timeout:\n    exec_timeout: 70m\n")
(WF / "pvb-p210-structure.yaml").write_text(head + body, encoding="utf-8", newline="\n")
print("ok")
