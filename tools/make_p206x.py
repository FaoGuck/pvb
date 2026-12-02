"""生成 P206 稳健性检查 R3 / R4 的工作流 pvb-p206x-r34（2026-12-02，docs/08 🔒）。不手写 YAML：
以 workflows/pvb-p206d-eval.yaml（tools/make_p206d.py 生成、已在平台跑通）的 eval 任务为模板，只换任务名、运行编号、脚本、参数、超时。
  r3   scripts/p206x_eval.py --check R3 --n-pc 8,16,64,128（依次跑 4 个；只做题 B，每个估计 20–30 min）
  r4   scripts/p206x_eval.py --check R4（梯度提升树预测头，基线与模型同时换；估计 40–90 min）
两个任务并行，各 4 卡的节点（只用 CPU / 内存），每个只拷一份 t2/d5（≈ 15 GiB）。
用法：python tools/make_p206x.py
"""
from pathlib import Path

WF = Path(__file__).resolve().parents[1] / "workflows"
src = (WF / "pvb-p206d-eval.yaml").read_text(encoding="utf-8")
TASK = src[src.index("  - name: eval\n"): src.index("  timeout:\n")]
ALL12 = "brainbert,brainbert-rand,popt,popt-rand,mvpformer_s,mvpformer_s-rand,mvpformer_m,mvpformer_m-rand,chronos,chronos-rand,moment,moment-rand"


def rep(s, a, b):
    assert s.count(a) == 1, a[:70]
    return s.replace(a, b)


def task(name, args, inner):
    t = TASK
    t = rep(t, "  - name: eval\n", f"  - name: {name}\n")
    t = rep(t, "export PRJ_RUN_ID={{workflow_id}}_eval\n", "export PRJ_RUN_ID={{workflow_id}}_" + name + "\n")
    t = rep(t, "      PRJ_STEP: scripts/p206_eval.py\n", "      PRJ_STEP: scripts/p206x_eval.py\n")
    t = rep(t, f'      PRJ_ARGS: "--models {ALL12} --subjects all --procs 56"\n',
            f'      PRJ_ARGS: "{args} --models {ALL12} --subjects all --procs 56"\n')
    t = rep(t, "timeout 220m $PY", f"timeout {inner}m $PY")
    return t


T = [task("r3", "--check R3 --n-pc 8,16,64,128", 200), task("r4", "--check R4", 200)]
head = ("# pvb-p206x-r34：P206 稳健性检查 R3（PCA 维数 8 / 16 / 64 / 128）与 R4（梯度提升树预测头）。探索性，docs/08（🔒 2026-12-02）\n"
        "# 由 tools/make_p206x.py 从 pvb-p206d-eval.yaml 生成，不要手改；73 人 × 12 个版本，只做题 B\n"
        "# 两个任务并行、各 4 卡节点（只用 CPU）；预计墙钟 ≈ 1.5–2 h，花费 ≈ 2 × 4 卡 × 1.7 h × ¥2.8 ≈ ¥40\n"
        "# 核对：每个运行 SUMMARY exp=P206x_… subjects=73/74 fail=0（r3 有 4 行）；n_pc = 32 已在本地与 P206 逐位一致\n")
body = ("workflow:\n  name: pvb-p206x-r34\n  resources:\n    default:\n      gpu: 4\n      cpu: 60\n      memory: 360Gi\n"
        "      storage: 100Gi\n      platform: l20\n  tasks:\n" + "".join(T) + "  timeout:\n    exec_timeout: 480m\n")
(WF / "pvb-p206x-r34.yaml").write_text(head + body, encoding="utf-8", newline="\n")
print("ok")
