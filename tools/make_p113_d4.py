"""生成 T1 / D4 的 P113–P116 工作流（2026-12-02）。以 workflows/pvb-run2.yaml（两个数据目录的通用运行器）为模板，不手写 YAML。

一个工作流、5 个任务（同一时刻最多 3 个在跑；输入都走 Bucket 内网，最大的是 P111 派生 ≈ 48 GiB，只有 p113 拷）：
  p113        CPU（13 进程）  scripts/p113_d4_epoch.py            读 derived/d4/cont + t1/d4/targets → interim/d4/{epochs_pre,qc}
  p114        CPU             scripts/s06_features_classical.py   --dataset d4 → features/d4/classical            （等 p113）
  p115        4 卡            scripts/p11x_d4_launch.py embed      s07 × 4 进程 → features/d4/embeddings（环境 s2r-env-fm-1）（等 p113）
  p116_main   4 卡            scripts/p11x_d4_launch.py probe      E101 / E103 / E110 的 D4 主分析                     （等 p114、p115）
  p116_sval   4 卡            同上                                 同三个实验的 S_val 版本                              （等 p114、p115）
下游任务的数据从 Bucket 读（上游回传之后才开始，`- task:` 只用来排先后）；每个任务外面套 timeout，到点收尾、回传已有结果。
用法：python tools/make_p113_d4.py
"""
from pathlib import Path

WF = Path(__file__).resolve().parents[1] / "workflows"
src = (WF / "pvb-run2.yaml").read_text(encoding="utf-8")
TASK = src[src.index("  - name: run\n"): src.index("  timeout:\n")]
B = "s3://tenant-vww8n20rmcahx6ur-20260904-1fbu"
ENV = {
    "env3": dict(url=f"{B}/s2r/env/s2r-env-3/", sha="83d7201844ec4d886b4971c6e7a72ab7c658e642f3ca3cd5a41d196b961eb67f",
                 tar="s2r-venv.tar.gz", py="/osmo/run/workspace/envs/s2r/bin/python"),
    "fm": dict(url=f"{B}/s2r/env/s2r-env-fm-1/", sha="e3aaa3e7217e89e42de0a3a152481ec066f5a3e6a11815f8c233001c231110df",
               tar="s2r-venv-fm.tar.gz", py="/osmo/run/workspace/envs/s2r-fm/bin/python"),
}


def rep(s, a, b):
    assert s.count(a) == 1, a[:70]
    return s.replace(a, b)


def task(name, env, step, args, d1, u1, d2, u2, deps, inner_min, threads=None):
    e = ENV[env]
    t = TASK
    t = rep(t, "  - name: run\n", f"  - name: {name}\n")
    t = rep(t, "export PRJ_RUN_ID={{workflow_id}}\n", "export PRJ_RUN_ID={{workflow_id}}_" + name + "\n")
    t = rep(t, "      PRJ_STEP: scripts/s00_hello.py          # ★1", f"      PRJ_STEP: {step}")
    t = rep(t, '      PRJ_ARGS: ""   # ★2', f'      PRJ_ARGS: "{args}"')
    t = rep(t, "      PRJ_DATA_IN: data/audit/d1        # ★3", f"      PRJ_DATA_IN: {d1}")
    t = rep(t, "      PRJ_DATA_IN2: data/audit/d1_copy   # ★3b", f"      PRJ_DATA_IN2: {d2}")
    if threads:
        t = rep(t, "      PIP_CONFIG_FILE: /dev/null\n",
                "      PIP_CONFIG_FILE: /dev/null\n" + "".join(f'      {k}_NUM_THREADS: "{threads}"\n' for k in ("OMP", "MKL", "OPENBLAS")))
    t = rep(t, "EXPECT=83d7201844ec4d886b4971c6e7a72ab7c658e642f3ca3cd5a41d196b961eb67f", f"EXPECT={e['sha']}")
    t = rep(t, "GOT=$(sha256sum {{input:0}}/s2r-venv.tar.gz", "GOT=$(sha256sum {{input:0}}/" + e["tar"])
    t = rep(t, "tar -xzf {{input:0}}/s2r-venv.tar.gz", "tar -xzf {{input:0}}/" + e["tar"])
    t = rep(t, "PY=/osmo/run/workspace/envs/s2r/bin/python", f"PY={e['py']}")
    t = rep(t, "PYTHONPATH=$PRJ_CODE MPLBACKEND=Agg $PY $PRJ_STEP $PRJ_ARGS",
            f"PYTHONPATH=$PRJ_CODE MPLBACKEND=Agg timeout {inner_min}m $PY $PRJ_STEP $PRJ_ARGS")
    t = rep(t, f"    - url: {B}/s2r/env/s2r-env-3/\n", f"    - url: {e['url']}\n")
    t = rep(t, f"    - url: {B}/s2r/data/audit/d1/   # ★4（hello：只读借用 S2R 的小目录）\n", f"    - url: {u1}\n")
    dep = "".join(f"    - task: {d}             # 等它结束、回传之后才开始（数据从上面的 Bucket 目录读）\n" for d in deps)
    t = rep(t, f"    - url: {B}/s2r/data/audit/d1/   # ★4b（hello：同一个小目录再拉一次）\n", f"    - url: {u2}\n" + dep)
    return t


P = f"{B}/pvb/data"
EXPS = "configs/experiments/{e}_d4{tag}.yaml"
exps = lambda tag: ",".join(EXPS.format(e=e, tag=tag) for e in ["E101_classical", "E103_fm", "E110_history"])  # noqa: E731
T = [
    ("p113", task("p113", "env3", "scripts/p113_d4_epoch.py", "--procs 13",
                  "data/derived/d4/cont", f"{P}/derived/d4/cont/   # P111 的连续派生（≈ 48 GiB）",
                  "data/t1/d4/targets", f"{P}/t1/d4/targets/   # P112 的目标表", [], 60, threads=4), 90),
    ("p114", task("p114", "env3", "scripts/s06_features_classical.py", "--dataset d4",
                  "data/interim/d4/epochs_pre", f"{P}/interim/d4/epochs_pre/   # P113",
                  "data/interim/d4/qc", f"{P}/interim/d4/qc/   # P113（方向性检查用）", ["p113"], 60), 90),
    ("p115", task("p115", "fm", "scripts/p11x_d4_launch.py", "--stage embed --budget-min 110",
                  "data/interim/d4/epochs_pre", f"{P}/interim/d4/epochs_pre/   # P113",
                  "data/models", f"{B}/s2r/data/models/   # S2R 的三模型权重（只读借用，与 D1 的 S7 相同）", ["p113"], 120), 150),
    ("p116_main", task("p116_main", "env3", "scripts/p11x_d4_launch.py", f"--stage probe --budget-min 100 --exps {exps('')}",
                       "data/interim/d4/qc", f"{P}/interim/d4/qc/   # P113",
                       "data/features/d4", f"{P}/features/d4/   # P114 经典特征 + P115 表征", ["p114", "p115"], 110), 140),
    ("p116_sval", task("p116_sval", "env3", "scripts/p11x_d4_launch.py", f"--stage probe --budget-min 100 --exps {exps('_sval')}",
                       "data/interim/d4/qc", f"{P}/interim/d4/qc/   # P113",
                       "data/features/d4", f"{P}/features/d4/   # P114 经典特征 + P115 表征", ["p114", "p115"], 110), 140),
]
total = sum(m for *_, m in T)
head = ("# pvb-p113-116-d4：T1 / D4 的 P113 切片 → P114 经典特征 ∥ P115 三模型表征 → P116 探测（主分析 ∥ S_val）。"
        "由 tools/make_p113_d4.py 从 pvb-run2.yaml 生成（2026-12-02），不要手改\n"
        "# 参数与 D1 相同（00 第 4 节）；D4 不得不改的几处在 configs/datasets/p_d4_ds004024.yaml 的 p113；实验配置 configs/experiments/E1{01,03,10}_*_d4{,_sval}.yaml\n"
        "# 预计（北京时间墙钟）：p113 ≈ 25 min → p114 ≈ 15 min ∥ p115 ≈ 80 min → p116 两个各 ≈ 50 min；合计 ≈ 2.7 h；每个任务 4 卡的节点（CPU 任务也申请 4 卡拿 CPU / 内存）\n"
        "#   花费 ≈ 4 卡 × (0.4 + 0.3 + 1.4 + 0.9 + 0.9) h × ¥2.8 ≈ ¥45\n"
        f"# exec_timeout 按“全部任务合计”设（{total} min）；若平台按任务算，每个任务也有外层 timeout 兜底（到点收尾回传）\n"
        "# 核对：p113 日志 SUMMARY 的 flips=0（与 P112 的 150 µV 判定逐试验一致）、main_set；p114 SUMMARY_S6 subjects_ok=13/13；"
        "p115 四个 SUMMARY_S7；p116 SUMMARY_LAUNCH ok=3/3\n")
body = ("workflow:\n  name: pvb-p113-116-d4\n  resources:\n    default:\n      gpu: 4\n      cpu: 60\n      memory: 360Gi\n"
        "      storage: 150Gi\n      platform: l20\n  tasks:\n" + "".join(t for _, t, _ in T) + f"  timeout:\n    exec_timeout: {total}m\n")
(WF / "pvb-p113-116-d4.yaml").write_text(head + body, encoding="utf-8", newline="\n")
print("ok")
