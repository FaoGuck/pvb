"""生成 T1 合并主检验的补跑工作流 pvb-p116b-merged（2026-12-02，00 第 14 节“T1 合并主检验的写法”①）。
以 workflows/pvb-run2.yaml 为模板，task() 照抄 tools/make_p113_d4.py（同一种改法），不手写 YAML。
4 个任务同时跑、各 4 卡、互不依赖（表征与特征都已有：D4 = P114 / P115，D1 = S2R 只读借用）：
  d1_a     E106b → E106（_d1_tie）                 S2R D1 实测（4 卡）：E106b ≈ 35 min、E106 ≈ 37 min
  d1_b     E108 → E104（_d1_tie）                  E108 ≈ 17 min、E104 ≈ 56 min
  d4_main  E106b → E108 → E106 → E104（_d4）       D4 按 P116 实测（E101 5 min、E103 11 min）推算 ≈ 7 + 16 + 32 + 53 min
  d4_sval  同上（_d4_sval）
每个任务里按从快到慢排；到时间预算（--budget-min）就收尾回传，最多丢掉最后一个（最慢的 E104）。
用法：python tools/make_p116b_merged.py
"""
from pathlib import Path

WF = Path(__file__).resolve().parents[1] / "workflows"
src = (WF / "pvb-run2.yaml").read_text(encoding="utf-8")
TASK = src[src.index("  - name: run\n"): src.index("  timeout:\n")]
B = "s3://tenant-vww8n20rmcahx6ur-20260904-1fbu"
ENV3 = dict(url=f"{B}/s2r/env/s2r-env-3/", sha="83d7201844ec4d886b4971c6e7a72ab7c658e642f3ca3cd5a41d196b961eb67f",
            tar="s2r-venv.tar.gz", py="/osmo/run/workspace/envs/s2r/bin/python")
BUDGET, INNER, OUTER = 140, 150, 170


def rep(s, a, b):
    assert s.count(a) == 1, a[:70]
    return s.replace(a, b)


def task(name, args, d1, u1, d2, u2):
    e, t = ENV3, TASK
    t = rep(t, "  - name: run\n", f"  - name: {name}\n")
    t = rep(t, "export PRJ_RUN_ID={{workflow_id}}\n", "export PRJ_RUN_ID={{workflow_id}}_" + name + "\n")
    t = rep(t, "      PRJ_STEP: scripts/s00_hello.py          # ★1", "      PRJ_STEP: scripts/p11x_d4_launch.py")
    t = rep(t, '      PRJ_ARGS: ""   # ★2', f'      PRJ_ARGS: "{args}"')
    t = rep(t, "      PRJ_DATA_IN: data/audit/d1        # ★3", f"      PRJ_DATA_IN: {d1}")
    t = rep(t, "      PRJ_DATA_IN2: data/audit/d1_copy   # ★3b", f"      PRJ_DATA_IN2: {d2}")
    t = rep(t, "EXPECT=83d7201844ec4d886b4971c6e7a72ab7c658e642f3ca3cd5a41d196b961eb67f", f"EXPECT={e['sha']}")
    t = rep(t, "PY=/osmo/run/workspace/envs/s2r/bin/python", f"PY={e['py']}")
    t = rep(t, "PYTHONPATH=$PRJ_CODE MPLBACKEND=Agg $PY $PRJ_STEP $PRJ_ARGS",
            f"PYTHONPATH=$PRJ_CODE MPLBACKEND=Agg timeout {INNER}m $PY $PRJ_STEP $PRJ_ARGS")
    t = rep(t, f"    - url: {B}/s2r/data/audit/d1/   # ★4（hello：只读借用 S2R 的小目录）\n", f"    - url: {u1}\n")
    t = rep(t, f"    - url: {B}/s2r/data/audit/d1/   # ★4b（hello：同一个小目录再拉一次）\n", f"    - url: {u2}\n")
    return t


def exps(names, tag):
    full = {"E104": "E104_random_init", "E106": "E106_window", "E106b": "E106b_window_classical", "E108": "E108_pool"}
    return ",".join(f"configs/experiments/{full[n]}{tag}.yaml" for n in names)


def probe(names, tag):
    return f"--stage probe --budget-min {BUDGET} --exps {exps(names, tag)}"


D1 = ("data/interim/d1/qc", f"{B}/s2r/data/interim/d1/qc/   # 只读借用 S2R（与 P101b 相同）",
      "data/features/d1", f"{B}/s2r/data/features/d1/   # 只读借用 S2R：经典特征 + 表征（含随机初始化）")
D4 = ("data/interim/d4/qc", f"{B}/pvb/data/interim/d4/qc/   # P113",
      "data/features/d4", f"{B}/pvb/data/features/d4/   # P114 经典特征 + P115 表征")
T = [
    task("d1_a", probe(["E106b", "E106"], "_d1_tie"), *D1),
    task("d1_b", probe(["E108", "E104"], "_d1_tie"), *D1),
    task("d4_main", probe(["E106b", "E108", "E106", "E104"], "_d4"), *D4),
    task("d4_sval", probe(["E106b", "E108", "E106", "E104"], "_d4_sval"), *D4),
]
total = OUTER * len(T)
head = ("# pvb-p116b-merged：T1 合并主检验（D1 + D4）的补跑探测——E104 / E106 / E106b / E108 的 D1 _tie、D4 主分析、D4 S_val。"
        "由 tools/make_p116b_merged.py 从 pvb-run2.yaml 生成（2026-12-02），不要手改\n"
        "# 写法 00 第 14 节 12-02（看 D4 数字之前锁定）；配置由 tools/make_t1_merged_cfgs.py 从 D1 原配置机械生成\n"
        "# 4 个任务同时跑、各 4 卡（PVB 同时 ≈ 20 卡，含 P206 串联提取）；预计墙钟 ≈ 1.2–1.8 h\n"
        "#   花费 ≈ 4 任务 × 4 卡 × ≈ 1.5 h × ¥2.8 ≈ ¥65\n"
        f"# exec_timeout 按“全部任务合计”设（{total} min）；每个任务外层 timeout {INNER} min、启动器预算 {BUDGET} min，到点收尾回传\n"
        "# 核对：每个任务 SUMMARY_LAUNCH ok=N/N、各实验 SUMMARY_S8 subjects_ok（D1 20/20、D4 13/13）\n")
body = ("workflow:\n  name: pvb-p116b-merged\n  resources:\n    default:\n      gpu: 4\n      cpu: 60\n      memory: 360Gi\n"
        "      storage: 150Gi\n      platform: l20\n  tasks:\n" + "".join(T) + f"  timeout:\n    exec_timeout: {total}m\n")
(WF / "pvb-p116b-merged.yaml").write_text(head + body, encoding="utf-8", newline="\n")

# 2026-12-02 补：pvb-p116b-merged-1 的 d4_main 里 E104_random_init_d4 排在最后、到时间预算被终止（rc=124，其余 11 个都完成）
# → 单独一个任务重跑它（S_val 版本的 E104 在同一工作流里约 40 min 跑完）
T2 = [task("d4_main_e104", probe(["E104"], "_d4"), *D4)]
head2 = ("# pvb-p116c-e104-d4：只重跑 E104_random_init_d4（D4 主分析的随机初始化 W4）。由 tools/make_p116b_merged.py 生成（2026-12-02），不要手改\n"
         "# 原因：pvb-p116b-merged-1 的 d4_main 到启动器预算被终止；预计 ≈ 40–60 min、4 卡 ≈ ¥10\n"
         "# 核对：SUMMARY_LAUNCH ok=1/1、SUMMARY_S8 subjects_ok=13/13\n")
body2 = ("workflow:\n  name: pvb-p116c-e104-d4\n  resources:\n    default:\n      gpu: 4\n      cpu: 60\n      memory: 360Gi\n"
         "      storage: 150Gi\n      platform: l20\n  tasks:\n" + "".join(T2) + f"  timeout:\n    exec_timeout: {OUTER}m\n")
(WF / "pvb-p116c-e104-d4.yaml").write_text(head2 + body2, encoding="utf-8", newline="\n")
print("ok")
