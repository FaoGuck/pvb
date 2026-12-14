"""P124 去漂移变体 + P125 多阶历史（docs/21 第 1、2 节 🔒 2026-12-14）：生成实验配置 + 工作流 pvb-p124-detrend。不手写。

配置：与 tools/make_p117.py 同法，从 T1 合并主检验用的配置（<exp>_d1_tie.yaml、<exp>_d4.yaml）机械改出：
    _p124cd  目标列 mep_resid → mep_cd（y_cont、y_bin 两处）；keep_column keep_W3 → keep_W3_CD
    _p124ld  目标列 mep_resid → mep_ld（y_cont、y_bin 两处；保留试验不变）
    _p125    只有 E110：主目标不变，加 P125 预测器
  E110 的三个版本（cd / ld / p125）都加 P125 预测器：prev2（lags 1–2）、prev5（lags 1–5）、classical_W4_prev5、classical_W1_prev5
  （历史特征 kind causal、window 25，与 prev1 相同；组合预测器里历史列不惩罚，同 classical_W4_prev1）
  省钱删减同 P117（不影响合并检验族）：pca → [none]；E106b 只留 classical_W1 / W4；E106 去 W2 与 classical_W05；E108 只留 reve_c4
数据：qc 表换成 scripts/p124_variants.py 生成的副本（Bucket pvb/data/interim/{d1,d4}/qc_p124/ = qc_p117 全部列 + mep_cd / mep_ld /
  keep_W3_CD；原有 keep_W3、mep_resid 不变，所以 _p125 也用它），容器里挂到 data/interim/<ds>/qc
工作流：4 个任务（D1 / D4 × CD / LD）同时跑、各 4 卡；_p125 放在 CD 任务里
用法：python tools/make_p124.py
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXP, WF = ROOT / "configs" / "experiments", ROOT / "workflows"
B = "s3://tenant-vww8n20rmcahx6ur-20260904-1fbu"
ENV3_SHA = "83d7201844ec4d886b4971c6e7a72ab7c658e642f3ca3cd5a41d196b961eb67f"
BUDGET, INNER, OUTER = 140, 150, 170
FULL = {"E106b": "E106b_window_classical", "E108": "E108_pool", "E110": "E110_history", "E106": "E106_window", "E104": "E104_random_init"}
DROP = {"E106b": ["classical_W05", "classical_W2"], "E106": ["classical_W05", "reve_W2", "labram_W2", "cbramod_W2"],
        "E108": ["reve_meanpool", "reve_last1s", "labram_meanpool", "labram_last1s", "labram_c4",
                 "cbramod_meanpool", "cbramod_last1s", "cbramod_c4"]}
VAR = {"cd": "因果去漂移：目标 mep_cd（ln MEP − 当前及之前 50 个试验的中位数），保留 keep_W3_CD",
       "ld": "线性去趋势：目标 mep_ld（block 内对脉冲序号的直线残差），保留试验不变"}
P125 = """  prev2:                        # P125（docs/21 第 2 节）：前 2 个试验
    type: history
    kind: causal
    lags: [1, 2]
    window: 25
  prev5:                        # P125：前 5 个试验（= AR(5) 的线性形式）
    type: history
    kind: causal
    lags: [1, 2, 3, 4, 5]
    window: 25
  classical_W4_prev5:           # P125：经典 W4 + 前 5 个 MEP（历史列不惩罚）
    window: W4
    prefixes: [pow_W4_, loc_W4_, glob_W4_, slope_W4, offset_W4]
    columns: [mu_sin, mu_cos, mu_amp]
    history: {kind: causal, lags: [1, 2, 3, 4, 5], window: 25}
  classical_W1_prev5:           # P125：经典 W1 + 前 5 个 MEP
    window: W1
    prefixes: [pow_W1_, loc_W1_, glob_W1_, slope_W1, offset_W1]
    columns: [mu_sin, mu_cos, mu_amp]
    history: {kind: causal, lags: [1, 2, 3, 4, 5], window: 25}
"""


def rep(s, a, b, n=1):
    assert s.count(a) == n, (a[:60], s.count(a))
    return s.replace(a, b)


def drop_predictor(s: str, name: str) -> str:
    lines = s.split("\n")
    i = next(k for k, ln in enumerate(lines) if re.match(rf"^  {re.escape(name)}:", ln))
    j = i + 1
    while j < len(lines) and lines[j].startswith("    "):
        j += 1
    return "\n".join(lines[:i] + lines[j:])


def add_p125(s: str) -> str:
    return rep(s, "\ncv:\n", "\n" + P125 + "\ncv:\n")


def make_cfgs():
    names = {"cd": {"d1": [], "d4": []}, "ld": {"d1": [], "d4": []}}
    for short, base in FULL.items():
        for ds, src_tag in (("d1", "_d1_tie"), ("d4", "_d4")):
            s = (EXP / f"{base}{src_tag}.yaml").read_text(encoding="utf-8")
            for p in DROP.get(short, []):
                s = drop_predictor(s, p)
            if "pca: [none, 50]" in s:
                s = rep(s, "pca: [none, 50]", "pca: [none]")
            if short == "E110":
                s = add_p125(s)
                t = rep(s, f"exp_id: {base}{src_tag}\n", f"exp_id: {base}_{ds}_p125\n")
                hdr = (f"# P125 多阶历史（docs/21 第 2 节 🔒 2026-12-14）：{base}{src_tag} 主目标不变 + prev2 / prev5 / classical_W{{1,4}}_prev5。"
                       f"由 tools/make_p124.py 生成，不要手改\n")
                (EXP / f"{base}_{ds}_p125.yaml").write_text(hdr + t, encoding="utf-8", newline="\n")
                names["cd"][ds].append(f"{base}_{ds}_p125")
            for v, txt in VAR.items():
                t = rep(s, f"exp_id: {base}{src_tag}\n", f"exp_id: {base}_{ds}_p124{v}\n")
                t = rep(t, "    column: mep_resid", f"    column: mep_{v}", n=2)
                if v == "cd":
                    t = re.sub(r"(?m)^  keep_column: keep_W3(\s)", r"  keep_column: keep_W3_CD\1", t, count=1)
                    assert "keep_column: keep_W3_CD" in t
                hdr = (f"# P124 去漂移变体（docs/21 第 1 节 🔒 2026-12-14）：{base}{src_tag} 的变体 {v} = {txt}。"
                       f"由 tools/make_p124.py 生成，不要手改；为省钱只删了合并检验族用不到的预测器与 pca=50"
                       + ("；另加 P125 预测器" if short == "E110" else "") + "\n")
                name = f"{base}_{ds}_p124{v}"
                (EXP / f"{name}.yaml").write_text(hdr + t, encoding="utf-8", newline="\n")
                names[v][ds].append(name)
    return names


def task(name, args, d1, u1, d2, u2, TASK):
    t = TASK
    t = rep(t, "  - name: run\n", f"  - name: {name}\n")
    t = rep(t, "export PRJ_RUN_ID={{workflow_id}}\n", "export PRJ_RUN_ID={{workflow_id}}_" + name + "\n")
    t = rep(t, "      PRJ_STEP: scripts/s00_hello.py          # ★1", "      PRJ_STEP: scripts/p11x_d4_launch.py")
    t = rep(t, '      PRJ_ARGS: ""   # ★2', f'      PRJ_ARGS: "{args}"')
    t = rep(t, "      PRJ_DATA_IN: data/audit/d1        # ★3", f"      PRJ_DATA_IN: {d1}")
    t = rep(t, "      PRJ_DATA_IN2: data/audit/d1_copy   # ★3b", f"      PRJ_DATA_IN2: {d2}")
    t = rep(t, f"EXPECT={ENV3_SHA}", f"EXPECT={ENV3_SHA}")
    t = rep(t, "PYTHONPATH=$PRJ_CODE MPLBACKEND=Agg $PY $PRJ_STEP $PRJ_ARGS",
            f"PYTHONPATH=$PRJ_CODE MPLBACKEND=Agg timeout {INNER}m $PY $PRJ_STEP $PRJ_ARGS")
    t = rep(t, f"    - url: {B}/s2r/data/audit/d1/   # ★4（hello：只读借用 S2R 的小目录）\n", f"    - url: {u1}\n")
    t = rep(t, f"    - url: {B}/s2r/data/audit/d1/   # ★4b（hello：同一个小目录再拉一次）\n", f"    - url: {u2}\n")
    return t


def make_wf(names):
    src = (WF / "pvb-run2.yaml").read_text(encoding="utf-8")
    TASK = src[src.index("  - name: run\n"): src.index("  timeout:\n")]
    D = {"d1": ("data/interim/d1/qc", f"{B}/pvb/data/interim/d1/qc_p124/   # P124 变体 qc 表（qc_p117 + 3 列）",
                "data/features/d1", f"{B}/s2r/data/features/d1/   # 只读借用 S2R：经典特征 + 表征（含随机初始化）"),
         "d4": ("data/interim/d4/qc", f"{B}/pvb/data/interim/d4/qc_p124/   # P124 变体 qc 表（qc_p117 + 3 列）",
                "data/features/d4", f"{B}/pvb/data/features/d4/   # P114 经典特征 + P115 表征")}
    T = []
    for ds in ("d1", "d4"):
        for v in VAR:
            order = sorted(names[v][ds], key=lambda n: (["E106b", "E108", "E110", "E106", "E104"].index(
                next(k for k, b in FULL.items() if n.startswith(b + "_"))), n))
            exps = ",".join(f"configs/experiments/{n}.yaml" for n in order)
            T.append(task(f"{ds}_{v}", f"--stage probe --budget-min {BUDGET} --exps {exps}", *D[ds], TASK))
    total = OUTER * len(T)
    head = ("# pvb-p124-detrend：P124 去漂移变体（CD 因果 / LD 线性）× D1、D4，外加 P125 多阶历史（主目标）。由 tools/make_p124.py 从"
            " pvb-run2.yaml 生成（2026-12-14），不要手改\n"
            "# 设计 docs/21（🔒 2026-12-14，00 第 14 节）；qc 表由 scripts/p124_variants.py 本地生成后上传（tools/push_p124_qc.bat）\n"
            "# 4 个任务同时跑、各 4 卡；参照 P117 实测每个任务 ≈ 0.7–1.2 h；花费 ≈ 4 × 4 卡 × ≈ 1.2 h × ¥2.8 ≈ ¥45–60\n"
            f"# exec_timeout 按“全部任务合计”设（{total} min）；每个任务外层 timeout {INNER} min、启动器预算 {BUDGET} min，到点收尾回传\n"
            "# 核对：SUMMARY_LAUNCH ok=5/5（CD 任务 6/6）、各实验 SUMMARY_S8 subjects_ok（D1 20/20、D4 13/13）\n")
    body = ("workflow:\n  name: pvb-p124-detrend\n  resources:\n    default:\n      gpu: 4\n      cpu: 60\n      memory: 360Gi\n"
            "      storage: 150Gi\n      platform: l20\n  tasks:\n" + "".join(T) + f"  timeout:\n    exec_timeout: {total}m\n")
    (WF / "pvb-p124-detrend.yaml").write_text(head + body, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    n = make_cfgs()
    make_wf(n)
    print("配置", sum(len(x) for v in n.values() for x in v.values()), "份；工作流 workflows/pvb-p124-detrend.yaml")
