"""P117 敏感性分析（00 第 14 节 2026-12-08 锁定，docs/14）：生成 30 份实验配置 + 工作流 pvb-p117-sens。不手写。

配置：从 T1 合并主检验用的配置（<exp>_d1_tie.yaml、<exp>_d4.yaml）机械改出，每个 × 3 变体：
    _p117nd  目标列 mep_resid → mep_lnraw（y_cont、y_bin 两处；保留试验不变）
    _p117ql  keep_column keep_W3 → keep_W3_QL
    _p117qt  keep_column keep_W3 → keep_W3_QT
  另外只为省钱、不影响合并检验族的删减：pca [none, 50] → [none]（合并检验只用 none）；E106b 只留 classical_W1 / W4；
  E106 去掉 W2 与 classical_W05；E108 只留 reve_c4；E104、E110 不删
数据：qc 表换成 scripts/p117_variants.py 生成的副本（Bucket pvb/data/interim/{d1,d4}/qc_p117/，原表列全保留 + 3 列），
  在容器里仍挂到 data/interim/<ds>/qc，s08 不用改路径；特征 / 表征与合并检验相同（D1 只读借 S2R，D4 = P114 / P115）
工作流：6 个任务（2 数据集 × 3 变体）同时跑、各 4 卡；每个任务按从快到慢跑 E106b → E108 → E110 → E106 → E104
用法：python tools/make_p117.py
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
VAR = {"nd": "不去漂移：目标列 mep_lnraw", "ql": "放宽质控：keep_W3_QL（预激活 100 µV、EEG 200 µV、k = 4）",
       "qt": "收紧质控：keep_W3_QT（预激活 25 µV、EEG 125 µV、k = 2.5）"}


def rep(s, a, b, n=1):
    assert s.count(a) == n, (a[:60], s.count(a))
    return s.replace(a, b)


def drop_predictor(s: str, name: str) -> str:
    """删掉 predictors 一节里名为 name 的一项（单行 {…} 写法或多行块）。"""
    lines = s.split("\n")
    i = next(k for k, ln in enumerate(lines) if re.match(rf"^  {re.escape(name)}:", ln))
    j = i + 1
    while j < len(lines) and lines[j].startswith("    "):
        j += 1
    assert lines[i].startswith(f"  {name}:")
    return "\n".join(lines[:i] + lines[j:])


def make_cfgs():
    names = []
    for short, base in FULL.items():
        for ds, src_tag in (("d1", "_d1_tie"), ("d4", "_d4")):
            s = (EXP / f"{base}{src_tag}.yaml").read_text(encoding="utf-8")
            for p in DROP.get(short, []):
                s = drop_predictor(s, p)
            if "pca: [none, 50]" in s:
                s = rep(s, "pca: [none, 50]", "pca: [none]")
            for v, txt in VAR.items():
                t = rep(s, f"exp_id: {base}{src_tag}\n", f"exp_id: {base}_{ds}_p117{v}\n")
                if v == "nd":
                    t = rep(t, "    column: mep_resid", "    column: mep_lnraw", n=2)
                else:
                    t = re.sub(r"(?m)^  keep_column: keep_W3(\s)", rf"  keep_column: keep_W3_{v.upper()}\1", t, count=1)
                    assert f"keep_column: keep_W3_{v.upper()}" in t
                hdr = (f"# P117 敏感性（00 第 14 节 2026-12-08 锁定，docs/14）：{base}{src_tag} 的变体 {v} = {txt}。"
                       f"由 tools/make_p117.py 生成，不要手改；为省钱只删了合并检验族用不到的预测器与 pca=50\n")
                name = f"{base}_{ds}_p117{v}"
                (EXP / f"{name}.yaml").write_text(hdr + t, encoding="utf-8", newline="\n")
                names.append(name)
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


def make_wf():
    src = (WF / "pvb-run2.yaml").read_text(encoding="utf-8")
    TASK = src[src.index("  - name: run\n"): src.index("  timeout:\n")]
    D = {"d1": ("data/interim/d1/qc", f"{B}/pvb/data/interim/d1/qc_p117/   # P117 变体 qc 表（S2R 原表 + 3 列）",
                "data/features/d1", f"{B}/s2r/data/features/d1/   # 只读借用 S2R：经典特征 + 表征（含随机初始化）"),
         "d4": ("data/interim/d4/qc", f"{B}/pvb/data/interim/d4/qc_p117/   # P117 变体 qc 表（P113 原表 + 3 列）",
                "data/features/d4", f"{B}/pvb/data/features/d4/   # P114 经典特征 + P115 表征")}
    T = []
    for ds in ("d1", "d4"):
        for v in VAR:
            exps = ",".join(f"configs/experiments/{FULL[k]}_{ds}_p117{v}.yaml" for k in FULL)
            T.append(task(f"{ds}_{v}", f"--stage probe --budget-min {BUDGET} --exps {exps}", *D[ds], TASK))
    total = OUTER * len(T)
    head = ("# pvb-p117-sens：P117 敏感性（不去漂移 / 放宽质控 / 收紧质控）× D1、D4 的探测。由 tools/make_p117.py 从 pvb-run2.yaml 生成"
            "（2026-12-08），不要手改\n"
            "# 设计 00 第 14 节 2026-12-08（看结果之前锁定）、docs/14；qc 表由 scripts/p117_variants.py 本地生成后上传\n"
            "# 6 个任务同时跑、各 4 卡；预计每个任务 ≈ 0.7–1.2 h（含解环境）；花费 ≈ 6 × 4 卡 × ≈ 1 h × ¥2.8 ≈ ¥60–80\n"
            f"# exec_timeout 按“全部任务合计”设（{total} min）；每个任务外层 timeout {INNER} min、启动器预算 {BUDGET} min，到点收尾回传\n"
            "# 核对：每个任务 SUMMARY_LAUNCH ok=5/5、各实验 SUMMARY_S8 subjects_ok（D1 20/20、D4 13/13）\n")
    body = ("workflow:\n  name: pvb-p117-sens\n  resources:\n    default:\n      gpu: 4\n      cpu: 60\n      memory: 360Gi\n"
            "      storage: 150Gi\n      platform: l20\n  tasks:\n" + "".join(T) + f"  timeout:\n    exec_timeout: {total}m\n")
    (WF / "pvb-p117-sens.yaml").write_text(head + body, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    n = make_cfgs()
    make_wf()
    print("配置", len(n), "份；工作流 workflows/pvb-p117-sens.yaml")
