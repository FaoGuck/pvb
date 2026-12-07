"""生成 P213 模拟正对照第一阶段的工作流 pvb-p213-sim（docs/13 🔒 2026-12-05，探索性）。不手写 YAML：
以 workflows/pvb-p2full-t2.yaml（已在平台跑通）的 t2raw 任务为模板（与 tools/make_p212.py 同一改法），两个任务串联：
  sim    scripts/p213_sim_eval.py --noise-probe … --conds grid --subjects all --procs 56
         先在 h = 0、real、8 人上试探观测段噪声，按 choose_noise 自动定低 / 高两档，再跑主网格（32 个条件 × 20 人）
         输入：data/t2/d5/ccep_labels（几何与刺激计划）、data/t2/d5/observation（段表、通道表、电极坐标）；不拷原始数据
  pathe  scripts/p213_path_e.py --n-subjects 10 --procs 16 --f-latest …：模拟写成 BIDS → 原样跑 P202 → P204 → P212 提取 → P212 评估，
         与 sim 的结果逐被试比对（第 3.1 节验收 ≥ 0.95）。输入另加 data/raw_meta/ds004080（真实 sidecar，35 MB，不含信号）
         与 out/runs/P213_sim_d5（sim 回传之后）
用法：python tools/make_p213.py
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


def task(name, step, args, inner, data_cmd, data_echo, inputs):
    t = T_RAW
    t = rep(t, "  - name: t2raw\n", f"  - name: {name}\n")
    t = rep(t, "export PRJ_RUN_ID={{workflow_id}}_t2raw", "export PRJ_RUN_ID={{workflow_id}}_" + name)
    t = rep(t, "      PRJ_STEP: scripts/p2full_t2.py          # ★1", f"      PRJ_STEP: {step}")
    t = rep(t, '      PRJ_ARGS: "--stage raw --procs 32"      # ★2（P202 → P203 → P204，全部患者）', f'      PRJ_ARGS: "{args}"')
    t = rep(t, "          PYTHONPATH=$PRJ_CODE MPLBACKEND=Agg $PY $PRJ_STEP $PRJ_ARGS\n",
            f"          PYTHONPATH=$PRJ_CODE MPLBACKEND=Agg MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "
            f"timeout {inner}m $PY $PRJ_STEP $PRJ_ARGS\n")
    t = rep(t, "      PRJ_DATA_IN: data/raw/ds004080   # 只用于日志", "      PRJ_DATA_IN: data/t2/d5   # 只用于日志")
    t = rep(t, "        D5=$ROOT/data/raw/ds004080\n        mkdir -p $D5 && cp -as {{input:2}}/. $D5/ && DATA_OK=OK\n", data_cmd)
    i = t.index("        echo \"data_in: $(ls -d $D5/sub-*")
    j = t.index("\n", i) + 1
    t = t[:i] + data_echo + t[j:]
    t = rep(t, f"    - url: {B}/pvb/data/raw/ds004080/   # 全量 ≈ 269 GiB（Bucket 内网）\n", inputs)
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="pvb-p213-sim")
    ap.add_argument("--probe", default="5,20,60,150,300,600")
    ap.add_argument("--inner-sim", type=int, default=240)
    ap.add_argument("--inner-e", type=int, default=120)
    ap.add_argument("--only-pathe", action="store_true",
                    help="→ workflows/pvb-p213-pathe.yaml：只重跑 pathe，读 Bucket 上已有的路径 F 结果（12-07 修路径 E 噪声后用）")
    a = ap.parse_args()
    if a.only_pathe and a.name == "pvb-p213-sim":
        a.name = "pvb-p213-pathe"
    lab_obs = ("        T2=$ROOT/data/t2/d5\n"
               "        mkdir -p $T2/ccep_labels $T2/observation && cp -as {{input:2}}/. $T2/ccep_labels/ && "
               "cp -as {{input:3}}/. $T2/observation/")
    echo = ("        echo \"data_in: 标签 $(ls $T2/ccep_labels/*_labels.parquet | wc -l) 人；"
            "段表 $(find -L $T2/observation -name '*_segments.parquet' | wc -l) 个 run（应为 74 人、117 个 run）\"\n")
    inp = (f"    - url: {B}/pvb/data/t2/d5/ccep_labels/   # P202 标签（几何与刺激计划）\n"
           f"    - url: {B}/pvb/data/t2/d5/observation/   # P204 段表、通道表、电极坐标\n")
    sim = task("sim", "scripts/p213_sim_eval.py", f"--noise-probe {a.probe} --conds grid --subjects all --procs 56",
               a.inner_sim, lab_obs + " && DATA_OK=OK\n", echo, inp)
    pe = task("pathe", "scripts/p213_path_e.py", "--n-subjects 10 --procs 16 --f-latest /osmo/run/workspace/proj_PVB/f_runs",
              a.inner_e,
              lab_obs + " && mkdir -p $ROOT/data/raw/ds004080 $ROOT/f_runs && cp -as {{input:4}}/. $ROOT/data/raw/ds004080/ && "
              "cp -as {{input:5}}/. $ROOT/f_runs/ && DATA_OK=OK\n",
              echo + "        echo \"raw_meta: $(find -L $ROOT/data/raw/ds004080 -name '*_events.tsv' | wc -l) 个 events.tsv；"
                     "路径 F 运行目录 $(ls $ROOT/f_runs)\"\n",
              inp + f"    - url: {B}/pvb/data/raw_meta/ds004080/   # 真实 sidecar（35 MB，不含信号）\n"
                    f"    - url: {B}/pvb/out/runs/P213_sim_d5/   # sim 回传的路径 F 结果\n"
                    f"    - task: sim                 # sim 结束、回传之后才开始\n")
    head = (f"# {a.name}：P213 模拟正对照第一阶段（docs/13 🔒 2026-12-05，探索性）。由 tools/make_p213.py 生成，不要手改\n"
            f"# sim：噪声试探 {a.probe} µV（8 人）→ 自动定两档 → 主网格 32 条件 × 20 人；timeout {a.inner_sim} min\n"
            f"# pathe：路径 E 10 人（BIDS → P202 → P204 → P212），与 sim 比对；timeout {a.inner_e} min\n"
            "# 核对：sim 的 SUMMARY exp=P213_sim_d5 tasks=… ok=… fail=0、noise_levels.yaml；pathe 的 report.md（F / E 相关 ≥ 0.95）\n")
    if a.only_pathe:
        pe = rep(pe, "    - task: sim                 # sim 结束、回传之后才开始\n", "")
        sim, a.inner_sim = "", 0
        head = (f"# {a.name}：P213 只重跑路径 E（12-07：试验窗用 σ_m、其余用 σ_obs）。由 tools/make_p213.py --only-pathe 生成，不要手改\n"
                f"# pathe：路径 E 10 人（BIDS → P202 → P204 → P212），与 Bucket 上最新的路径 F 结果比对；timeout {a.inner_e} min\n"
                "# 核对：pathe 的 report.md（F / E 相关 ≥ 0.95）\n")
    total = a.inner_sim + a.inner_e + 60
    body = (f"workflow:\n  name: {a.name}\n  resources:\n    default:\n      gpu: 4\n      cpu: 60\n      memory: 360Gi\n"
            "      storage: 120Gi\n      platform: l20\n  tasks:\n" + sim + pe + f"  timeout:\n    exec_timeout: {total}m\n")
    (WF / f"{a.name}.yaml").write_text(head + body, encoding="utf-8", newline="\n")
    print("ok", WF / f"{a.name}.yaml")


if __name__ == "__main__":
    main()
