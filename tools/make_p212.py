"""生成 P212 线性响应基线的工作流 pvb-p212-linresp（2026-12-03，docs/12 第 2 节 🔒）。不手写 YAML：
以 workflows/pvb-p2full-t2.yaml（已在平台跑通：拷入 ds004080 全量、跑 P204）的 t2raw 任务为模板，两个任务串联：
  extract  scripts/p212_linresp_extract.py --subjects all --procs 32：74 人 117 个 run 的滞后协方差 → data/t2/d5/lagcov/
           预计：拷入 ≈ 16 min + 计算 ≈ 20–30 min（与 P204 同量级，矩阵乘比相干便宜）
  eval     scripts/p212_linresp_eval.py --subjects all --procs 56：输入 ccep_labels、observation、lagcov（extract 回传之后）
           预计 ≈ 10–20 min
合计 ≈ 1–1.5 h、4 卡节点（只用 CPU）≈ ¥12。用法：python tools/make_p212.py
"""
from pathlib import Path

WF = Path(__file__).resolve().parents[1] / "workflows"
src = (WF / "pvb-p2full-t2.yaml").read_text(encoding="utf-8")
T_RAW = src[src.index("  - name: t2raw\n"): src.index("  - name: t2base\n")]
B = "s3://tenant-vww8n20rmcahx6ur-20260904-1fbu"


def rep(s, a, b):
    assert s.count(a) == 1, a[:70]
    return s.replace(a, b)


def base(name, step, args, inner):
    t = T_RAW
    t = rep(t, "  - name: t2raw\n", f"  - name: {name}\n")
    t = rep(t, "export PRJ_RUN_ID={{workflow_id}}_t2raw", "export PRJ_RUN_ID={{workflow_id}}_" + name)
    t = rep(t, "      PRJ_STEP: scripts/p2full_t2.py          # ★1", f"      PRJ_STEP: {step}")
    t = rep(t, '      PRJ_ARGS: "--stage raw --procs 32"      # ★2（P202 → P203 → P204，全部患者）', f'      PRJ_ARGS: "{args}"')
    t = rep(t, "          PYTHONPATH=$PRJ_CODE MPLBACKEND=Agg $PY $PRJ_STEP $PRJ_ARGS\n",
            f"          PYTHONPATH=$PRJ_CODE MPLBACKEND=Agg timeout {inner}m $PY $PRJ_STEP $PRJ_ARGS\n")
    return t


ext = base("extract", "scripts/p212_linresp_extract.py", "--subjects all --procs 32", 90)

ev = base("eval", "scripts/p212_linresp_eval.py", "--subjects all --procs 56", 60)
ev = rep(ev, "      PRJ_DATA_IN: data/raw/ds004080   # 只用于日志", "      PRJ_DATA_IN: data/t2/d5   # 只用于日志")
ev = rep(ev, "        D5=$ROOT/data/raw/ds004080\n        mkdir -p $D5 && cp -as {{input:2}}/. $D5/ && DATA_OK=OK\n",
         "        T2=$ROOT/data/t2/d5\n"
         "        mkdir -p $T2/ccep_labels $T2/observation $T2/lagcov && cp -as {{input:2}}/. $T2/ccep_labels/ && "
         "cp -as {{input:3}}/. $T2/observation/ && cp -as {{input:4}}/. $T2/lagcov/ && DATA_OK=OK\n")
a = ev.index("        echo \"data_in: $(ls -d $D5/sub-*")
b = ev.index("\n", a) + 1
ev = ev[:a] + ("        echo \"data_in: 标签 $(ls $T2/ccep_labels/*_labels.parquet | wc -l) 人；观测池 $(find -L $T2/observation -name '*_obs.npz' | wc -l) 个 run；"
               "lagcov $(find -L $T2/lagcov -name '*_lag.npz' | wc -l) 个 run（应为 117）\"\n") + ev[b:]
ev = rep(ev, f"    - url: {B}/pvb/data/raw/ds004080/   # 全量 ≈ 269 GiB（Bucket 内网）\n",
         f"    - url: {B}/pvb/data/t2/d5/ccep_labels/   # P202 标签\n"
         f"    - url: {B}/pvb/data/t2/d5/observation/   # P204 观测池（B2）与电极表\n"
         f"    - url: {B}/pvb/data/t2/d5/lagcov/   # extract 回传的滞后协方差\n"
         f"    - task: extract             # extract 结束、回传之后才开始\n")

head = ("# pvb-p212-linresp：P212 线性响应基线 B4（R(τ) = C(τ) C(0)⁻¹；docs/12 第 2 节 🔒 2026-12-03，探索性）\n"
        "# 由 tools/make_p212.py 从 pvb-p2full-t2.yaml 的 t2raw 任务生成，不要手改；两个任务串联：extract（拷 ds004080 ≈ 269 GiB）→ eval\n"
        "# 预计 ≈ 1–1.5 h、4 卡节点（只用 CPU）≈ ¥12\n"
        "# 核对：extract 的 SUMMARY exp=P212_lagcov_d5 ok=117/117 err=0；eval 的 data_in 行 lagcov = 117、\n"
        "#       SUMMARY exp=P212_linresp_d5 subjects=73/74 fail=0；B3 的患者中位应 = P205b / P206 的 0.496\n")
body = ("workflow:\n  name: pvb-p212-linresp\n  resources:\n    default:\n      gpu: 4\n      cpu: 60\n      memory: 360Gi\n"
        "      storage: 330Gi\n      platform: l20\n  tasks:\n" + ext + ev + "  timeout:\n    exec_timeout: 200m\n")
(WF / "pvb-p212-linresp.yaml").write_text(head + body, encoding="utf-8", newline="\n")
print("ok")
