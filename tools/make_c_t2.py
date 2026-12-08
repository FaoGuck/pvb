"""生成 C 组 T2 补充实验（docs/15 第 7 节：P214、P215-T2、P4）的工作流与 T_tail 变体配置（2026-12-08）。不手写 YAML。

一、pvb-p214-eval（3 个任务并行，互不依赖；输入只有标签、观测池、lagcov、6 个预训练模型的表征 ≈ 10 GB，不碰 ds004080）
    p214   scripts/p214_t2_datacurve.py   73 人 × (baseline + 6 模型) × 10 个档位 / 种子     预计 ≈ 1–1.5 h
    p215   scripts/p215_t2_overlap.py     73 人 × 6 模型                                       预计 ≈ 0.5 h
    p4a    scripts/p4_t2_sens.py --variants n1tight,n1loose,distnear                           预计 ≈ 0.5 h
    模板 = workflows/pvb-p206c-gate.yaml 的 eval 任务（环境 s2r-env-3，与 P205b / P206 同一数值环境）
二、pvb-p4-tail（串联：同一时刻只拷一份 ds004080 ≈ 269 GiB）
    obs            scripts/p4_tail_obs.py --tails tail25,tail30（环境 s2r-env-3；模板 pvb-p2full-t2.yaml 的 t2raw）
    e25_1..3       scripts/p206_extract.py --config 变体配置 --models chronos,mvpformer_s，患者分 3 份（按刺激脉冲 × 通道数均衡）
    e30_1..3       同上，T_tail 3.0
    eval           scripts/p4_t2_sens.py --variants tail25,tail30 --models chronos,mvpformer_s
    提取按患者分份而不是“已存在就跳过”接力：变体的表征目录在 Bucket 上原本不存在，不能作为输入软链接进来
用法：python tools/make_c_t2.py（在 pvb/ 下；读本地 ../data/t2/d5/ccep_labels 做分份）
"""
import glob
import sys
from pathlib import Path

import pandas as pd

PVB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PVB))
from pvb.t2 import suppl as sp  # noqa: E402

WF = PVB / "workflows"
B = "s3://tenant-vww8n20rmcahx6ur-20260904-1fbu"
G6 = (WF / "pvb-p206c-gate.yaml").read_text(encoding="utf-8")
EXT = G6[G6.index("  - name: extract\n"): G6.index("  - name: eval\n")]
EVA = G6[G6.index("  - name: eval\n"): G6.index("  timeout:\n")]
F2 = (WF / "pvb-p2full-t2.yaml").read_text(encoding="utf-8")
T_RAW = F2[F2.index("  - name: t2raw\n"): F2.index("  - name: t2base\n")]
RES = ("  resources:\n    default:\n      gpu: 4\n      cpu: 60\n      memory: 360Gi\n      storage: {storage}\n"
       "      platform: l20\n")
MODELS6 = ",".join(sp.PRETRAINED)
TAIL_MODELS = "chronos,mvpformer_s"


def rep(s, a, b):
    assert s.count(a) == 1, (a[:80], s.count(a))
    return s.replace(a, b)


# ---------------- 变体配置 ----------------
BASE_CFG = (PVB / "configs/datasets/p_d5_ds004080.yaml").read_text(encoding="utf-8")


def tail_cfg(v):
    t = sp.TAIL_S[v]
    s = rep(BASE_CFG, "  t_tail: 2.0                         # s，P204a 规则给出（00 第 14 节）",
            f"  t_tail: {t}                         # s；★ P4 敏感性变体 {v}（docs/15c 第 0.1 节），原为 2.0")
    s = rep(s, "  fm_dir: t2/d5/fm  ", f"  fm_dir: {sp.TAIL_DIR[v]}/fm  ")
    head = (f"# ★ P4 的 T_tail 变体 {v}：由 tools/make_c_t2.py 从 p_d5_ds004080.yaml 生成（2026-12-08），不要手改。\n"
            f"# 只改 observation.t_tail = {t} 与 p206.fm_dir = {sp.TAIL_DIR[v]}/fm（p206_extract.py 用）；其余与主配置逐字相同\n")
    p = PVB / f"configs/datasets/p_d5_ds004080_p4{v}.yaml"
    p.write_text(head + s, encoding="utf-8", newline="\n")
    return p.relative_to(PVB).as_posix()


# ---------------- 评估任务（标签 + 观测池 + …） ----------------
def eval_task(name, step, args, inner, inputs, check):
    """inputs：[(容器里 data/ 下的相对目录, Bucket 上 pvb/ 下的相对路径)]，按顺序成为 input:2、3、…"""
    t = EVA
    t = rep(t, "  - name: eval\n", f"  - name: {name}\n")
    t = rep(t, "export PRJ_RUN_ID={{workflow_id}}_eval", "export PRJ_RUN_ID={{workflow_id}}_" + name)
    t = rep(t, "      PRJ_STEP: scripts/p206_eval.py", f"      PRJ_STEP: {step}")
    t = rep(t, '      PRJ_ARGS: "--models brainbert,brainbert-rand,popt,popt-rand,mvpformer_s,mvpformer_s-rand,mvpformer_m,chronos --procs 5"',
            f'      PRJ_ARGS: "{args}"')
    for k in ("OMP", "MKL", "OPENBLAS"):
        t = rep(t, f'      {k}_NUM_THREADS: "8"', f'      {k}_NUM_THREADS: "1"')
    a = t.index('        mkdir -p "$ROOT/$PRJ_DATA_IN" && cp -as {{input:2}}/. "$ROOT/$PRJ_DATA_IN/" && DATA_OK=OK\n')
    b = t.index("\n", t.index('        echo "data_in:', a)) + 1
    cps = " && ".join(f'mkdir -p $PRJ_DATA/{d} && cp -as {{{{input:{i + 2}}}}}/. $PRJ_DATA/{d}/' for i, (d, _) in enumerate(inputs))
    t = t[:a] + f"        {cps} && DATA_OK=OK\n        echo \"data_in: {check}\"\n" + t[b:]
    t = rep(t, "timeout 100m $PY", f"timeout {inner}m $PY")
    a = t.index(f"    - url: {B}/pvb/data/t2/d5/\n")
    b = t.index("    outputs:\n")
    t = t[:a] + "".join(f"    - url: {B}/pvb/{u}\n" for _, u in inputs) + t[b:]
    return t


def fm_inputs(models, root="data/t2/d5/fm"):
    return [(f"{root.removeprefix('data/')}/{m}", f"{root}/{m}/") for m in models.split(",")]


CORE = [("t2/d5/ccep_labels", "data/t2/d5/ccep_labels/"), ("t2/d5/observation", "data/t2/d5/observation/")]
CHK = ("标签 $(ls $PRJ_DATA/t2/d5/ccep_labels/*_labels.parquet | wc -l) 人（应 74）；观测池 $(find -L $PRJ_DATA/t2/d5/observation "
       "-name '*_obs.npz' | wc -l) 个 run（应 117）；lagcov $(find -L $PRJ_DATA/t2/d5/lagcov -name '*_lag.npz' 2>/dev/null | wc -l)；"
       "表征 $(find -L $PRJ_DATA/t2/d5 -name '*_emb.npz' | wc -l) 个")

p214 = eval_task("p214", "scripts/p214_t2_datacurve.py", f"--models {MODELS6} --subjects all --procs 56", 160,
                 CORE + [("t2/d5/lagcov", "data/t2/d5/lagcov/")] + fm_inputs(MODELS6), CHK + "（应 6 × 117 = 702）")
p215 = eval_task("p215", "scripts/p215_t2_overlap.py", f"--models {MODELS6} --subjects all --procs 56", 100,
                 CORE + [("t2/d5/lagcov", "data/t2/d5/lagcov/")] + fm_inputs(MODELS6), CHK + "（应 702）")
p4a = eval_task("p4a", "scripts/p4_t2_sens.py", f"--variants n1tight,n1loose,distnear --models {MODELS6} --subjects all --procs 56",
                100, CORE + fm_inputs(MODELS6), CHK + "（应 702）")
head = ("# pvb-p214-eval：C 组 T2 补充实验的评估（docs/15 第 7 节 🔒；实现 docs/15c 第 0 节）。由 tools/make_c_t2.py 生成，不要手改\n"
        "# 3 个任务并行、互不依赖；输入 = 标签 + 观测池 + lagcov + 6 个预训练模型表征（≈ 10 GB，不含 ds004080）\n"
        "#   p214（数据量曲线）≈ 1–1.5 h；p215（嵌入与经典连接度重叠，探索性）≈ 0.5 h；p4a（P4 的 N1 阈值 ± 一档、最近刺激触点距离）≈ 0.5 h\n"
        "# 预计 ≈ 4 卡 × (1.5 + 0.7 + 0.7) h × ¥2.8 ≈ ¥30（上限按外层 timeout ≈ ¥50）\n"
        "# 核对：各任务 data_in 行；SUMMARY exp=P214_datacurve_d5 subjects=73/74 fail=0、P215_t2_overlap_d5 subjects=73/74、\n"
        "#       P4_t2sens_d5 … fail=0；P214 report 的 100 % 基线 B0+B2 / B3 患者中位应 = P206 的 0.491 / 0.496\n")
body = ("workflow:\n  name: pvb-p214-eval\n" + RES.format(storage="100Gi") + "  tasks:\n" + p214 + p215 + p4a
        + "  timeout:\n    exec_timeout: 190m\n")
(WF / "pvb-p214-eval.yaml").write_text(head + body, encoding="utf-8", newline="\n")


# ---------------- P4 T_tail：obs → 提取 × 6 → eval（串联） ----------------
def raw_obs_task():
    t = T_RAW
    t = rep(t, "  - name: t2raw\n", "  - name: obs\n")
    t = rep(t, "export PRJ_RUN_ID={{workflow_id}}_t2raw", "export PRJ_RUN_ID={{workflow_id}}_obs")
    t = rep(t, "      PRJ_STEP: scripts/p2full_t2.py          # ★1", "      PRJ_STEP: scripts/p4_tail_obs.py")
    t = rep(t, '      PRJ_ARGS: "--stage raw --procs 32"      # ★2（P202 → P203 → P204，全部患者）',
            '      PRJ_ARGS: "--tails tail25,tail30 --subjects all --procs 32"')
    t = rep(t, "          PYTHONPATH=$PRJ_CODE MPLBACKEND=Agg $PY $PRJ_STEP $PRJ_ARGS\n",
            "          PYTHONPATH=$PRJ_CODE MPLBACKEND=Agg timeout 80m $PY $PRJ_STEP $PRJ_ARGS\n")
    return t


def ext_task(name, cfg_rel, subs, prev):
    t = EXT
    t = rep(t, "  - name: extract\n", f"  - name: {name}\n")
    t = rep(t, "export PRJ_RUN_ID={{workflow_id}}_extract", "export PRJ_RUN_ID={{workflow_id}}_" + name)
    t = rep(t, '      PRJ_ARGS: "--models brainbert,brainbert-rand,popt,popt-rand,mvpformer_s,mvpformer_s-rand,mvpformer_m,chronos --workers 4 --gpus 4"',
            f'      PRJ_ARGS: "--config {cfg_rel} --models {TAIL_MODELS} --subjects {",".join(subs)} --workers 4 --gpus 4"')
    a = t.index("        D5=$PRJ_DATA/raw/ds004080\n")
    b = t.index("        echo \"data_in:")
    t = t[:a] + "        D5=$PRJ_DATA/raw/ds004080\n        mkdir -p $D5 && cp -as {{input:3}}/. $D5/ && DATA_OK=OK\n" + t[b:]
    a = t.index(f"    - url: {B}/pvb/data/raw/ds004080/sub-ccepAgeUMCU01/\n")
    b = t.index("    outputs:\n")
    t = t[:a] + (f"    - url: {B}/pvb/data/raw/ds004080/   # 全部 74 人（≈ 269 GiB，内网）\n"
                 f"    - task: {prev}             # 上一个任务结束、回传之后才开始（同一时刻只拷一份 ds004080）\n") + t[b:]
    t = rep(t, "timeout 150m $PY", "timeout 85m $PY")
    return t


def split3(subs):
    """按 Σ(每个 run 的脉冲数 × 通道数) 贪心分成 3 份（提取耗时 ∝ 通道段数）。"""
    w = {}
    for s in subs:
        lab = pd.read_parquet(PVB.parent / "data/t2/d5/ccep_labels" / f"{s}_labels.parquet",
                              columns=["run_id", "stim_pair", "channel", "n_trials"])
        g = lab.groupby("run_id").agg(nch=("channel", "nunique"))
        p = lab.drop_duplicates(["run_id", "stim_pair"]).groupby("run_id").n_trials.sum()
        w[s] = float((g.nch * p).sum())
    bins, load = [[], [], []], [0.0, 0.0, 0.0]
    for s in sorted(w, key=lambda x: -w[x]):
        i = load.index(min(load)); bins[i].append(s); load[i] += w[s]
    return [sorted(b) for b in bins], load


subs = sorted(Path(f).name[: -len("_labels.parquet")] for f in glob.glob(str(PVB.parent / "data/t2/d5/ccep_labels/*_labels.parquet")))
assert len(subs) == 74, len(subs)
parts, load = split3(subs)
tasks, prev = raw_obs_task(), "obs"
for v in ("tail25", "tail30"):
    c = tail_cfg(v)
    for i, ps in enumerate(parts):
        n = f"e{v[-2:]}_{i + 1}"
        tasks += ext_task(n, c, ps, prev)
        prev = n
ev = eval_task("eval", "scripts/p4_t2_sens.py", f"--variants tail25,tail30 --models {TAIL_MODELS} --subjects all --procs 56", 60,
               CORE + [("t2/d5/p4", "data/t2/d5/p4/")],
               "标签 $(ls $PRJ_DATA/t2/d5/ccep_labels/*_labels.parquet | wc -l) 人；默认观测池 $(find -L $PRJ_DATA/t2/d5/observation -name '*_obs.npz' | wc -l)；"
               "tail25 观测 $(find -L $PRJ_DATA/t2/d5/p4/tail25/observation -name '*_obs.npz' | wc -l)、表征 $(find -L $PRJ_DATA/t2/d5/p4/tail25/fm -name '*_emb.npz' | wc -l)；"
               "tail30 观测 $(find -L $PRJ_DATA/t2/d5/p4/tail30/observation -name '*_obs.npz' | wc -l)、表征 $(find -L $PRJ_DATA/t2/d5/p4/tail30/fm -name '*_emb.npz' | wc -l)（应 117 / 234）")
ev = ev.replace("    outputs:\n", f"    - task: {prev}             # 全部提取回传之后\n    outputs:\n", 1)
tasks += ev
head = ("# pvb-p4-tail：P4 的 T_tail 2.5 / 3.0 s 变体（docs/15 第 7 节；docs/15c 第 0.1 节）。由 tools/make_c_t2.py 生成，不要手改\n"
        "# 8 个任务串联（同一时刻只拷一份 ds004080）：obs（P204 观测池 × 2 个 T_tail，≈ 16 min 拷入 + ≈ 30 min）→\n"
        "#   e25_1..3、e30_1..3（Chronos + MVPFormer-S 表征，患者分 3 份，每份 ≈ 16 min 拷入 + ≈ 50–60 min）→ eval（≈ 20 min）\n"
        f"# 3 份的相对工作量 {[round(x / sum(load), 3) for x in load]}；Chronos 全量 117 个 run 实测 ≈ 2.5 h / 4 卡（chronos-rand 11-30）\n"
        "# 预计 ≈ 8–9 h × 4 卡 × ¥2.8 ≈ ¥90–100；上限按 exec_timeout\n"
        "# 核对：obs 的 SUMMARY exp=P4_tail_obs_d5 ok=234/234 err=0；每个 e 任务 SUMMARY … err=0；eval 的 data_in 行观测 117、表征 234\n")
body = ("workflow:\n  name: pvb-p4-tail\n" + RES.format(storage="400Gi") + "  tasks:\n" + tasks
        + "  timeout:\n    exec_timeout: 900m\n")
(WF / "pvb-p4-tail.yaml").write_text(head + body, encoding="utf-8", newline="\n")
print("ok", [len(p) for p in parts], [round(x / sum(load), 3) for x in load])
