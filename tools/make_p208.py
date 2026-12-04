"""生成 P208 的工作流（2026-12-02，docs/09）。复用 tools/make_p206d.py 的 chain_task（已在平台跑通：拷整个 ds004080、4 卡、
环境 pvb-env-2），只执行它的函数定义部分，再换脚本与参数。
  pvb-p208-prep   scripts/p208_prep.py --subjects all --k 6 --bb：74 人的观测段样本 + 冻结 BrainBERT 特征 → data/t2/d5/p208/
                  预计：拷 ds004080 ≈ 16 min + 计算 ≈ 30 min → ≈ 1 h、4 卡 ≈ ¥10
用法：python tools/make_p208.py
"""
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
src = (TOOLS / "make_p206d.py").read_text(encoding="utf-8")
ns: dict = {"__file__": str(TOOLS / "make_p206d.py")}
exec(compile(src[: src.index("\n# 11-30 的 4 个并发提取")], "make_p206d.py", "exec"), ns)
WF, B, RES = ns["WF"], ns["B"], ns["RES"]


def rep(s, a, b):
    assert s.count(a) == 1, (a[:70], s.count(a))
    return s.replace(a, b)


t = ns["chain_task"]("prep", "env2", "x", 100, "")
t = rep(t, "      PRJ_STEP: scripts/p206_extract.py\n", "      PRJ_STEP: scripts/p208_prep.py\n")
t = rep(t, '      PRJ_ARGS: "--models x --subjects all --workers 4 --gpus 4"', '      PRJ_ARGS: "--subjects all --k 6 --bb --workers 4 --gpus 4"')
t = rep(t, f"    - url: {B}/pvb/data/t2/d5/fm/   # 已有表征（跳过用）\n", "")
t = rep(t, "        mkdir -p $FM && cp -as {{input:4}}/. $FM/\n", "")
head = ("# pvb-p208-prep：P208 第 1 步，74 人的观测段样本（每个 owner 刺激对最多 6 段、512 Hz）+ 冻结 BrainBERT 特征（PopT 的输入）\n"
        "# 由 tools/make_p208.py 生成（复用 make_p206d.py 的 chain_task），不要手改；docs/09（🔒 2026-12-02 第 1–5 节）\n"
        "# 预计 ≈ 1 h、4 卡 ≈ ¥10；输出 data/t2/d5/p208/<患者>/<run>_p208.npz；核对 SUMMARY exp=P208_prep_d5 ok=117/117 err=0\n"
        "# （日志里 fm_in 一行是模板带来的，这一步不用，可忽略）\n")
body = ("workflow:\n  name: pvb-p208-prep\n" + RES.format(storage="400Gi") + "  tasks:\n" + t + "  timeout:\n    exec_timeout: 150m\n")
(WF / "pvb-p208-prep.yaml").write_text(head + body, encoding="utf-8", newline="\n")


# ---------------------------------------------------------------- 训练（scripts/p208_train.py）
# 一个云任务 4 张卡，每张卡一个进程：procs = [(方式, job_index, job_count), …]；每个进程自己的日志 out/logs/<编号>_<方式><i>.log
def train_wf(name, procs, args, inner, note):
    t = ns["chain_task"]("train", "env2", "x", inner, "")
    t = rep(t, "      PRJ_STEP: scripts/p206_extract.py\n", "      PRJ_STEP: scripts/p208_train.py\n")
    t = rep(t, '      PRJ_ARGS: "--models x --subjects all --workers 4 --gpus 4"', f'      PRJ_ARGS: "{args}"')
    t = rep(t, f"    - url: {B}/pvb/data/t2/d5/fm/   # 已有表征（跳过用）\n", "")
    t = rep(t, "        mkdir -p $FM && cp -as {{input:4}}/. $FM/\n", "")
    t = rep(t, "        mkdir -p $D5 && cp -as {{input:3}}/. $D5/ && DATA_OK=OK\n",
            "        T2=$PRJ_DATA/t2/d5\n"
            "        mkdir -p $T2/ccep_labels $T2/observation $T2/p208 && cp -as {{input:3}}/. $T2/ccep_labels/ && "
            "cp -as {{input:4}}/. $T2/observation/ && cp -as {{input:5}}/. $T2/p208/ && DATA_OK=OK\n"
            "        echo \"p208_in: $(ls $T2/p208 | wc -l) 名患者的观测段样本\"\n")
    t = rep(t, f"    - url: {B}/pvb/data/raw/ds004080/   # 全部 74 人（≈ 269 GiB，内网）\n",
            f"    - url: {B}/pvb/data/t2/d5/ccep_labels/   # P202 标签\n"
            f"    - url: {B}/pvb/data/t2/d5/observation/   # P204 观测池（经典特征）与电极表\n"
            f"    - url: {B}/pvb/data/t2/d5/p208/   # P208 观测段样本（pvb-p208-prep-1）\n")
    loop = "".join(f"          CUDA_VISIBLE_DEVICES={g} PYTHONPATH=$PRJ_CODE timeout {inner}m $PY $PRJ_STEP --mode {m} --job-index {i} "
                   f"--job-count {n} $PRJ_ARGS > $PRJ_OUT/logs/${{PRJ_RUN_ID}}_{m}{i}.log 2>&1 &\n          PIDS=\"$PIDS $!\"\n"
                   for g, (m, i, n) in enumerate(procs))
    t = rep(t, f"          PYTHONPATH=$PRJ_CODE timeout {inner}m $PY $PRJ_STEP $PRJ_ARGS\n          RC=$?\n",
            "          PIDS=\"\"\n" + loop +
            "          RC=0; for P in $PIDS; do wait $P || RC=$?; done\n"
            "          grep -h \"SUMMARY\\|FAIL\\|CHECK\" $PRJ_OUT/logs/${PRJ_RUN_ID}_*.log\n")
    hd = (f"# {name}：P208 训练（{note}）。由 tools/make_p208.py 生成，不要手改；docs/09（🔒 第 1–5 节）\n"
          f"# 4 张卡各一个进程：{procs}；每个进程的日志 out/logs/<编号>_<方式><i>.log；结果 out/runs/P208_<方式>_d5/j<i>of<n>/<时间>_<git7>/\n")
    bd = ("workflow:\n  name: " + name + "\n" + RES.format(storage="100Gi") + "  tasks:\n" + t + f"  timeout:\n    exec_timeout: {inner + 40}m\n")
    (WF / f"{name}.yaml").write_text(hd + bd, encoding="utf-8", newline="\n")


# 闸门试跑（docs/09 第 6 节：实测耗时、看内层验证曲线，之后写死训练细节）：闸门 5 人，方式 A（每人一组 → 25 次训练）与方式 B 各两张卡
# 12-03 gate-2 发现模型一侧连距离都学不到（距离与嵌入一起过 LayerNorm）→ 修正预测头、加预热与梯度累积、加 zero 对照后重跑（gate-3）
# 12-03 gate-3：zero 通过，但加了嵌入反而更差 → 两侧改用 TwoBranchHead（g 初始化为 0）、训练取 2 段平均（编码器计算 ≈ 翻倍）
#   → 方式 A 分 3 张卡、方式 B（快）1 张卡（gate-4）
# 12-03 gate-4：模型 ≈ zero，但两侧观测段数量不对等（经典 B2 用全部可用段，模型每单位 2 / 8 段）
#   → 加 frozen 变体（冻结编码器 + 可用折全部段的平均嵌入 = P206 读法 + 同一个头），微调变体测试时用 128 段（gate-5）
train_wf("pvb-p208-gate", [("A", 0, 3), ("A", 1, 3), ("A", 2, 3), ("B", 0, 1)],
         "--variants classical,zero,mvpformer_s-frozen,mvpformer_s-rand-frozen,mvpformer_s,mvpformer_s-rand "
         "--epochs 30 --patience 5 --warmup 3 --accum 8 --train-segs 2 --test-segs 128", 150,
         "闸门 5 人试跑（12-03 加 frozen、测试 128 段）；预计 ≈ 1.5–2 h、4 卡 ≈ ¥20")
# ---------------------------------------------------------------- 全量（docs/09 第 6 节 🔒 2026-12-03，方案 ②）
# 便宜变体（classical、两个 frozen）3 个种子，zero 种子 0；微调变体（mvpformer_s、mvpformer_s-rand）种子 0。
# 一个“单元” = 一个进程 = (方式, 变体, 种子, 第 i / n 份)；每张卡一个进程，可串几个单元；任务之间串联（同一时刻只拷一份输入）。
COMMON = "--subjects all --epochs 30 --patience 5 --warmup 3 --accum 8 --train-segs 2 --test-segs 128"
CHEAP = "classical,mvpformer_s-frozen,mvpformer_s-rand-frozen"


def unit(mode, variants, seed, ji, jn, tag, minutes):
    return (f"timeout {minutes}m $PY $PRJ_STEP --mode {mode} --variants {variants} --seed {seed} --job-index {ji} --job-count {jn} "
            f"--tag {tag} $PRJ_ARGS > $PRJ_OUT/logs/${{PRJ_RUN_ID}}_{tag}.log 2>&1")


def multi_task(task, gpus, prev):
    """gpus = 每张卡的单元列表（依次执行）。单元自己带外层 timeout；任务的 inner 取各卡之和的最大值（只用于模板占位）。"""
    inner = max(sum(int(u.split("timeout ")[1].split("m")[0]) for u in us) for us in gpus)
    t = ns["chain_task"](task, "env2", "x", inner, prev)
    t = rep(t, "      PRJ_STEP: scripts/p206_extract.py\n", "      PRJ_STEP: scripts/p208_train.py\n")
    t = rep(t, '      PRJ_ARGS: "--models x --subjects all --workers 4 --gpus 4"', f'      PRJ_ARGS: "{COMMON}"')
    t = rep(t, f"    - url: {B}/pvb/data/t2/d5/fm/   # 已有表征（跳过用）\n", "")
    t = rep(t, "        mkdir -p $FM && cp -as {{input:4}}/. $FM/\n", "")
    t = rep(t, "        mkdir -p $D5 && cp -as {{input:3}}/. $D5/ && DATA_OK=OK\n",
            "        T2=$PRJ_DATA/t2/d5\n"
            "        mkdir -p $T2/ccep_labels $T2/observation $T2/p208 && cp -as {{input:3}}/. $T2/ccep_labels/ && "
            "cp -as {{input:4}}/. $T2/observation/ && cp -as {{input:5}}/. $T2/p208/ && DATA_OK=OK\n"
            "        echo \"p208_in: $(ls $T2/p208 | wc -l) 名患者的观测段样本\"\n")
    t = rep(t, f"    - url: {B}/pvb/data/raw/ds004080/   # 全部 74 人（≈ 269 GiB，内网）\n",
            f"    - url: {B}/pvb/data/t2/d5/ccep_labels/   # P202 标签\n"
            f"    - url: {B}/pvb/data/t2/d5/observation/   # P204 观测池（经典特征）与电极表\n"
            f"    - url: {B}/pvb/data/t2/d5/p208/   # P208 观测段样本（pvb-p208-prep-1）\n")
    loop = "".join(f"          ( export CUDA_VISIBLE_DEVICES={g} PYTHONPATH=$PRJ_CODE; " + "; ".join(us) + " ) &\n          PIDS=\"$PIDS $!\"\n"
                   for g, us in enumerate(gpus) if us)
    t = rep(t, f"          PYTHONPATH=$PRJ_CODE timeout {inner}m $PY $PRJ_STEP $PRJ_ARGS\n          RC=$?\n",
            "          PIDS=\"\"\n" + loop +
            "          RC=0; for P in $PIDS; do wait $P || RC=$?; done\n"
            "          grep -h \"SUMMARY\\|FAIL\\|CHECK\" $PRJ_OUT/logs/${PRJ_RUN_ID}_*.log\n")
    return t, inner


def full_wf(name, tasks, note):
    """tasks = [(任务名, gpus)]，依次串联。exec_timeout = Σ(各任务最长一张卡的单元 timeout 之和 + 20 min 拷入 / 回传)。"""
    body_t, prev, total = "", "", 0
    for task, gpus in tasks:
        t, inner = multi_task(task, gpus, prev)
        body_t += t; prev = task; total += inner + 20
    lines = "\n".join(f"#   {task}：" + " | ".join(f"卡{g}: " + "，".join(u.split("--tag ")[1].split()[0] for u in us)
                                                    for g, us in enumerate(gpus) if us) for task, gpus in tasks)
    hd = (f"# {name}：P208 全量（{note}）。由 tools/make_p208.py 生成，不要手改；docs/09（🔒 第 1–6 节，2026-12-03）\n"
          f"# 每个进程的日志 out/logs/<编号>_<任务>_<tag>.log；结果 out/runs/P208_<方式>_d5/<tag>/<时间>_<git7>/（每做完一个训练 × 变体就落盘）\n"
          f"{lines}\n")
    bd = ("workflow:\n  name: " + name + "\n" + RES.format(storage="100Gi") + "  tasks:\n" + body_t + f"  timeout:\n    exec_timeout: {total}m\n")
    (WF / f"{name}.yaml").write_text(hd + bd, encoding="utf-8", newline="\n")


# ① 便宜变体：一个任务、4 张卡（预计 ≈ 1.5–2 h、≈ ¥20）
full_wf("pvb-p208-full-cheap", [("cheap", [
    [unit("A", "zero", 0, 0, 1, "A_zero_s0", 150)],
    [unit("A", CHEAP, 0, 0, 1, "A_cheap_s0", 70), unit("B", CHEAP, 0, 0, 1, "B_cheap_s0", 45), unit("B", "zero", 0, 0, 1, "B_zero_s0", 45)],
    [unit("A", CHEAP, 1, 0, 1, "A_cheap_s1", 70), unit("B", CHEAP, 1, 0, 1, "B_cheap_s1", 45)],
    [unit("A", CHEAP, 2, 0, 1, "A_cheap_s2", 70), unit("B", CHEAP, 2, 0, 1, "B_cheap_s2", 45)],
])], "便宜变体：classical、两个 frozen × 种子 0 / 1 / 2，zero × 种子 0；方式 A、B")

# ② 微调变体（种子 0）：方式 A 每个 (训练 i / 25, 变体) 一个单元（预计 ≈ 40–45 min，timeout 100 min）；
#    方式 B 按患者分 4 片 × 变体（预计 ≈ 75 min，timeout 110 min）。两条串联工作流并行（共 8 卡）
def a_units(v, idx):
    tag = "A_" + ("rand" if v.endswith("-rand") else "pre")
    return [unit("A", v, 0, i, 25, f"{tag}_j{i}", 100) for i in idx]


def b_units(v):
    tag = "B_" + ("rand" if v.endswith("-rand") else "pre")
    return [[unit("B", v, 0, k, 4, f"{tag}_k{k}", 110)] for k in range(4)]


S, R = "mvpformer_s", "mvpformer_s-rand"
ft1 = [(f"a{t}", [[u] for u in a_units(S, range(4 * t, 4 * t + 4))]) for t in range(6)] + [("b", b_units(S))]
ft2 = [(f"a{t}", [[u] for u in a_units(R, range(4 * t, 4 * t + 4))]) for t in range(6)] + \
      [("a6", [a_units(S, [24]), a_units(R, [24])])] + [("b", b_units(R))]
full_wf("pvb-p208-full-ft1", ft1, "微调 mvpformer_s（预训练）× 种子 0：方式 A 训练 0–23（6 个任务）+ 方式 B 4 片")
full_wf("pvb-p208-full-ft2", ft2, "微调 mvpformer_s-rand × 种子 0：方式 A 训练 0–23（6 个任务）+ 两个变体的训练 24 + 方式 B 4 片")

# ③ 补跑（12-04）：pvb-p208-full-ft2-1 里 A_rand_j3、A_rand_j19 两个单元在 100 min 时被 timeout 杀掉（rc=124，停在第 4 / 5 折）；
#    P208 代码自 f658835 起未改，补跑结果与其余单元合并。限时放宽到 200 min
full_wf("pvb-p208-full-redo1", [("redo", [
    [unit("A", R, 0, 3, 25, "A_rand_j3", 200)],
    [unit("A", R, 0, 19, 25, "A_rand_j19", 200)],
])], "补跑 ft2 的两个超时单元：mvpformer_s-rand × 种子 0，方式 A 训练 3、19")
print("ok")
