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
print("ok")
