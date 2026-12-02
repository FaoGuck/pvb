"""生成 pvb-p206x-ext-chain（2026-12-02，docs/08 R1 / R2）：12 个版本的多层表征 + token 序列相关（p206_extract.py --multi）。
复用 tools/make_p206d.py 的 chain_task（已在平台跑通的串联写法：同一时刻只拷一份 ds004080；Bucket 上已有的结果软链接进来、
已完成的 run 跳过；每个任务计算 ≤ inner 分钟后收尾回传，下一个任务接着做）。只执行 make_p206d.py 的函数定义部分
（不触发它在模块级重新生成 P206 的 YAML），再做四处替换：--multi、跳过用的目录 fm → fmx、文件名 _emb → _embx、工作流名。
预计（P206 D 实测：fast 8 个版本 ≈ 40 min、chronos 一个版本 ≈ 3 h；多层 + token 相关按 ×1.3 估）：
  fast ≈ 1 h → chronos + chronos-rand ≈ 2 × 3.5 h（5 个接力任务）→ moment + moment-rand ≈ 1 h；合计 ≈ 9–10 h、4 卡 ≈ ¥100
用法：python tools/make_p206x_ext.py
"""
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
src = (TOOLS / "make_p206d.py").read_text(encoding="utf-8")
cut = src.index("\n# 11-30 的 4 个并发提取")
ns: dict = {"__file__": str(TOOLS / "make_p206d.py")}
exec(compile(src[:cut], "make_p206d.py", "exec"), ns)          # 只有定义（ENV、chain_task、RES、WF …）
WF, B, RES, FAST = ns["WF"], ns["B"], ns["RES"], ns["FAST"]


def rep(s, a, b, n=1):
    assert s.count(a) == n, (a[:70], s.count(a))
    return s.replace(a, b)


def task(name, env, models, inner, prev):
    t = ns["chain_task"](name, env, models, inner, prev)
    t = rep(t, f'      PRJ_ARGS: "--models {models} --subjects all --workers 4 --gpus 4"',
            f'      PRJ_ARGS: "--models {models} --subjects all --workers 4 --gpus 4 --multi"')
    t = rep(t, "        FM=$PRJ_DATA/t2/d5/fm\n", "        FM=$PRJ_DATA/t2/d5/fmx\n")
    t = rep(t, "-name '*_emb.npz'", "-name '*_embx.npz'")
    if prev:
        t = rep(t, f"    - url: {B}/pvb/data/t2/d5/fm/   # 已有表征（跳过用）\n", f"    - url: {B}/pvb/data/t2/d5/fmx/   # 已有的多层表征（跳过用）\n")
    else:                                              # 第一个任务：Bucket 上还没有 fmx/（不存在的输入可能让平台报错）→ 不拉、不软链接
        t = rep(t, f"    - url: {B}/pvb/data/t2/d5/fm/   # 已有表征（跳过用）\n", "")
        t = rep(t, "        mkdir -p $FM && cp -as {{input:4}}/. $FM/\n", "        mkdir -p $FM   # 第一个任务：还没有已完成的多层表征\n")
    return t


STEPS = [("fast", "env2", FAST)] + [(f"chronos_{c}", "env2", "chronos,chronos-rand") for c in "abcde"] + \
        [("moment_a", "moment", "moment,moment-rand"), ("moment_b", "moment", "moment,moment-rand")]
INNER, TASK_MIN = 100, 150
tasks, prev = "", ""
for name, env, models in STEPS:
    tasks += task(name, env, models, INNER, prev)
    prev = name
n = len(STEPS)
head = ("# pvb-p206x-ext-chain：P206x R1 / R2 的多层表征 + token 序列相关（p206_extract.py --multi，docs/08 🔒 2026-12-02，探索性）\n"
        "# 由 tools/make_p206x_ext.py 生成（复用 make_p206d.py 的 chain_task），不要手改\n"
        + "".join(f"#   {i + 1}. {nm}：环境 {e}，模型 {m}\n" for i, (nm, e, m) in enumerate(STEPS))
        + f"# 串联、同一时刻只拷一份 ds004080；每个任务计算 ≤ {INNER} min 后收尾回传，Bucket 上的 data/t2/d5/fmx/ 软链接进来、已完成的 run 跳过\n"
          "# 预计合计 ≈ 9–10 h、4 卡 ≈ ¥100；输出 data/t2/d5/fmx/<模型>/<患者>/<run>_embx.npz（中间两层 + BrainBERT / Chronos / MOMENT 的 toksim）\n"
          "# 核对：每个任务 fm_in、SUMMARY exp=P206x_extract_d5 … err=0；全部结束后 12 个版本各 117 个 _embx.npz\n")
body = (f"workflow:\n  name: pvb-p206x-ext-chain\n" + RES.format(storage="400Gi") + "  tasks:\n" + tasks
        + f"  timeout:\n    exec_timeout: {n * TASK_MIN}m\n")
(WF / "pvb-p206x-ext-chain.yaml").write_text(head + body, encoding="utf-8", newline="\n")

# 冒烟（先跑）：真实模型的 embed_multi 本地装不上、测不了 → 只用 1 名闸门患者（UMCU03）把 12 个版本都跑一遍（≈ 30 min、≈ ¥5）
# 结果同样写到 fmx/（全量时这名患者会被跳过）；冒烟之后若改了提取代码，全量要换一个 fmx_dir，不能沿用这里的文件
SUB = "sub-ccepAgeUMCU03"


def smoke(name, env, models):
    t = task(name, env, models, 40, "")
    t = rep(t, " --subjects all ", f" --subjects {SUB} ")
    t = rep(t, "        mkdir -p $D5 && cp -as {{input:3}}/. $D5/ && DATA_OK=OK\n",
            f"        mkdir -p $D5/{SUB} && cp -as {{{{input:3}}}}/. $D5/{SUB}/ && DATA_OK=OK\n")
    t = rep(t, f"    - url: {B}/pvb/data/raw/ds004080/   # 全部 74 人（≈ 269 GiB，内网）\n",
            f"    - url: {B}/pvb/data/raw/ds004080/{SUB}/   # 冒烟只用 1 名闸门患者\n")
    return t


head_s = ("# pvb-p206x-ext-smoke：P206x 多层提取的冒烟（1 名闸门患者 UMCU03 × 12 个版本），全量 pvb-p206x-ext-chain 之前先跑\n"
          "# 由 tools/make_p206x_ext.py 生成，不要手改；两个任务并行（两个环境）；预计 ≈ 30 min、≈ ¥5\n"
          "# 核对：SUMMARY … err=0；日志里每个模型一行 OK（D 与 P206 相同）\n")
body_s = ("workflow:\n  name: pvb-p206x-ext-smoke\n" + RES.format(storage="100Gi") + "  tasks:\n"
          + smoke("smoke_env2", "env2", FAST + ",chronos,chronos-rand") + smoke("smoke_moment", "moment", "moment,moment-rand")
          + "  timeout:\n    exec_timeout: 120m\n")
(WF / "pvb-p206x-ext-smoke.yaml").write_text(head_s + body_s, encoding="utf-8", newline="\n")
print("ok")
