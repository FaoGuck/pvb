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
print("ok")
