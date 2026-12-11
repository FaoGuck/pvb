"""生成 Fig 1 真实波形片段的小工作流（2026-12-11，E 组作图）。模板 workflows/pvb-run2.yaml（两个数据目录，已跑通），
改法照抄 tools/make_p210.py；不手写 YAML。输出 figs/wf_f1_snippets.yaml（放在 figs/ 下，只为作图）。
  输入：TMS-2 sub-CON001 async4ms 的连续派生 h5（≈ 1 GB）+ UMCU01 原始 BrainVision；1 卡、≈ 15 min、≈ ¥1
用法：python figs/make_f1_snippets.py
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
src = (ROOT / "workflows" / "pvb-run2.yaml").read_text(encoding="utf-8")
TASK = src[src.index("  - name: run\n"): src.index("  timeout:\n")]
HEAD = src[src.index("workflow:\n"): src.index("  tasks:\n")]
B = "s3://tenant-vww8n20rmcahx6ur-20260904-1fbu"
IN1, IN2 = "data/derived/d4/cont/sub-CON001/ses-async4ms", "data/raw/ds004080/sub-ccepAgeUMCU01"


def rep(s, a, b):
    assert s.count(a) == 1, a[:70]
    return s.replace(a, b)


t = TASK
t = rep(t, "  - name: run\n", "  - name: snip\n")
t = rep(t, "export PRJ_RUN_ID={{workflow_id}}\n", "export PRJ_RUN_ID={{workflow_id}}_snip\n")
t = rep(t, "      PRJ_STEP: scripts/s00_hello.py          # ★1", "      PRJ_STEP: figs/f1_snippets.py")
t = rep(t, '      PRJ_ARGS: ""   # ★2', '      PRJ_ARGS: ""')
t = rep(t, "      PRJ_DATA_IN: data/audit/d1        # ★3", f"      PRJ_DATA_IN: {IN1}")
t = rep(t, "      PRJ_DATA_IN2: data/audit/d1_copy   # ★3b", f"      PRJ_DATA_IN2: {IN2}")
t = rep(t, "PYTHONPATH=$PRJ_CODE MPLBACKEND=Agg $PY $PRJ_STEP $PRJ_ARGS",
        "PYTHONPATH=$PRJ_CODE MPLBACKEND=Agg timeout 30m $PY $PRJ_STEP $PRJ_ARGS")
t = rep(t, f"    - url: {B}/s2r/data/audit/d1/   # ★4（hello：只读借用 S2R 的小目录）\n", f"    - url: {B}/pvb/{IN1}/\n")
t = rep(t, f"    - url: {B}/s2r/data/audit/d1/   # ★4b（hello：同一个小目录再拉一次）\n", f"    - url: {B}/pvb/{IN2}/\n")
head = ("# pvb-f1-snippets：Fig 1 用的真实波形片段（TMS-2 一个被试两个 run 的刺激前 EEG + MEP；UMCU01 一个 run 的刺激前 iEEG）\n"
        "# 由 figs/make_f1_snippets.py 从 pvb-run2.yaml 生成，不要手改；1 卡、≈ 15 min、≈ ¥1\n"
        "# 核对 SUMMARY exp=F1_snippets parts=2/2 fail=0；拉取 pull_run.bat <编号> full（结果是 .npy）\n")
head_wf = rep(HEAD, "  name: pvb-run2-hello\n", "  name: pvb-f1-snippets\n")
body = head_wf + "  tasks:\n" + t + "  timeout:\n    exec_timeout: 45m\n"
(ROOT / "figs" / "wf_f1_snippets.yaml").write_text(head + body, encoding="utf-8", newline="\n")
print("ok")
