"""生成 pvb-p206x-probe（2026-12-02，docs/08 R1 / R2 的准备）：在云上打印每个模型各层的输出形状，再按实际形状写中间层与逐时间步 token 的读法。
以 workflows/pvb-p206a3-smoke.yaml（已在平台跑通）为模板，只换脚本、参数、环境；两个任务（两个环境包），各 1 卡，互不依赖：
  env2     brainbert、mvpformer_s、mvpformer_m、popt、chronos（环境 pvb-env-2）
  moment   moment（环境 pvb-env-moment-1）
不读真实数据（假数据，形状同真实观测段），只回传日志。预计各 ≈ 15–25 min（解压环境 + 加载 MVPFormer-M），≈ ¥2。
用法：python tools/make_p206x_probe.py
"""
from pathlib import Path

WF = Path(__file__).resolve().parents[1] / "workflows"
src = (WF / "pvb-p206a3-smoke.yaml").read_text(encoding="utf-8")
TASK = src[src.index("  - name: run\n"): src.index("  timeout:\n")]
B = "s3://tenant-vww8n20rmcahx6ur-20260904-1fbu"
ENV = {"env2": ("030033776fc027313a22947eff6ffd27db4c3449664de067c35f7717e19a4df3", "pvb-venv-2.tar.gz", "pvb-2", "pvb/env/pvb-env-2/"),
       "moment": ("bd7c876d547902b8e71fd12efafcd8936ccaff2f10d3672a8eff34578e602b8e", "pvb-venv-moment-1.tar.gz", "pvb-moment",
                  "pvb/env/pvb-env-moment-1/")}
OLD_CMD = ("          PYTHONPATH=$PRJ_CODE $PY scripts/p206a_smoke.py --models-dir $PRJ_DATA/models \\\n"
           "            --only BrainBERT,MVPFormer-S,MVPFormer-M,PopT --report $PRJ_OUT/logs/${PRJ_RUN_ID}_smoke_env2.txt\n")


def rep(s, a, b):
    assert s.count(a) == 1, a[:70]
    return s.replace(a, b)


def task(name, env, models):
    sha, tar, venv, url = ENV[env]
    t = TASK
    t = rep(t, "  - name: run\n", f"  - name: {name}\n")
    t = rep(t, "export PRJ_RUN_ID={{workflow_id}}\n", "export PRJ_RUN_ID={{workflow_id}}_" + name + "\n")
    t = rep(t, "EXPECT=030033776fc027313a22947eff6ffd27db4c3449664de067c35f7717e19a4df3", f"EXPECT={sha}")
    t = rep(t, "GOT=$(sha256sum {{input:2}}/pvb-venv-2.tar.gz", "GOT=$(sha256sum {{input:2}}/" + tar)
    t = rep(t, "tar -xzf {{input:2}}/pvb-venv-2.tar.gz", "tar -xzf {{input:2}}/" + tar)
    t = rep(t, "PY=/osmo/run/workspace/envs/pvb-2/bin/python", f"PY=/osmo/run/workspace/envs/{venv}/bin/python")
    t = rep(t, OLD_CMD, f"          PYTHONPATH=$PRJ_CODE $PY scripts/p206x_probe_layers.py --models {models} --models-dir $PRJ_DATA/models\n")
    t = rep(t, 'echo "step=scripts/p206a_smoke.py"', 'echo "step=scripts/p206x_probe_layers.py"')
    t = rep(t, f"    - url: {B}/pvb/env/pvb-env-2/  # A2 的环境包（只读）\n", f"    - url: {B}/{url}  # 环境包（只读）\n")
    return t


T = [task("env2", "env2", "brainbert,mvpformer_s,mvpformer_m,popt,chronos"), task("moment", "moment", "moment")]
head = ("# pvb-p206x-probe：打印 P206 各模型各层的输出形状（docs/08 R1 / R2 的准备，2026-12-02）。由 tools/make_p206x_probe.py 从 pvb-p206a3-smoke.yaml 生成，不要手改\n"
        "# 两个任务各 1 卡、并行；假数据，不读真实数据；预计各 ≈ 15–25 min、合计 ≈ ¥2。核对：日志末行 SUMMARY_PROBE 各模型 OK\n")
body = ("workflow:\n  name: pvb-p206x-probe\n  resources:\n    default:\n      gpu: 1\n      cpu: 16\n      memory: 64Gi\n"
        "      storage: 100Gi\n      platform: l20\n  tasks:\n" + "".join(T) + "  timeout:\n    exec_timeout: 120m\n")
(WF / "pvb-p206x-probe.yaml").write_text(head + body, encoding="utf-8", newline="\n")
print("ok")
