"""生成 P206 的提取 / 评估工作流（2026-11-30）。以 workflows/pvb-p206c-gate.yaml 为模板，不手写多份 YAML。

提取（D，全部 74 名患者 117 个 run，原始数据走 Bucket 内网 ≈ 269 GiB）——按 C 的实测吞吐（docs/06 第 8 节）拆成 4 个互不依赖的工作流，同时跑：
  pvb-p206d-ext-fast     环境 pvb-env-2：brainbert、popt、mvpformer_s、mvpformer_m 各带 -rand（8 个版本）     4 卡 ≈ 1 h
  pvb-p206d-ext-chronos  环境 pvb-env-2：chronos                                                              4 卡 ≈ 3–3.5 h
  pvb-p206d-ext-chronosr 环境 pvb-env-2：chronos-rand                                                         4 卡 ≈ 3–3.5 h
  pvb-p206d-ext-moment   环境 pvb-env-moment-1：moment、moment-rand                                           4 卡 ≈ 1 h（吞吐未实测）
  每个 run 做完就写 npz（已有的跳过）：超时被杀时重交同一个文件即可续上
  ★ 12-02：上面 4 个并发提取失败（4 份 269 GiB 同时拷，见 docs/05 12-02）；而且“已有的跳过”在云上不成立（容器里没有 Bucket 上的表征）。
    改为 pvb-p206d-ext-chain：5 个任务串联、每个把 pvb/data/t2/d5/fm/ 软链接进来（chain_wf）
评估（环境 s2r-env-3，与 P205 / P205b 同一个数值环境；按“患者 × 部分”并行）：
  pvb-p206c-eval         闸门 5 人 × C 的 8 个版本：验证提速后的 eval（C 的表征已在 Bucket）
  pvb-p206d-eval         73 人 × 12 个版本：提取全部做完后再提交
用法：python tools/make_p206d.py
"""
from pathlib import Path

WF = Path(__file__).resolve().parents[1] / "workflows"
src = (WF / "pvb-p206c-gate.yaml").read_text(encoding="utf-8")
EXT = src[src.index("  - name: extract\n"): src.index("  - name: eval\n")]
EVA = src[src.index("  - name: eval\n"): src.index("  timeout:\n")]
RES = """  resources:
    default:
      gpu: 4
      cpu: 60
      memory: 360Gi
      storage: {storage}
      platform: l20
"""
B = "s3://tenant-vww8n20rmcahx6ur-20260904-1fbu"
ENV = {
    "env2": ("030033776fc027313a22947eff6ffd27db4c3449664de067c35f7717e19a4df3", "pvb-venv-2.tar.gz", "pvb-2", "pvb/env/pvb-env-2/"),
    "moment": ("bd7c876d547902b8e71fd12efafcd8936ccaff2f10d3672a8eff34578e602b8e", "pvb-venv-moment-1.tar.gz", "pvb-moment",
               "pvb/env/pvb-env-moment-1/"),
}
FAST = "brainbert,brainbert-rand,popt,popt-rand,mvpformer_s,mvpformer_s-rand,mvpformer_m,mvpformer_m-rand"
ALL12 = FAST + ",chronos,chronos-rand,moment,moment-rand"
C8 = "brainbert,brainbert-rand,popt,popt-rand,mvpformer_s,mvpformer_s-rand,mvpformer_m,chronos"


def rep(s, a, b):
    assert s.count(a) == 1, a[:60]
    return s.replace(a, b)


def extract_wf(name, env, models, hours, note):
    sha, tar, venv, url = ENV[env]
    t = EXT
    t = rep(t, '      PRJ_ARGS: "--models brainbert,brainbert-rand,popt,popt-rand,mvpformer_s,mvpformer_s-rand,mvpformer_m,chronos --workers 4 --gpus 4"',
            f'      PRJ_ARGS: "--models {models} --subjects all --workers 4 --gpus 4"')
    t = rep(t, "030033776fc027313a22947eff6ffd27db4c3449664de067c35f7717e19a4df3", sha)
    t = rep(t, "GOT=$(sha256sum {{input:0}}/pvb-venv-2.tar.gz", "GOT=$(sha256sum {{input:0}}/" + tar)
    t = rep(t, "tar -xzf {{input:0}}/pvb-venv-2.tar.gz", "tar -xzf {{input:0}}/" + tar)
    t = rep(t, "PY=/osmo/run/workspace/envs/pvb-2/bin/python", f"PY=/osmo/run/workspace/envs/{venv}/bin/python")
    # 原始数据：整个 ds004080（74 人）代替 5 个患者目录
    a = t.index("        D5=$PRJ_DATA/raw/ds004080\n")
    b = t.index("        echo \"data_in:")
    t = t[:a] + "        D5=$PRJ_DATA/raw/ds004080\n        mkdir -p $D5 && cp -as {{input:3}}/. $D5/ && DATA_OK=OK\n" + t[b:]
    a = t.index("    - url: " + B + "/pvb/data/raw/ds004080/sub-ccepAgeUMCU01/\n")
    b = t.index("    outputs:\n")
    t = t[:a] + f"    - url: {B}/pvb/data/raw/ds004080/   # 全部 74 人（≈ 269 GiB，内网）\n" + t[b:]
    t = rep(t, "    - url: " + B + "/pvb/env/pvb-env-2/\n", f"    - url: {B}/{url}\n")
    t = rep(t, "timeout 150m $PY", f"timeout {int(hours * 60 - 40)}m $PY")
    head = (f"# {name}：P206 D 的提取（{note}）。由 tools/make_p206d.py 从 pvb-p206c-gate.yaml 生成（2026-11-30），不要手改\n"
            f"# 模型 {models}；环境 {env}；74 名患者 117 个 run；每个 run 做完就写 npz、已有的跳过 → 超时被杀就重交同一个文件\n"
            f"# 预计花费 ≈ 4 卡 × {hours:.1f} h × ¥2.8 ≈ ¥{4 * hours * 2.8:.0f}（上限按 exec_timeout）\n")
    body = f"workflow:\n  name: {name}\n" + RES.format(storage="330Gi") + "  tasks:\n" + t + f"  timeout:\n    exec_timeout: {int(hours * 60)}m\n"
    (WF / f"{name}.yaml").write_text(head + body, encoding="utf-8", newline="\n")


def chain_task(task, env, models, inner_min, prev):
    """串联工作流里的一个提取任务（2026-12-02）。与 extract_wf 的区别：
    ① 把 Bucket 上已有的表征 pvb/data/t2/d5/fm/ 软链接进容器 → p206_extract.py 的“已存在就跳过”在云上生效
       （软链接不是 -type f，不会被重新回传）；② prev 非空时等上一个任务结束、回传之后才开始，同一时刻只拷一份 ds004080。"""
    sha, tar, venv, url = ENV[env]
    t = EXT
    t = rep(t, "  - name: extract\n", f"  - name: {task}\n")
    t = rep(t, "export PRJ_RUN_ID={{workflow_id}}_extract", "export PRJ_RUN_ID={{workflow_id}}_" + task)
    t = rep(t, '      PRJ_ARGS: "--models brainbert,brainbert-rand,popt,popt-rand,mvpformer_s,mvpformer_s-rand,mvpformer_m,chronos --workers 4 --gpus 4"',
            f'      PRJ_ARGS: "--models {models} --subjects all --workers 4 --gpus 4"')
    t = rep(t, "030033776fc027313a22947eff6ffd27db4c3449664de067c35f7717e19a4df3", sha)
    t = rep(t, "GOT=$(sha256sum {{input:0}}/pvb-venv-2.tar.gz", "GOT=$(sha256sum {{input:0}}/" + tar)
    t = rep(t, "tar -xzf {{input:0}}/pvb-venv-2.tar.gz", "tar -xzf {{input:0}}/" + tar)
    t = rep(t, "PY=/osmo/run/workspace/envs/pvb-2/bin/python", f"PY=/osmo/run/workspace/envs/{venv}/bin/python")
    a = t.index("        D5=$PRJ_DATA/raw/ds004080\n")
    b = t.index("        echo \"data_in:")
    t = t[:a] + ("        D5=$PRJ_DATA/raw/ds004080\n        mkdir -p $D5 && cp -as {{input:3}}/. $D5/ && DATA_OK=OK\n"
                 "        # 已有表征（Bucket 上的 data/t2/d5/fm/，含 C 的闸门 5 人与之前回传的 D）→ 已完成的 run 跳过\n"
                 "        FM=$PRJ_DATA/t2/d5/fm\n"
                 "        mkdir -p $FM && cp -as {{input:4}}/. $FM/\n"
                 "        for m in $(echo \"$PRJ_ARGS\" | sed -n 's/.*--models \\([^ ]*\\).*/\\1/p' | tr ',' ' '); do "
                 "echo \"fm_in: $m 已有 $(find -L $FM/$m -name '*_emb.npz' 2>/dev/null | wc -l) 个 run\"; done\n") + t[b:]
    a = t.index("    - url: " + B + "/pvb/data/raw/ds004080/sub-ccepAgeUMCU01/\n")
    b = t.index("    outputs:\n")
    dep = f"    - task: {prev}             # 上一个任务结束、回传之后才开始（同一时刻只拷一份 ds004080）\n" if prev else ""
    t = t[:a] + (f"    - url: {B}/pvb/data/raw/ds004080/   # 全部 74 人（≈ 269 GiB，内网）\n"
                 f"    - url: {B}/pvb/data/t2/d5/fm/   # 已有表征（跳过用）\n" + dep) + t[b:]
    t = rep(t, "    - url: " + B + "/pvb/env/pvb-env-2/\n", f"    - url: {B}/{url}\n")
    t = rep(t, "timeout 150m $PY", f"timeout {inner_min}m $PY")
    return t


def chain_wf(name, steps, inner_min, task_min, note):
    tasks, prev = "", ""
    for task, env, models in steps:
        tasks += chain_task(task, env, models, inner_min, prev)
        prev = task
    n = len(steps)
    lines = "\n".join(f"#   {i + 1}. {task}：环境 {env}，模型 {models}" for i, (task, env, models) in enumerate(steps))
    head = (f"# {name}：P206 D 的提取（{note}）。由 tools/make_p206d.py 生成（2026-12-02），不要手改\n"
            f"# 11-30 的 4 个并发提取失败（docs/05 12-02）：4 份 269 GiB 同时拷 → 拷入 3 h+、回传被拖慢、节点磁盘不够被驱逐\n"
            f"# 现在：{n} 个任务串联（同一时刻只拷一份）；每个任务把 Bucket 上已有的表征软链接进来、已完成的 run 跳过；\n"
            f"# 每个任务计算 ≤ {inner_min} min（外层 timeout）后收尾回传，下一个任务接着做剩下的；同一组模型排两次就是为了接力\n"
            f"{lines}\n"
            f"# 预计：单独拷 ds004080 ≈ 16 min；fast 计算 ≈ 40 min、chronos ≈ 2.2 h（扣掉 C 已有的 17 个 run）、moment 未实测\n"
            f"#   → 合计 ≈ 5.5 h × 4 卡 × ¥2.8 ≈ ¥60；上限 {n} × {task_min} min × 4 卡 × ¥2.8 ≈ ¥{n * task_min / 60 * 4 * 2.8:.0f}\n"
            f"# exec_timeout 按“整个工作流合计”设；若平台按任务算，每个任务也有外层 timeout {inner_min}m 兜底\n")
    body = (f"workflow:\n  name: {name}\n" + RES.format(storage="400Gi") + "  tasks:\n" + tasks
            + f"  timeout:\n    exec_timeout: {n * task_min}m\n")
    (WF / f"{name}.yaml").write_text(head + body, encoding="utf-8", newline="\n")


def eval_wf(name, models, subjects, procs, minutes, note):
    t = EVA
    t = rep(t, '      PRJ_ARGS: "--models brainbert,brainbert-rand,popt,popt-rand,mvpformer_s,mvpformer_s-rand,mvpformer_m,chronos --procs 5"',
            f'      PRJ_ARGS: "--models {models}{" --subjects " + subjects if subjects else ""} --procs {procs}"')
    for k in ("OMP", "MKL", "OPENBLAS"):
        t = rep(t, f'      {k}_NUM_THREADS: "8"', f'      {k}_NUM_THREADS: "1"')
    t = rep(t, "    - task: extract\n", "")
    t = rep(t, "timeout 100m $PY", f"timeout {minutes - 20}m $PY")
    head = (f"# {name}：P206 的评估（{note}）。由 tools/make_p206d.py 从 pvb-p206c-gate.yaml 生成（2026-11-30），不要手改\n"
            f"# 按“患者 × 部分（baseline + 每个模型）”并行，{procs} 个进程、每个进程单线程；预测头的高维块变换已缓存（逐位不变）\n")
    body = f"workflow:\n  name: {name}\n" + RES.format(storage="100Gi") + "  tasks:\n" + t + f"  timeout:\n    exec_timeout: {minutes}m\n"
    (WF / f"{name}.yaml").write_text(head + body, encoding="utf-8", newline="\n")


# 11-30 的 4 个并发提取（extract_wf）已失败、文件已删；chronos-rand 已完成（117 / 117，在 Bucket）。12-02 起用一个串联工作流：
chain_wf("pvb-p206d-ext-chain", [
    ("fast", "env2", FAST),
    ("chronos_a", "env2", "chronos"),
    ("chronos_b", "env2", "chronos"),
    ("moment_a", "moment", "moment,moment-rand"),
    ("moment_b", "moment", "moment,moment-rand"),
], inner_min=100, task_min=150, note="剩下的 11 个版本；chronos-rand 11-30 已完成")
eval_wf("pvb-p206c-eval", C8, "", 45, 90, "闸门 5 人，C 的 8 个版本；验证提速")
eval_wf("pvb-p206d-eval", ALL12, "all", 56, 240, "74 人（UMCU73 不可评估），12 个版本；提取全部做完后提交")
print("ok")
