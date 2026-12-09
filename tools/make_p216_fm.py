"""P216 第二步：Mayo 外部复验的 P206 提取 + 评估工作流（2026-12-09；设计锁定 00 第 14 节 2026-12-09、docs/17）。不手写 YAML。

与 D5 的 P206 D 完全同一读法、同一预测头：提取 = scripts/p206_extract.py、评估 = scripts/p206_eval.py，
只加 --config configs/datasets/p_p216_mayo.yaml；容器里 PRJ_DATA = data/p216、PRJ_OUT = out/p216（与 D5 分开）。
模板 = workflows/pvb-p206c-gate.yaml 的 extract / eval 任务（与 tools/make_p206d.py 的 chain_task / eval_wf 同一改法）。

pvb-p216-fm：串联（同一时刻只拷一份 Mayo 转换数据 ≈ 75 GiB）
  fast       环境 pvb-env-2：brainbert、popt、mvpformer_s、mvpformer_m 各带 -rand（8 个版本）
  chronos    环境 pvb-env-2：chronos
  chronosr   环境 pvb-env-2：chronos-rand
  moment     环境 pvb-env-moment-1：moment、moment-rand
  relay      环境 pvb-env-2：10 个版本再过一遍（已完成的 run 跳过；上面哪个任务超时就由它接着做，没有剩的只花拷入时间）
  eval       环境 s2r-env-3：p206_eval.py --subjects all，12 个版本
  每个提取任务把 Bucket 上的 pvb/data/p216/t2/d5/ 软链接进容器（prep 已建好这个目录）→ 前面任务回传的 fm/ 在后面任务里可见，
  “已存在就跳过”生效；软链接不是 -type f，不会重复回传。
  Bucket 上还不存在的目录（data/p216/t2/d5/fm/）不单独作为输入，只经它的上一级目录进来。
耗时（按 D5 实测吞吐，out/runs/P206_extract_d5/20261202-*：每卡 chronos ≈ 117、moment ≈ 730、其余 ≈ 3 300–5 300 通道段/s；
      D5 全部 117 个 run ≈ 8.26 M 通道段）：Mayo 的通道段数在 prep 回来后由 P204 观测段 × 通道数算出，见 docs/17 第 7 节。
用法：python tools/make_p216_fm.py [--minutes fast,chronos,chronosr,moment,relay,eval]
"""
import argparse
from pathlib import Path

WF = Path(__file__).resolve().parents[1] / "workflows"
src = (WF / "pvb-p206c-gate.yaml").read_text(encoding="utf-8")
EXT = src[src.index("  - name: extract\n"): src.index("  - name: eval\n")]
EVA = src[src.index("  - name: eval\n"): src.index("  timeout:\n")]
B = "s3://tenant-vww8n20rmcahx6ur-20260904-1fbu"
CFG = "configs/datasets/p_p216_mayo.yaml"
RES = ("  resources:\n    default:\n      gpu: 4\n      cpu: 60\n      memory: 360Gi\n      storage: {storage}\n"
       "      platform: l20\n")
ENV = {
    "env2": ("030033776fc027313a22947eff6ffd27db4c3449664de067c35f7717e19a4df3", "pvb-venv-2.tar.gz", "pvb-2", "pvb/env/pvb-env-2/"),
    "moment": ("bd7c876d547902b8e71fd12efafcd8936ccaff2f10d3672a8eff34578e602b8e", "pvb-venv-moment-1.tar.gz", "pvb-moment",
               "pvb/env/pvb-env-moment-1/"),
}
FAST = "brainbert,brainbert-rand,popt,popt-rand,mvpformer_s,mvpformer_s-rand,mvpformer_m,mvpformer_m-rand"
ENV2_ALL = FAST + ",chronos,chronos-rand"
ALL12 = ENV2_ALL + ",moment,moment-rand"
DATA_EXPORT = ("export PRJ_CODE=$ROOT/pvb PRJ_DATA=$ROOT/data/p216 PRJ_OUT=$ROOT/out/p216   # P216：与 D5 分开\n"
               "        mkdir -p $ROOT/out/logs")


def rep(s, a, b):
    assert s.count(a) == 1, (a[:80], s.count(a))
    return s.replace(a, b)


def ext_task(task, env, models, inner_min, prev):
    sha, tar, venv, url = ENV[env]
    t = EXT
    t = rep(t, "  - name: extract\n", f"  - name: {task}\n")
    t = rep(t, "export PRJ_CODE=$ROOT/pvb PRJ_DATA=$ROOT/data PRJ_OUT=$ROOT/out", DATA_EXPORT)
    t = rep(t, "export PRJ_RUN_ID={{workflow_id}}_extract", "export PRJ_RUN_ID={{workflow_id}}_" + task)
    t = rep(t, '      PRJ_ARGS: "--models brainbert,brainbert-rand,popt,popt-rand,mvpformer_s,mvpformer_s-rand,mvpformer_m,chronos --workers 4 --gpus 4"',
            f'      PRJ_ARGS: "--config {CFG} --models {models} --subjects all --workers 4 --gpus 4"')
    t = rep(t, "030033776fc027313a22947eff6ffd27db4c3449664de067c35f7717e19a4df3", sha)
    t = rep(t, "GOT=$(sha256sum {{input:0}}/pvb-venv-2.tar.gz", "GOT=$(sha256sum {{input:0}}/" + tar)
    t = rep(t, "tar -xzf {{input:0}}/pvb-venv-2.tar.gz", "tar -xzf {{input:0}}/" + tar)
    t = rep(t, "PY=/osmo/run/workspace/envs/pvb-2/bin/python", f"PY=/osmo/run/workspace/envs/{venv}/bin/python")
    a = t.index("        D5=$PRJ_DATA/raw/ds004080\n")
    b = t.index("\n", t.index("        echo \"data_in:")) + 1
    t = t[:a] + (
        "        RAW=$PRJ_DATA/raw/p216_mayo\n"
        "        mkdir -p $RAW && cp -as {{input:3}}/. $RAW/ && DATA_OK=OK\n"
        "        # prep 的产出（标签、观测段、坐标）+ 已回传的表征 fm/ → 已完成的 run 跳过\n"
        "        T2=$PRJ_DATA/t2/d5\n"
        "        mkdir -p $T2 && cp -as {{input:4}}/. $T2/\n"
        "        FM=$T2/fm\n"
        "        for m in $(echo \"$PRJ_ARGS\" | sed -n 's/.*--models \\([^ ]*\\).*/\\1/p' | tr ',' ' '); do "
        "echo \"fm_in: $m 已有 $(find -L $FM/$m -name '*_emb.npz' 2>/dev/null | wc -l) 个 run\"; done\n"
        "        echo \"data_in: $(ls -d $RAW/sub-* | wc -l) 名患者，$(find -L $RAW -name '*_events.tsv' | wc -l) 个 run，"
        "$(du -shL $RAW | cut -f1)；models: $(ls $PRJ_DATA/models | tr '\\n' ' ')\"\n") + t[b:]
    a = t.index("    - url: " + B + "/pvb/data/raw/ds004080/sub-ccepAgeUMCU01/\n")
    b = t.index("    outputs:\n")
    dep = "".join(f"    - task: {d}             # 这个任务结束、回传之后才开始\n" for d in prev)
    t = t[:a] + (f"    - url: {B}/pvb/data/p216/raw/p216_mayo/   # prep 转换后的 BrainVision（≈ 75 GiB，内网）\n"
                 f"    - url: {B}/pvb/data/p216/t2/d5/   # prep 的产出 + 已回传的表征（跳过用）\n" + dep) + t[b:]
    t = rep(t, "    - url: " + B + "/pvb/env/pvb-env-2/\n", f"    - url: {B}/{url}\n")
    t = rep(t, "timeout 150m $PY", f"timeout {inner_min}m $PY")
    return t


def eval_task(inner_min, prev):
    t = EVA
    t = rep(t, "export PRJ_CODE=$ROOT/pvb PRJ_DATA=$ROOT/data PRJ_OUT=$ROOT/out", DATA_EXPORT)
    t = rep(t, '      PRJ_ARGS: "--models brainbert,brainbert-rand,popt,popt-rand,mvpformer_s,mvpformer_s-rand,mvpformer_m,chronos --procs 5"',
            f'      PRJ_ARGS: "--config {CFG} --models {ALL12} --subjects all --procs 56"')
    t = rep(t, "      PRJ_DATA_IN: data/t2/d5\n", "      PRJ_DATA_IN: data/p216/t2/d5\n")
    for k in ("OMP", "MKL", "OPENBLAS"):
        t = rep(t, f'      {k}_NUM_THREADS: "8"', f'      {k}_NUM_THREADS: "1"')
    t = rep(t, f"    - url: {B}/pvb/data/t2/d5/\n", f"    - url: {B}/pvb/data/p216/t2/d5/   # 标签、观测段 + 前面任务回传的表征\n")
    t = rep(t, "    - task: extract\n", "".join(f"    - task: {d}\n" for d in prev))
    t = rep(t, "timeout 100m $PY", f"timeout {inner_min}m $PY")
    return t


def main_mvp(ext_min=40, eval_min=60):
    """pvb-p216-mvp（12-09 补做）：MVPFormer 4 个版本对 > 128 通道的 9 个 run 分块前向（encoders.py MVPFormerEnc.embed），
    已有的 5 个 run 跳过；之后 eval 12 个版本全部重算（评估是确定性的，其他 8 个版本结果不变）。"""
    MVP = "mvpformer_s,mvpformer_s-rand,mvpformer_m,mvpformer_m-rand"
    tasks = ext_task("mvp", "env2", MVP, ext_min, []) + eval_task(eval_min, ["mvp"])
    wall = ext_min + 20 + eval_min + 15
    head = ("# pvb-p216-mvp：P216 补做 MVPFormer（> 128 通道分块前向）+ 评估。由 tools/make_p216_fm.py --mvp 生成（2026-12-09），不要手改\n"
            f"# 墙钟上限 {wall} min；预计提取 ≈ 20 min、eval ≈ 5 min，约 ¥6\n"
            "# 核对：mvp 的 SUMMARY err=0、new=9、skip=5；eval 表征 12 × 14 = 168，B0 / B0+B2 / B3 中位 0.209 / 0.436 / 0.513\n")
    out = (head + "workflow:\n  name: pvb-p216-mvp\n" + RES.format(storage="200Gi") + "  tasks:\n" + tasks
           + f"  timeout:\n    exec_timeout: {wall}m\n")
    assert "ds004080" not in out.replace("P206_extract_d5", ""), "还有 ds004080 的路径"
    assert out.count(f"--config {CFG}") == 2
    (WF / "pvb-p216-mvp.yaml").write_text(out, encoding="utf-8", newline="\n")
    print("ok workflows/pvb-p216-mvp.yaml wall", wall)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mvp", action="store_true", help="生成补做 MVPFormer 的 pvb-p216-mvp.yaml")
    ap.add_argument("--minutes", default="45,100,100,80,60,60", help="各任务计算的外层 timeout（分钟）：fast,chronos,chronosr,moment,relay,eval")
    a = ap.parse_args()
    if a.mvp:
        return main_mvp()
    mf, mc, mcr, mm, mr, me = (int(x) for x in a.minutes.split(","))
    # 两条线并行（同一时刻最多拷 2 份 Mayo 转换数据 ≈ 2 × 70 GiB；12-02 出事的是 4 × 269 GiB）：
    #   A：fast → chronos      B：chronosr → moment      两条线都结束 → relay（env2 的 10 版本，跳过已完成）→ eval
    steps = [("fast", "env2", FAST, mf, []), ("chronos", "env2", "chronos", mc, ["fast"]),
             ("chronosr", "env2", "chronos-rand", mcr, []), ("moment", "moment", "moment,moment-rand", mm, ["chronosr"]),
             ("relay", "env2", ENV2_ALL, mr, ["chronos", "moment"])]
    tasks = "".join(ext_task(t, env, models, m, dep) for t, env, models, m, dep in steps)
    tasks += eval_task(me, ["relay"])
    # 每个任务 = 拷入（≈ 5–10 min）+ 计算（≤ 外层 timeout）+ 回传（≈ 5 min）
    per = {t: m + 20 for t, _, _, m, _ in steps}
    per["eval"] = me + 15
    wall = max(per["fast"] + per["chronos"], per["chronosr"] + per["moment"]) + per["relay"] + per["eval"]
    total = sum(per.values())
    head = ("# pvb-p216-fm：P216 Mayo 外部复验的 P206 提取（12 个版本）+ 评估。由 tools/make_p216_fm.py 生成（2026-12-09），不要手改\n"
            "# 与 D5 的 P206 D 同一读法与预测头（p206_extract.py / p206_eval.py，只加 --config p_p216_mayo.yaml）；PRJ_DATA = data/p216、PRJ_OUT = out/p216\n"
            "# 两条线并行：A = fast（8 版本）→ chronos；B = chronosr → moment（2 版本）；都结束 → relay（env2 的 10 版本，跳过已完成）→ eval\n"
            "# 估计（D5 实测吞吐 × Mayo ≈ 2.0 M 通道段 ≈ 0.49 × D5）：fast 0.3 h、chronos / chronosr 各 1.2 h、moment 0.4 h（4 卡）\n"
            f"# 外层 timeout（min）：{a.minutes}；墙钟上限 {wall} min；卡时上限 {total} min × 4 卡 × ¥2.8 ≈ ¥{total / 60 * 4 * 2.8:.0f}\n"
            "# 核对：每个提取任务 fm_in 行与 SUMMARY exp=P206_extract_d5 … err=0；eval 的 data_in 行“表征 12 × 14 = 168”；\n"
            "#       可评估患者 11（题 B）；B0 / B0+B2 / B3 的中位应与 P205b 一致（0.209 / 0.436 / 0.513）\n")
    body = ("workflow:\n  name: pvb-p216-fm\n" + RES.format(storage="200Gi") + "  tasks:\n" + tasks
            + f"  timeout:\n    exec_timeout: {wall}m\n")
    out = head + body
    assert "ds004080" not in out.replace("P206_extract_d5", ""), "还有 ds004080 的路径"
    assert out.count(f"--config {CFG}") == 6
    (WF / "pvb-p216-fm.yaml").write_text(out, encoding="utf-8", newline="\n")
    print("ok workflows/pvb-p216-fm.yaml", per, "wall", wall, "total", total)


if __name__ == "__main__":
    main()
