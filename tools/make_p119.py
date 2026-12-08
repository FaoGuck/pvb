"""P119 / P119b / P123 / P215-T1（docs/15 第 6.3、7 节，2026-12-08 锁定）：生成实验配置 + 工作流 pvb-p119-t1sup。不手写。

配置（每个 × d1 / d4；评估协议 = T1 合并主检验的 _tie 协议：keep_W3、y_cont / y_bin、同正则网格、tie_tol 1e-4、1000 次置换、pca none）：
  E119_state_<ds>         P119 预测器族 P1–P5 + prev1 + classical_W1（scripts/p119_probe.py；P2 的交互列在脚本里现算）
  E119_state_muhigh_<ds>  P119 分层：只用 μ 幅值 ≥ 每人中位数的一半试验，重做 P1、P2
  E119b_curve_cls_<ds>    P119b：classical_W1 / W4、prev1 × 训练折 25 / 50 / 75 / 100 %（前三档各 3 个抽样种子）
  E119b_curve_fm_<ds>     P119b：REVE / LaBraM / CBraMod W4（末层 meanpool）× 同上
  E123_seqdep_<ds>        P123（探索性）：反应历史的各种拆法
  E215_overlap_<ds>       P215-T1（探索性；scripts/p215_t1_overlap.py）
工作流：6 个任务同时跑、各 4 卡：<ds>_state（E119 → E119 muhigh → E123 → E215）、<ds>_cls、<ds>_fm
用法：python tools/make_p119.py
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXP, WF = ROOT / "configs" / "experiments", ROOT / "workflows"
B = "s3://tenant-vww8n20rmcahx6ur-20260904-1fbu"
BUDGET, INNER, OUTER = 140, 150, 170

HDR = ("# {what}\n# docs/15 第 6.3、7 节（2026-12-08 锁定，看结果之前）；由 tools/make_p119.py 生成，不要手改\n"
       "# 评估协议与 T1 合并主检验的 _tie 配置相同（E106b_window_classical_d1_tie 等）：keep_W3、y_cont / y_bin、正则网格、tie_tol、1000 次置换\n")

COMMON = """seed: 0

trials:
  keep_column: keep_W3{subset}
targets:
  y_cont:
    column: mep_resid
    task: regression
  y_bin:
    column: mep_resid
    task: classification
    split: block_median
{extra}
predictors:
{preds}
cv:
  outer: leave_one_block_out
  inner: leave_one_block_out
  standardize: train_fold
  pca: [none]
ridge:
  alphas: {{logspace: [-2, 6, 33]}}
  inner_metric: mse
logistic:
  lambdas: {{logspace: [-1, 4, 11]}}
  newton_iters: 25
  inner_metric: auc
  tie_tol: 1.0e-4

permutation:
  n: 1000
  within: block
"""

P2 = "[mu_sin, mu_cos, mu_logamp, mu_sin_x_logamp, mu_cos_x_logamp]"
P4 = "[mu_sin, mu_cos, mu_logamp, mu_sin_x_logamp, mu_cos_x_logamp, loc_W1_mu, loc_W1_beta]"
CW = lambda w: f"    window: {w}\n    prefixes: [pow_{w}_, loc_{w}_, glob_{w}_, slope_{w}, offset_{w}]\n    columns: [mu_sin, mu_cos, mu_amp]\n"  # noqa: E731
PREV1 = "  prev1:\n    type: history\n    kind: causal\n    lags: [1]\n    window: 25\n"

STATE = (f"  P1_phase:\n    window: W1\n    columns: [mu_sin, mu_cos]\n"
         f"  P2_phase_amp:\n    window: W1\n    columns: {P2}\n"
         f"  P3_locpow:\n    window: W1\n    columns: [loc_W1_mu, loc_W1_beta]\n"
         f"  P4_state:\n    window: W1\n    columns: {P4}\n"
         f"  P5_state_prev1:\n    window: W1\n    columns: {P4}\n    history: {{kind: causal, lags: [1], window: 25}}\n"
         + PREV1 + "  classical_W1:\n" + CW("W1"))
MUHIGH = (f"  P1_phase:\n    window: W1\n    columns: [mu_sin, mu_cos]\n"
          f"  P2_phase_amp:\n    window: W1\n    columns: {P2}\n")
CURVE_CLS = "  classical_W1:\n" + CW("W1") + "  classical_W4:\n" + CW("W4") + PREV1
CURVE_FM = "".join(f"  {m}_W4: {{type: embedding, dir: {m}, window: W4, pool: meanpool, layers: [last]}}\n" for m in ("reve", "labram", "cbramod"))
FRAC = "train_fraction:\n  fractions: [0.25, 0.5, 0.75, 1.0]\n  seeds: [0, 1, 2]\n  min_per_block: 10\n"
SEQ = ("  prev1:\n    type: history\n    kind: causal\n    lags: [1]\n    window: 25\n"
       "  prev3:\n    type: history\n    kind: causal\n    lags: [1, 2, 3]\n    window: 25\n"
       "  prev3_mean:\n    type: history\n    kind: causal_mean\n    lags: [1, 2, 3]\n    window: 25\n"
       "  roll10:\n    type: history\n    kind: causal_roll\n    roll: 10\n    window: 25\n"
       "  prev1_blockdm:\n    type: history\n    kind: causal_blockdm\n    window: 25\n"
       "  prev1_plus_roll10:\n    type: history_multi\n    parts:\n      - {kind: causal, lags: [1], window: 25}\n"
       "      - {kind: causal_roll, roll: 10, window: 25}\n"
       "  prev1_raw:\n    type: history\n    kind: raw\n    lags: [1]\n"
       "  roll10_raw:\n    type: history\n    kind: raw_roll\n    roll: 10\n"
       "  prev1_raw_blockdm:\n    type: history\n    kind: raw_blockdm\n"
       "  block_idx:\n    type: history\n    kind: block_index\n")


def cfg(exp_id, ds, what, preds, subset="", extra=""):
    s = HDR.format(what=what) + f"exp_id: {exp_id}\ndataset: {ds}\n" + COMMON.format(subset=subset, extra=extra, preds=preds)
    (EXP / f"{exp_id}.yaml").write_text(s, encoding="utf-8", newline="\n")
    return f"configs/experiments/{exp_id}.yaml"


P215 = """exp_id: E215_overlap_{ds}
dataset: {ds}
trials:
  keep_column: keep_W3
windows: [W1, W4]
models:
  - {{name: reve, dir: reve, window: W1}}
  - {{name: labram, dir: labram, window: W1}}
  - {{name: cbramod, dir: cbramod, window: W1}}
  - {{name: reve, dir: reve, window: W4}}
  - {{name: labram, dir: labram, window: W4}}
  - {{name: cbramod, dir: cbramod, window: W4}}
  - {{name: random_reve_s0, dir: random_init_reve, window: W4, seed: 0}}
  - {{name: random_labram_s0, dir: random_init_labram, window: W4, seed: 0}}
  - {{name: random_cbramod_s0, dir: random_init_cbramod, window: W4, seed: 0}}
ridge:
  alphas: {{logspace: [-2, 6, 33]}}
  inner_metric: mse
"""


def make_cfgs():
    J = {}
    for ds in ("d1", "d4"):
        a = cfg(f"E119_state_{ds}", ds, "P119 T1 状态标志物：P1–P5 + prev1 + classical_W1", STATE)
        b = cfg(f"E119_state_muhigh_{ds}", ds, "P119 分层（支持证据）：只用 μ 幅值高的一半试验，P1、P2", MUHIGH, subset="\n  subset: mu_high")
        c = cfg(f"E119b_curve_cls_{ds}", ds, "P119b T1 数据量曲线：经典 W1 / W4、prev1", CURVE_CLS, extra=FRAC)
        d = cfg(f"E119b_curve_fm_{ds}", ds, "P119b T1 数据量曲线：3 个模型 W4", CURVE_FM, extra=FRAC)
        e = cfg(f"E123_seqdep_{ds}", ds, "P123 MEP 序列依赖拆解（探索性）", SEQ)
        f = f"configs/experiments/E215_overlap_{ds}.yaml"
        (ROOT / f).write_text(HDR.format(what="P215-T1 嵌入与经典特征重叠（探索性；scripts/p215_t1_overlap.py）") + P215.format(ds=ds),
                              encoding="utf-8", newline="\n")
        pp, pf = "scripts/p119_probe.py", "scripts/p215_t1_overlap.py"
        J[f"{ds}_state"] = [f"{pp}:{a}", f"{pp}:{b}", f"{pp}:{e}", f"{pf}:{f}"]
        J[f"{ds}_cls"] = [f"{pp}:{c}"]
        J[f"{ds}_fm"] = [f"{pp}:{d}"]
    return J


def rep(s, a, b):
    assert s.count(a) == 1, a[:70]
    return s.replace(a, b)


def task(name, args, d1, u1, d2, u2, TASK):
    t = TASK
    t = rep(t, "  - name: run\n", f"  - name: {name}\n")
    t = rep(t, "export PRJ_RUN_ID={{workflow_id}}\n", "export PRJ_RUN_ID={{workflow_id}}_" + name + "\n")
    t = rep(t, "      PRJ_STEP: scripts/s00_hello.py          # ★1", "      PRJ_STEP: scripts/p119_launch.py")
    t = rep(t, '      PRJ_ARGS: ""   # ★2', f'      PRJ_ARGS: "{args}"')
    t = rep(t, "      PRJ_DATA_IN: data/audit/d1        # ★3", f"      PRJ_DATA_IN: {d1}")
    t = rep(t, "      PRJ_DATA_IN2: data/audit/d1_copy   # ★3b", f"      PRJ_DATA_IN2: {d2}")
    t = rep(t, "PYTHONPATH=$PRJ_CODE MPLBACKEND=Agg $PY $PRJ_STEP $PRJ_ARGS",
            f"PYTHONPATH=$PRJ_CODE MPLBACKEND=Agg timeout {INNER}m $PY $PRJ_STEP $PRJ_ARGS")
    t = rep(t, f"    - url: {B}/s2r/data/audit/d1/   # ★4（hello：只读借用 S2R 的小目录）\n", f"    - url: {u1}\n")
    t = rep(t, f"    - url: {B}/s2r/data/audit/d1/   # ★4b（hello：同一个小目录再拉一次）\n", f"    - url: {u2}\n")
    return t


def make_wf(J):
    src = (WF / "pvb-run2.yaml").read_text(encoding="utf-8")
    TASK = src[src.index("  - name: run\n"): src.index("  timeout:\n")]
    D = {"d1": ("data/interim/d1/qc", f"{B}/s2r/data/interim/d1/qc/   # 只读借用 S2R（与 P101b 相同）",
                "data/features/d1", f"{B}/s2r/data/features/d1/   # 只读借用 S2R：经典特征 + 表征（含随机初始化）"),
         "d4": ("data/interim/d4/qc", f"{B}/pvb/data/interim/d4/qc/   # P113",
                "data/features/d4", f"{B}/pvb/data/features/d4/   # P114 经典特征 + P115 表征")}
    T = [task(name, f"--budget-min {BUDGET} --jobs {','.join(jobs)}", *D[name[:2]], TASK) for name, jobs in J.items()]
    total = OUTER * len(T)
    head = ("# pvb-p119-t1sup：P119 状态标志物、P119b T1 数据量曲线、P123 序列依赖、P215-T1 重叠（docs/15 第 7 节）。"
            "由 tools/make_p119.py 从 pvb-run2.yaml 生成（2026-12-08），不要手改\n"
            "# 6 个任务同时跑、各 4 卡；按 E106 / E106b 实测（4 卡每个预测器 × 2 目标约 1–2 min）推算每个任务 ≈ 0.5–1 h（含解环境）\n"
            "# 花费 ≈ 6 × 4 卡 × ≈ 1 h × ¥2.8 ≈ ¥50–70\n"
            f"# exec_timeout 按“全部任务合计”设（{total} min）；每个任务外层 timeout {INNER} min、启动器预算 {BUDGET} min，到点收尾回传\n"
            "# 核对：每个任务 SUMMARY_LAUNCH ok=N/N、各实验 SUMMARY_P119 / SUMMARY_P215 subjects_ok（D1 20/20、D4 13/13）\n")
    body = ("workflow:\n  name: pvb-p119-t1sup\n  resources:\n    default:\n      gpu: 4\n      cpu: 60\n      memory: 360Gi\n"
            "      storage: 150Gi\n      platform: l20\n  tasks:\n" + "".join(T) + f"  timeout:\n    exec_timeout: {total}m\n")
    (WF / "pvb-p119-t1sup.yaml").write_text(head + body, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    J = make_cfgs()
    make_wf(J)
    print("配置", 6 * 2, "份；工作流 workflows/pvb-p119-t1sup.yaml")
