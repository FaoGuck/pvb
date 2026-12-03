#!/usr/bin/env python
"""P208 第 2 步：扰动条件化微调的训练与预测（docs/09；pvb/t2/p208.py）。

评估单位、折、可用折、经典特征的观测池 = scripts/p206_eval.load_subject（与 P205b / P206 完全相同）；
观测段样本 = scripts/p208_prep.py 的 t2/d5/p208/<患者>/*_p208.npz。
  --mode A：跨患者（docs/09 第 2 节，主）：患者按固定种子分 --groups 组；每个“测试组 G × 测试折 f”训练一次
  --mode B：患者内：每个“患者 × 测试折 f”训练一次（只训练预测头 + 编码器最后 --last-k 层）
  --variants：classical（同一预测头接 [B0, B1, B2]，C4 的主比较）、mvpformer_s、mvpformer_s-rand、
              zero（嵌入全 0、同一个模型头 → 只剩 B0；硬性冒烟检查，12-03 gate-2 之后加）、
              <模型>-frozen（冻结编码器、可用折全部段的平均嵌入 = P206 读法，接同一个头；12-03 gate-4 之后加）
一个进程一张卡；--job-index / --job-count 把全部训练任务分给几个云任务。只写预测，不算组水平（scripts/p208_summary.py）。
输出：$PRJ_OUT/runs/P208_<A|B>_d5/<时间>_<git7>/preds_<job-index>.parquet（subject、unit、stim_pair、channel、fold、amp_log、
      variant、pred、job）、jobs.tsv（每次训练的用时、最好一轮的内层验证分数）、DONE
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

CODE = Path(os.environ["PRJ_CODE"])
sys.path.insert(0, str(CODE)); sys.path.insert(0, str(CODE / "scripts"))
import p206_eval as pe  # noqa: E402
from pvb.probing import runs  # noqa: E402
from pvb.t2 import encoders as encs, p208  # noqa: E402


def load_patients(subs, cfg, data: Path, log) -> list[p208.Patient]:
    P = []
    for sub in subs:
        try:
            u, pool, pairs, fold_of = pe.load_subject(sub, cfg, data)
            n_ne = len(set(fold_of[p] for p in u.stim_pair.unique()))
            if n_ne < cfg["folds"].get("min_nonempty_folds", cfg["folds"]["k"]):
                log(f"SKIP {sub} 不可评估（非空折 {n_ne}）"); continue
            r = u[u.n1_detected.astype(bool)].reset_index(drop=True)
            r = r.assign(amp_log=pe.amp_target(r.winmin_uv), fold=r.stim_pair.map(fold_of))
            if len(r) < cfg["amplitude"]["min_units"]:
                log(f"SKIP {sub} 有 N1 的单位 {len(r)}"); continue
            files = sorted(glob.glob(str(data / "t2" / "d5" / "p208" / sub / "*_p208.npz")))
            if not files:
                log(f"SKIP {sub} 没有观测段样本"); continue
            chans, X, V, O, BB = p208.merge_runs([dict(np.load(f, allow_pickle=False)) for f in files])
            el = pd.read_parquet(data / "t2" / "d5" / "observation" / f"{sub}_electrodes.parquet").set_index("NAME")
            xyz = np.array([el.loc[c, ["x", "y", "z"]].to_numpy(float) if c in el.index else [np.nan] * 3 for c in chans])
            P.append(p208.Patient(sub=sub, units=r, source=u, fold_of=fold_of, pool=pool, channels=chans, seg_x=X,
                                  seg_valid=V, seg_owner=O, seg_bb=BB, xyz=xyz))
        except Exception as e:  # noqa: BLE001
            log(f"FAIL {sub} 读数据：{e!r}\n{traceback.format_exc()}")
    return P


def enc_factory(variant: str, enc_cfg: dict, models_dir: str, dev: str, last_k: int):
    """→ (无参函数：返回一个新的编码器模块, D)。每次训练都重新加载（预训练权重 / 同一配置的随机初始化，种子 0）。"""
    tt = p208.build_torch()
    if variant == "tiny":                              # 只给本地冒烟用（tests / 模拟数据），不是 P208 的模型
        return (lambda: tt["TinyEncoder"](16)), 16
    if variant == "zero":                              # 硬性冒烟检查：嵌入全 0、同一个头 → 应接近只用距离的 B0（docs/09 第 6 节）
        return (lambda: tt["ZeroEncoder"](768)), 768
    base, rand = (variant[:-5], True) if variant.endswith("-rand") else (variant, False)
    if base != "mvpformer_s":
        raise KeyError(f"P208 现在只接了 mvpformer_s：{variant}")
    from braindecode.models import MVPFormer
    c = dict(enc_cfg.get(base, {}))
    path = Path(models_dir) / c.pop("path", base)

    def make():
        m, _ = encs.load_braindecode(MVPFormer, path, dev, rand, 0)
        if last_k > 0:                                 # 只训练最后 last_k 个 block（方式 B）
            for q in m.parameters():
                q.requires_grad_(False)
            for b in m.blocks[-last_k:]:
                for q in b.parameters():
                    q.requires_grad_(True)
        return tt["MVPFormerSeg"](m, 768)
    return make, 768


def all_jobs(P, mode: str, n_groups: int):
    K = 5
    if mode == "A":
        return [("A", G, f) for G in range(n_groups) for f in range(K)]
    return [("B", pi, f) for pi in range(len(P)) for f in range(K) if (P[pi].units.fold == f).any()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/datasets/p_d5_ds004080.yaml")
    ap.add_argument("--mode", choices=["A", "B"], required=True)
    ap.add_argument("--variants", default="classical,mvpformer_s,mvpformer_s-rand")
    ap.add_argument("--subjects", default="", help="空 = 闸门 5 人；all = 全部")
    ap.add_argument("--groups", type=int, default=5)
    ap.add_argument("--job-index", type=int, default=0)
    ap.add_argument("--job-count", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--lr-enc", type=float, default=1e-5)
    ap.add_argument("--last-k", type=int, default=0, help="只训练编码器最后 k 个 block（0 = 方式 A 全部训练、方式 B 默认 2）")
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=3, help="先线性探测的轮数（编码器不求梯度）")
    ap.add_argument("--accum", type=int, default=8, help="每几个刺激对更新一次")
    ap.add_argument("--train-segs", type=int, default=2, help="训练时每个刺激对取几个段、预测取平均")
    ap.add_argument("--test-segs", type=int, default=8, help="微调变体测试时每个单位最多用几个可用段（很大 = 全部）")
    ap.add_argument("--seed", type=int, default=0, help="训练种子（模型初始化、段的抽取、小批量顺序）；内层验证的划分固定为种子 0")
    ap.add_argument("--tag", default="", help="运行目录再加一层子目录（全量时每个进程一个，避免同一分钟启动的进程撞名）")
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--max-jobs", type=int, default=0, help="调试：只跑前几个训练")
    ap.add_argument("--models-dir", default="")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(CODE / a.config, encoding="utf-8"))
    enc_cfg = yaml.safe_load(open(CODE / cfg["p206"]["encoders_config"], encoding="utf-8"))
    models_dir = a.models_dir or os.path.join(os.environ["PRJ_DATA"], "models")
    data = Path(os.environ["PRJ_DATA"])
    if a.subjects == "all":
        subs = sorted(Path(f).name[: -len("_labels.parquet")] for f in glob.glob(str(data / cfg["labels_dir"] / "*_labels.parquet")))
    else:
        subs = [s for s in a.subjects.split(",") if s] or cfg["subjects_gate"]
    last_k = a.last_k or (2 if a.mode == "B" else 0)
    exp = f"P208_{a.mode}_d5"
    n_subs_all = len(subs)
    if a.mode == "B" and a.job_count > 1:              # 患者内：按患者分片（每个进程只读自己的患者），该片的全部 (患者, 折) 都做
        subs = subs[a.job_index::a.job_count]
    # 一个云任务里几个进程同时启动（每卡一个）：运行目录精确到分钟会撞名 → 按任务编号 / tag 分子目录
    sub_dir = a.tag or (f"j{a.job_index}of{a.job_count}" if a.job_count > 1 else "")
    d = runs.new_run_dir(Path(os.environ["PRJ_OUT"]), exp + (f"/{sub_dir}" if sub_dir else ""))
    runs.write_snapshot(d, {**cfg, "_args": vars(a), "_subjects": subs, "_last_k": last_k})
    log = runs.Log(d)
    try:
        import torch
        dev = "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        dev = "cpu"
    t0 = time.time()
    P = load_patients(subs, cfg, data, log)
    log(f"{exp}: {len(P)} / {len(subs)} 名患者读入（全部 {n_subs_all}，{time.time() - t0:.0f} s）；设备 {dev}；变体 {a.variants}；"
        f"last_k {last_k}；种子 {a.seed}；tag {a.tag or '-'}")
    groups = p208.patient_groups([p.sub for p in P], min(a.groups, len(P)), 0)
    jobs = all_jobs(P, a.mode, min(a.groups, len(P)))
    if a.mode == "A":                                  # 方式 B 已按患者分片
        jobs = jobs[a.job_index::a.job_count]
    if a.max_jobs:
        jobs = jobs[: a.max_jobs]
    log(f"训练任务 {len(jobs)} 个（第 {a.job_index} / {a.job_count} 份）")
    tc = p208.TrainCfg(epochs=a.epochs, lr_head=a.lr_head, lr_enc=a.lr_enc, train_encoder=True, patience=a.patience,
                       warmup_epochs=a.warmup, accum=a.accum, n_train_segments=a.train_segs, n_test_segments=a.test_segs,
                       seed=a.seed)
    rows, jrows = [], []
    frozen_cache: dict = {}                            # {变体: {患者下标: 按折累加的嵌入}}，同一进程内各训练任务共用
    for kind, x, f in jobs:
        if kind == "A":
            tr, va, te = p208.plans_cross_patient(P, groups, x, f, a.val_frac, 0)
        else:
            tr, va, te = p208.plans_within(P, x, f, a.val_frac, 0)
        if not any(m.any() for _, _, m in te):
            continue
        ys = p208.target_stats(P, tr)
        for v in [s for s in a.variants.split(",") if s]:
            t1 = time.time()
            try:
                if v == "classical":
                    pred = p208.run_classical(P, tr, va, te, tc, ys, dev)
                elif v.endswith("-frozen"):               # 冻结编码器 + 可用折全部段的平均嵌入（P206 读法）+ 同一个头
                    make, D = enc_factory(v[: -len("-frozen")], enc_cfg, models_dir, dev, 0)
                    pred = p208.run_frozen(P, tr, va, te, make, tc, ys, dev, cache=frozen_cache.setdefault(v, {}))
                else:
                    make, D = enc_factory(v, enc_cfg, models_dir, dev, last_k)
                    items = lambda plan: p208.make_items(P, plan, ys)  # noqa: E731
                    pred = p208.run_model(P, items(tr), items(va), items(te), make, D, tc, dev,
                                          log=lambda m: log(f"  [{kind}{x}/f{f} {v}] {m.strip()}"))
                for (pi, r), val in pred.items():
                    u = P[pi].units
                    rows.append(dict(subject=P[pi].sub, unit=int(r), stim_pair=u.stim_pair.iat[r], channel=u.channel.iat[r],
                                     fold=int(u.fold.iat[r]), amp_log=float(u.amp_log.iat[r]), variant=v, pred=val,
                                     job=f"{kind}{x}_f{f}", seed=a.seed))
                jrows.append(dict(job=f"{kind}{x}_f{f}", variant=v, seed=a.seed, n_pred=len(pred),
                                  seconds=round(time.time() - t1, 1), status="ok"))
                log(f"OK  {kind}{x}/f{f}  {v}  预测 {len(pred)}  {time.time() - t1:.0f} s")
            except Exception as e:  # noqa: BLE001
                jrows.append(dict(job=f"{kind}{x}_f{f}", variant=v, seed=a.seed, status="error", error=repr(e)[:300]))
                log(f"FAIL {kind}{x}/f{f} {v}: {e!r}\n{traceback.format_exc()}")
            # 每做完一个（训练任务 × 变体）就落盘：外层 timeout 杀掉进程时，已完成的部分照样回传
            if rows:
                pd.DataFrame(rows).to_parquet(d / f"preds_{a.job_index}.parquet", index=False)
            pd.DataFrame(jrows).to_csv(d / f"jobs_{a.job_index}.tsv", sep="\t", index=False)
    if rows:                                           # 本进程负责的患者上、各变体的题 B Spearman 中位（只作冒烟查看；正式汇总用 p208_summary.py）
        from scipy.stats import spearmanr
        df = pd.DataFrame(rows).dropna(subset=["pred"])
        for v, g in df.groupby("variant"):
            sc = [spearmanr(h.amp_log, h.pred)[0] for _, h in g.groupby("subject") if len(h) >= 5 and h.pred.std() > 0]
            log(f"CHECK variant={v} subjects={len(sc)} median_spearman={np.nanmedian(sc) if sc else float('nan'):.3f} "
                f"pred_sd={g.pred.std():.3f}")
    n_err = sum(1 for j in jrows if j["status"] != "ok")
    log(f"SUMMARY exp={exp} jobs={len(jobs)} trainings_ok={len(jrows) - n_err}/{len(jrows)} err={n_err} "
        f"minutes={(time.time() - t0) / 60:.1f}")
    runs.mark_done(d)


if __name__ == "__main__":
    main()
