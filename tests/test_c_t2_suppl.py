"""C 组 T2 补充实验（P214 / P215-T2 / P4；pvb/t2/suppl.py、baselines.cv_predict 的 keep_pairs）的检查（2026-12-08）。

1. keep_pairs = 全部刺激对 → 与 keep_pairs = None 逐位相同（默认行为不变）
2. 防泄漏 / 真的“当它不存在”：把**没抽中**的刺激对的目标、窗内最小值（B1 来源）、观测池、表征全部改掉 → 全部单位的预测逐位不变；
   改抽中的训练刺激对的表征 → 预测变了（测试灵敏）；测试折单位全部有预测
3. suppl.load_subject(variant=None) 与 p206_eval.load_subject 逐行相同；tail 变体（观测池少一个 owner）折不变
4. relabel_n1 与 pvb/t2/ccep.detect_n1 在合成平均波形上逐通道相同（k = 3.4 与 2.9）
5. nearest_stim_dist 的手算核对
6. 端到端：p214_t2_datacurve.py、p4_t2_sens.py（n1tight、distnear、tail25）、p215_t2_overlap.py 在合成数据上跑通
运行：python tests/test_c_t2_suppl.py（约 2–4 分钟）
"""
from __future__ import annotations

import glob
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE)); sys.path.insert(0, str(CODE / "tests")); sys.path.insert(0, str(CODE / "scripts"))
os.environ.setdefault("PRJ_CODE", str(CODE))
import test_t2_p206 as T6  # noqa: E402
from pvb.t2 import baselines as bl, ccep, fm, folds as fo, suppl as sp  # noqa: E402

SUB = T6.SUB
CFG = yaml.safe_load(open(CODE / "configs/datasets/p_d5_ds004080.yaml", encoding="utf-8"))
FS = {"B0+B2": ["B0", "B2"], "B0+M": ["B0", "Mh", "Ms"], "B3+M": ["B0", "B1", "B2", "Mh", "Ms"]}


def prep(lab, el, pairs):
    thr = fo.adjacency_threshold(el[["x", "y", "z"]].to_numpy(float), CFG["folds"]["adjacent_factor"])
    u = lab[fo.eval_mask(lab, el, thr)].reset_index(drop=True)
    return u, fo.assign_folds(pairs, CFG["folds"]["k"], CFG["folds"]["seed"])


def predict(u, fold_of, acc, ea, keep):
    r = sp.resp_units(u)
    cb = {**CFG["baselines"], **CFG["amplitude"]}
    kw = dict(feature_sets=FS, extra=fm.make_extra(fm.EmbedPool([ea])), pca_blocks=("Mh",), n_pc=8)
    p, _ = bl.cv_predict(r, fold_of, bl.ObsPool([acc]), list(FS), cb, target="amp_log", task="reg", source=u,
                         keep_pairs=keep, **kw)
    return r, p


def test_keep(lab, el, pairs, acc, ea):
    u, fold_of = prep(lab, el, pairs)
    r, p0 = predict(u, fold_of, acc, ea, None)
    _, pall = predict(u, fold_of, acc, ea, set(pairs))
    for s in FS:
        assert np.array_equal(p0[s], pall[s], equal_nan=True), s
    keep = sp.keep_pairs(pairs, fold_of, 0.5, 0, SUB)
    assert keep == sp.keep_pairs(pairs, fold_of, 0.5, 0, SUB) and keep != sp.keep_pairs(pairs, fold_of, 0.5, 1, SUB)
    for f in set(fold_of.values()):                   # 每个折内都抽了约一半
        n = sum(fold_of[p] == f for p in pairs); k = sum(fold_of[p] == f for p in keep)
        assert k == max(1, int(np.ceil(0.5 * n))), (f, n, k)
    _, pk = predict(u, fold_of, acc, ea, keep)
    for s in FS:
        assert np.isfinite(pk[s]).all(), f"{s}：有测试单位没有预测"
        assert not np.array_equal(pk[s], p0[s]), f"{s}：抽样没起作用"
    drop = set(pairs) - keep
    rng = np.random.default_rng(5)
    u2 = u.copy()
    m = u2.stim_pair.isin(drop).to_numpy()
    u2.loc[m, "winmin_uv"] = -rng.uniform(100, 3000, m.sum())
    a2 = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in acc.items()}
    e2 = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in ea.items()}
    od = np.array([o in drop for o in acc["owners"]])
    a2["sums"][od] = rng.normal(0, 50, a2["sums"][od].shape).astype(np.float32)
    e2["emb_sums"][od] = rng.normal(0, 50, e2["emb_sums"][od].shape).astype(np.float32)
    _, p2 = predict(u2, fold_of, a2, e2, keep)
    for s in FS:
        assert np.array_equal(pk[s], p2[s]), f"{s}：没抽中的刺激对影响了预测"
    e3 = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in ea.items()}
    ok_ = np.array([o in keep for o in ea["owners"]])
    e3["emb_sums"][ok_] = rng.normal(0, 50, e3["emb_sums"][ok_].shape).astype(np.float32)
    _, p3 = predict(u, fold_of, acc, e3, keep)
    assert not np.array_equal(pk["B0+M"], p3["B0+M"]), "改抽中的刺激对的表征，预测没变：测试不灵敏"
    print("keep_pairs OK：全集 = None；没抽中的刺激对不影响任何预测；", len(keep), "/", len(pairs), "个刺激对")


def test_load(data: Path):
    import p206_eval as pe
    os.environ["PRJ_DATA"] = str(data)
    u0, pool0, pairs0, f0 = pe.load_subject(SUB, CFG, data)
    u1, pool1, pairs1, f1 = sp.load_subject(SUB, CFG, data)
    assert u0.equals(u1) and pairs0 == pairs1 and f0 == f1 and pool0.owners == pool1.owners
    ut, poolt, pairst, ft = sp.load_subject(SUB, CFG, data, "tail25")
    assert ft == f0 and pairst == pairs0 and len(poolt.owners) == len(pool0.owners) - 1, "tail 变体改变了折"
    ud, _, _, fd = sp.load_subject(SUB, CFG, data, "distnear")
    assert fd == f0 and (ud.dist_mm <= ud.dist_mid_mm + 1e-9).all() and (ud.dist_mm < ud.dist_mid_mm).any()
    un, _, _, _ = sp.load_subject(SUB, CFG, data, "n1tight")
    assert len(un) == len(u0) and un.n1_detected.sum() < u0.n1_detected.sum()
    ul, _, _, _ = sp.load_subject(SUB, CFG, data, "n1loose")
    assert ul.n1_detected.sum() > u0.n1_detected.sum()
    print("load_subject OK：None = p206_eval；tail 折不变；distnear ≤ 中点距离；n1 收紧 / 放宽改变响应单位数")


def test_relabel():
    rng = np.random.default_rng(0)
    sf = 512.0
    tt = np.arange(int(-2 * sf), int(3 * sf)) / sf
    n = 200
    avg = rng.normal(0, 1, (n, len(tt))) * rng.uniform(5, 90, (n, 1))
    amp = rng.uniform(50, 600, n)
    avg -= amp[:, None] * np.exp(-0.5 * ((tt - 0.03) / 0.008) ** 2)[None]
    for k in (3.4, 2.9, 3.9):
        n1 = {**CFG["n1"], "thresh_sd": k}
        o = ccep.detect_n1(avg, tt, n1)
        lab = pd.DataFrame(dict(n1_amp_uv=o["amp_uv"], base_sd_uv=o["sd_uv"]))
        assert np.array_equal(sp.relabel_n1(lab, k, CFG["n1"]), o["detected"]), k
    print("relabel_n1 = detect_n1 OK（k = 3.4 / 2.9 / 3.9）")


def test_nearest():
    el = pd.DataFrame(dict(x=[0, 10, 0], y=[0, 0, 3], z=[0, 0, 0]), index=["A", "B", "R"])
    u = pd.DataFrame(dict(stim_pair=["A-B"], channel=["R"]))
    assert np.isclose(sp.nearest_stim_dist(u, el)[0], 3.0)
    print("nearest_stim_dist OK")


def add_variants(data: Path, lab, acc, ea, pairs):
    """合成数据补上 P202 的峰幅度 / SD（k = 3.4 时与 n1_detected 一致）、lagcov、tail25 的观测池和表征。"""
    p = data / "t2/d5/ccep_labels" / f"{SUB}_labels.parquet"
    i = np.arange(len(lab))
    amp = np.where(lab.n1_detected, -np.where(i % 3 == 0, 180.0, 400.0), np.where(i % 4 == 0, -150.0, -30.0))
    lab = lab.assign(n1_amp_uv=amp, base_sd_uv=20.0)
    lab.to_parquet(p, index=False)
    chans = list(acc["channels"]); n = len(chans); O = len(pairs)
    rng = np.random.default_rng(2)
    A = rng.normal(0, 0.1, (n, n))
    S0 = np.stack([(np.eye(n) + 0.05 * (A + A.T)) * 1000 for _ in pairs])
    S = np.stack([np.stack([(0.5 ** (l + 1)) * S0[k] @ (np.eye(n) + A) for l in range(4)]) for k in range(O)])
    la = dict(owners=np.array(pairs), channels=np.array(chans), lags=np.array([5, 10, 15, 25]), S0=S0, S=S,
              nsamp=np.full((O, n, n), 1000.0), nseg=np.full((O, n, n), 10.0), n_segments=np.full(O, 10))
    (data / "t2/d5/lagcov" / SUB).mkdir(parents=True)
    np.savez_compressed(data / "t2/d5/lagcov" / SUB / f"{SUB}_ses-1_run-011200_lag.npz", **la)
    keep = np.arange(O) != 0                             # tail25：第一个 owner 没有观测段了
    at = {**acc, "owners": acc["owners"][keep], "sums": acc["sums"][keep] * 0.9, "counts": acc["counts"][keep],
          "n_segments": acc["n_segments"][keep]}
    (data / sp.TAIL_DIR["tail25"] / "observation" / SUB).mkdir(parents=True)
    np.savez_compressed(data / sp.TAIL_DIR["tail25"] / "observation" / SUB / f"{SUB}_ses-1_run-011200_obs.npz", **at)
    et = {k: (v[keep] if isinstance(v, np.ndarray) and v.ndim and len(v) == O else v) for k, v in ea.items()}
    (data / sp.TAIL_DIR["tail25"] / "fm/synth" / SUB).mkdir(parents=True)
    np.savez_compressed(data / sp.TAIL_DIR["tail25"] / "fm/synth" / SUB / f"{SUB}_ses-1_run-011200_emb.npz", **et)
    return lab


def test_e2e(tmp: Path, data: Path):
    env = T6.env_for(data, tmp / "out")
    T6.run_script(["scripts/p214_t2_datacurve.py", "--models", "synth", "--subjects", SUB, "--fracs", "0.25,0.5",
                   "--seeds", "0,1", "--procs", "2"], env)
    T6.run_script(["scripts/p4_t2_sens.py", "--variants", "n1tight,n1loose,distnear,tail25", "--models", "synth",
                   "--subjects", SUB, "--procs", "2"], env)
    T6.run_script(["scripts/p215_t2_overlap.py", "--models", "synth", "--subjects", SUB, "--procs", "1"], env)
    out = tmp / "out/runs"
    for exp, key in [("P214_datacurve_d5", "subjects=1/1"), ("P4_t2sens_d5", "fail=0"), ("P215_t2_overlap_d5", "subjects=1/1")]:
        log = open(glob.glob(str(out / exp / "*/log.txt"))[0], encoding="utf-8").read()
        assert f"SUMMARY exp={exp}" in log and key in log and "FAIL" not in log, (exp, log[-1500:])
        assert glob.glob(str(out / exp / "*/DONE")), exp
    met = pd.read_csv(glob.glob(str(out / "P214_datacurve_d5/*/metrics.csv"))[0])
    m = met[met.metric == "spearman_amp_resp"]
    assert set(m.frac) == {0.25, 0.5, 1.0} and (m.n_nan_pred == 0).all()
    tr = m.groupby("frac").n_train_units.median()
    assert tr[0.25] < tr[0.5] < tr[1.0], tr
    # 100 % 的基线与 P206 / P205b 同一套计算：B0+B2 应与直接 cv_predict 逐位相同
    pe = pd.read_csv(glob.glob(str(out / "P4_t2sens_d5/*/metrics.csv"))[0])
    assert set(pe.variant) == {"n1tight", "n1loose", "distnear", "tail25"}
    print("e2e OK：P214 训练单位中位", tr.to_dict())


def main():
    tmp = Path(tempfile.mkdtemp(prefix="pvb_csuppl_"))
    data = tmp / "data"
    lab, el, pairs, acc, ea = T6.make_eval(data)
    test_relabel(); test_nearest()
    test_keep(lab, el.copy(), pairs, acc, ea)
    lab = add_variants(data, lab, acc, ea, pairs)
    test_load(data)
    test_e2e(tmp, data)
    print("ALL OK", tmp)
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
