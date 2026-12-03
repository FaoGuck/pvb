"""P210（pvb/t2/structure.py、scripts/p210_structure.py）的防泄漏检查（2026-12-03）。python tests/test_p210.py
用本地已有的闸门患者 UMCU03 的标签与电极表（data/t2/d5/），不需要原始数据。
  1. S2：把测试折 f 的单位的响应（N1 有无、窗内最小值）换掉 → 测试折单位的 S2 特征逐位不变
  2. S3：把测试患者自己的全部响应换掉 → S3 逐位不变（只用其他患者）
  3. 端到端：cv_predict 的 B3+S，把测试折的目标与响应换掉 → 测试折预测逐位不变；换训练折 → 测试折预测改变（测试灵敏）
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import yaml

CODE = Path(__file__).resolve().parents[1]
os.environ.setdefault("PRJ_CODE", str(CODE))
os.environ.setdefault("PRJ_DATA", str(CODE.parent / "data"))
sys.path.insert(0, str(CODE)); sys.path.insert(0, str(CODE / "scripts"))
import p206_eval as pe  # noqa: E402
import p210_structure as P  # noqa: E402
from pvb.t2 import baselines as bl, structure as st  # noqa: E402

SUB, OTHERS = "sub-ccepAgeUMCU03", ["sub-ccepAgeUMCU01", "sub-ccepAgeUMCU02"]


def scramble(df, mask, seed):
    rng = np.random.default_rng(seed)
    d = df.copy()
    d.loc[mask, "winmin_uv"] = rng.uniform(-2000, 0, int(mask.sum()))
    d.loc[mask, "n1_detected"] = rng.integers(0, 2, int(mask.sum())).astype(bool)
    return d


def test_all():
    cfg = yaml.safe_load(open(CODE / "configs/datasets/p_d5_ds004080.yaml", encoding="utf-8"))
    data = Path(os.environ["PRJ_DATA"])
    u, pool, pairs, fold_of = pe.load_subject(SUB, cfg, data)
    _, xyz = P.eval_units(SUB, cfg, data)
    oth = {}
    for s in OTHERS:
        uo, xo = P.eval_units(s, cfg, data)
        oth[s] = st.ResponseMap(uo, xo, zscore=True)
    f = 0
    fold = u.stim_pair.map(fold_of).to_numpy()
    allowed = {p for p, g in fold_of.items() if g != f}
    te = u[fold == f]

    b0 = st.StructurePrior(u, xyz, oth).blocks(te, allowed)
    b1 = st.StructurePrior(scramble(u, fold == f, 1), xyz, oth).blocks(te, allowed)
    assert np.array_equal(b0["S2"], b1["S2"], equal_nan=True)
    b2 = st.StructurePrior(scramble(u, fold == 1, 2), xyz, oth).blocks(te, allowed)
    assert not np.array_equal(b0["S2"], b2["S2"], equal_nan=True)
    print(f"  1 ✓ S2：测试折响应换掉 → 逐位不变；训练折换掉 → 改变（{b0['S2'].shape}）")

    b3 = st.StructurePrior(scramble(u, np.ones(len(u), bool), 3), xyz, oth).blocks(te, allowed)
    assert np.array_equal(b0["S3"], b3["S3"], equal_nan=True) and np.isfinite(b0["S3"]).any()
    print(f"  2 ✓ S3：测试患者自己的响应全部换掉 → 逐位不变（{b0['S3'].shape}）")

    cb = {**cfg["baselines"], **cfg["amplitude"]}

    def preds(uu):
        uu = uu.assign(unit=np.arange(len(uu)))
        r = uu[uu.n1_detected.astype(bool)].reset_index(drop=True)
        r = r.assign(amp_log=pe.amp_target(r.winmin_uv))
        sp = st.StructurePrior(uu, xyz, oth)
        pr, _ = bl.cv_predict(r, fold_of, pool, ["B3+S"], cb, target="amp_log", task="reg", source=uu,
                              feature_sets=P.FS, extra=lambda a, al: sp.blocks(a, al))
        return r, pr["B3+S"]

    r0, p0 = preds(u)
    keep = (fold == f) & ~u.n1_detected.astype(bool).to_numpy()      # 只改测试折里“无 N1”的单位：评估单位集合不变
    u1 = u.copy(); u1.loc[keep, "winmin_uv"] = np.random.default_rng(4).uniform(-2000, 0, int(keep.sum()))
    r1, p1 = preds(u1)
    t0 = r0.stim_pair.map(fold_of).to_numpy() == f
    assert len(r0) == len(r1) and np.array_equal(p0[t0], p1[t0])
    keep2 = (fold == 1) & ~u.n1_detected.astype(bool).to_numpy()
    u2 = u.copy(); u2.loc[keep2, "winmin_uv"] = np.random.default_rng(5).uniform(-2000, 0, int(keep2.sum()))
    _, p2 = preds(u2)
    assert not np.array_equal(p0[t0], p2[t0])
    print(f"  3 ✓ 端到端 B3+S：测试折的响应换掉 → 测试折 {int(t0.sum())} 个预测逐位不变；训练折换掉 → 改变")


if __name__ == "__main__":
    test_all()
    print("OK")
