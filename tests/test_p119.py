"""P119 / P119b / P123 新代码的检查（2026-12-08）。python tests/test_p119.py
1. cv_frac.nested_lobo_frac：掩码全为 True（frac = 1）时与 cv.nested_lobo 逐位相同（回归 + 分类、含置换列）
2. frac_masks：只在训练 block 上抽；每个 block 抽 round(frac × n_b)（≥ min_per_block）；同一种子结果相同、不同种子不同
3. 训练折抽样后测试折预测仍覆盖全部试验，指标有限
4. p119_probe 的新历史特征只用过去：把试验 t 及之后的 MEP 改掉，t 的 causal_mean / causal_roll / raw / raw_roll 不变
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CODE = Path(__file__).resolve().parents[1]
os.environ.setdefault("PRJ_CODE", str(CODE))
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(CODE / "scripts"))
from pvb.probing import cv, cv_frac  # noqa: E402

CFG = {"ridge": {"alphas": {"logspace": [-2, 6, 9]}, "inner_metric": "mse"},
       "logistic": {"lambdas": {"logspace": [-1, 4, 6]}, "newton_iters": 25, "inner_metric": "auc", "tie_tol": 1e-4}}


def data(seed=0, n_b=5, per=40, p=12):
    rng = np.random.default_rng(seed)
    blocks = np.repeat(np.arange(n_b), per)
    X = rng.normal(size=(len(blocks), p))
    y = X[:, 0] * 0.5 + rng.normal(size=len(blocks))
    perm = cv.permutation_index(blocks, 7, rng)
    return X, y, blocks, perm


def t1():
    X, y, b, perm = data()
    dev = cv.device()
    for task, yy in (("regression", y), ("classification", cv.block_median_split(y, b))):
        Y = cv.with_permutations(yy, perm)
        a = cv.nested_lobo(X, Y, b, task, CFG, None, dev)
        m = cv_frac.frac_masks(b, 1.0, [0, 1, 0, 100])
        c = cv_frac.nested_lobo_frac(X, Y, b, task, CFG, None, dev, None, m)
        d = cv_frac.nested_lobo_frac(X, Y, b, task, CFG, None, dev, None, None)
        assert np.array_equal(a["pred"], c["pred"]) and np.array_equal(a["metric"], c["metric"]), task
        assert np.array_equal(a["pred"], d["pred"]), task
    print("1 OK")


def t2():
    _, _, b, _ = data(per=40)
    m = cv_frac.frac_masks(b, 0.25, [0, 1, 0, 25], min_per_block=5)
    for bo, k in m.items():
        assert not k[b == bo].any()
        for bb in np.unique(b):
            if bb != bo:
                assert k[b == bb].sum() == 10, (bo, bb, k[b == bb].sum())
    m2 = cv_frac.frac_masks(b, 0.25, [0, 1, 0, 25], min_per_block=5)
    m3 = cv_frac.frac_masks(b, 0.25, [0, 1, 1, 25], min_per_block=5)
    assert all(np.array_equal(m[k], m2[k]) for k in m) and any(not np.array_equal(m[k], m3[k]) for k in m)
    m4 = cv_frac.frac_masks(b, 0.1, [0, 1, 0, 10], min_per_block=10)
    assert all(m4[0][b == bb].sum() == 10 for bb in range(1, 5))
    print("2 OK")


def t3():
    X, y, b, perm = data()
    Y = cv.with_permutations(y, perm)
    m = cv_frac.frac_masks(b, 0.5, [0, 1, 2, 50])
    r = cv_frac.nested_lobo_frac(X, Y, b, "regression", CFG, None, cv.device(), None, m)
    assert r["pred"].shape == Y.shape and np.isfinite(r["pred"]).all() and np.isfinite(r["metric"]).all()
    print("3 OK", round(float(r["metric"][0]), 3))


def t4():
    import tempfile

    import p119_probe as P
    import s08_probe as s08

    rng = np.random.default_rng(3)
    n = 60
    q = pd.DataFrame({"aligned_idx": np.arange(n), "block": np.repeat([1, 2, 3], 20), "keep_W3": True,
                      "mep_resid": rng.normal(size=n), "emg_valid": True, "mep_raw_uv": np.exp(rng.normal(5, 1, n))})
    t = 30
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        (d / "interim" / "d1" / "qc").mkdir(parents=True)
        s08._DSET = "d1"
        base = q[["aligned_idx", "block"]]
        out = {}
        for tag, qq in (("a", q), ("b", q.assign(mep_raw_uv=np.where(q["aligned_idx"] >= t, 1.0, q["mep_raw_uv"])))):
            qq.to_parquet(d / "interim" / "d1" / "qc" / "sub-1_qc.parquet")
            out[tag] = {k: P.history_X(d, "1", base, h, {}) for k, h in {
                "cm": {"kind": "causal_mean", "lags": [1, 2, 3]}, "cr": {"kind": "causal_roll", "roll": 10},
                "raw": {"kind": "raw", "lags": [1]}, "rr": {"kind": "raw_roll", "roll": 10},
                "multi": {"type": "history_multi", "parts": [{"kind": "causal", "lags": [1]}, {"kind": "causal_roll"}]}}.items()}
        for k in out["a"]:
            assert np.allclose(out["a"][k][: t + 1], out["b"][k][: t + 1]), k     # t 的特征只用 < t 的 MEP
            assert not np.allclose(out["a"][k], out["b"][k]), k
        assert out["a"]["multi"].shape[1] == 2
    print("4 OK")


if __name__ == "__main__":
    t1(); t2(); t3(); t4()
    print("全部通过")
