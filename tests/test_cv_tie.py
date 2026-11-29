"""分类内层选 λ 的打平规则（00 第 14 节 2026-11-29 P112 ⑦）。
1. select_tie_largest：容差内取最大的 λ；容差外仍取最好的
2. nested_lobo：不设 tie_tol 时与原来的 argmax 逐位相同（P101 回归不受影响）；设了以后能跑、预测有限
3. 打平规则能消除 1e-5 级扰动引起的翻转：两个 λ 的内层 AUC 只差 1e-5 时，扰动前后选中的 λ 相同
运行：python tests/test_cv_tie.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pvb.probing import cv  # noqa: E402


def test_select():
    hp = torch.tensor([0.1, 1.0, 10.0, 100.0])
    s = torch.tensor([[0.60, 0.50], [0.70, 0.52], [0.69995, 0.80], [0.65, 0.79]])   # A × C
    b = cv.select_tie_largest(s, hp, 1e-4)
    assert b.tolist() == [2, 2], b                    # 列 0：0.70 与 0.69995 打平 → 取较大的 λ（10）；列 1：0.80 明显最好
    assert torch.argmax(s, 0).tolist() == [1, 2]
    s2 = s.clone(); s2[2, 0] = 0.70001                # 1e-5 级扰动：argmax 翻到 λ = 10，打平规则不变
    assert torch.argmax(s2, 0).tolist()[0] == 2 and cv.select_tie_largest(s2, hp, 1e-4).tolist()[0] == 2
    s3 = s.clone(); s3[2, 0] = 0.69990                # 再扰动：argmax 回到 λ = 1，打平规则仍是 10
    assert torch.argmax(s3, 0).tolist()[0] == 1 and cv.select_tie_largest(s3, hp, 1e-4).tolist()[0] == 2


def test_nested_lobo():
    rng = np.random.default_rng(0)
    n, p = 240, 6
    X = rng.normal(size=(n, p)).astype(np.float32)
    y = (X[:, 0] + rng.normal(0, 1.5, n) > 0).astype(np.float32)
    Y = np.stack([y, rng.permutation(y), rng.permutation(y)], axis=1)
    blocks = np.repeat(np.arange(6), n // 6)
    base = {"logistic": {"lambdas": [0.01, 0.1, 1.0, 10.0, 100.0], "newton_iters": 25, "solver": "newton_cg"}}
    dev = torch.device("cpu")
    r0 = cv.nested_lobo(X, Y, blocks, "classification", base, None, dev)
    r_none = cv.nested_lobo(X, Y, blocks, "classification", {"logistic": {**base["logistic"], "tie_tol": None}}, None, dev)
    assert np.array_equal(r0["pred"], r_none["pred"]) and r0["chosen"] == r_none["chosen"]
    r1 = cv.nested_lobo(X, Y, blocks, "classification", {"logistic": {**base["logistic"], "tie_tol": 1e-4}}, None, dev)
    assert np.isfinite(r1["pred"]).all() and r1["metric"][0] > 0.6
    # 选中的 λ 只可能 ≥ 原来的（容差内取最大）
    assert all(r1["chosen"][k] >= r0["chosen"][k] for k in r0["chosen"])
    print("  chosen argmax", r0["chosen"], " tie", r1["chosen"], " AUC", round(float(r0["metric"][0]), 4), round(float(r1["metric"][0]), 4))


if __name__ == "__main__":
    for f in [test_select, test_nested_lobo]:
        f(); print("OK", f.__name__)
