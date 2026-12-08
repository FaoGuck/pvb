"""P120 层与池化内层选择（pvb/probing/select.py）。
1. 固定选择：每个候选的 metric_cand 与对它单独调用 cv.nested_lobo 完全相同（回归、分类 + 打平规则）
2. 只有一个候选时，选择后的结果 = cv.nested_lobo
3. 一个候选含信号、其余是噪声时，真实目标列几乎每折都选中含信号的候选，选择后的指标接近该候选的固定结果
4. 每一列各自选：置换列的选择计数之和 = 置换列数
运行：python tests/test_p120_select.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pvb.probing import cv  # noqa: E402
from pvb.probing.select import nested_lobo_select  # noqa: E402

CFG = {"ridge": {"alphas": {"logspace": [-2, 6, 9]}, "inner_metric": "mse"},
       "logistic": {"lambdas": {"logspace": [-1, 4, 6]}, "newton_iters": 25, "inner_metric": "auc", "tie_tol": 1e-4}}
DEV = torch.device("cpu")


def data(seed=0, n=120, nb=5, K=4, p=12, P=15):
    rng = np.random.default_rng(seed)
    blocks = np.repeat(np.arange(nb), n // nb)
    Xs = [rng.normal(size=(n, p)) for _ in range(K)]
    y = Xs[2][:, 0] * 1.0 + rng.normal(size=n)                 # 只有候选 2 含信号
    perm = cv.permutation_index(blocks, P, rng)
    return Xs, blocks, y, perm


def test_fixed_equals_nested_lobo():
    Xs, blocks, y, perm = data()
    for task, yy in (("regression", y), ("classification", cv.block_median_split(y, blocks))):
        Y = cv.with_permutations(yy, perm)
        r = nested_lobo_select(Xs, Y, blocks, task, CFG, DEV)
        for k, X in enumerate(Xs):
            ref = cv.nested_lobo(X, Y, blocks, task, CFG, None, DEV)
            assert np.allclose(r["metric_cand"][k], ref["metric"], atol=1e-6), (task, k)
            assert np.allclose(r["pred_cand0"][k], ref["pred"][:, 0], atol=1e-5), (task, k)
        one = nested_lobo_select(Xs[1:2], Y, blocks, task, CFG, DEV)
        ref = cv.nested_lobo(Xs[1], Y, blocks, task, CFG, None, DEV)
        assert np.allclose(one["metric"], ref["metric"], atol=1e-6), task
        assert np.allclose(one["pred"], ref["pred"], atol=1e-5), task


def test_selects_signal():
    Xs, blocks, y, perm = data(seed=1)
    Y = cv.with_permutations(y, perm)
    r = nested_lobo_select(Xs, Y, blocks, "regression", CFG, DEV)
    assert all(v == 2 for v in r["chosen"].values()), r["chosen"]
    assert abs(r["metric"][0] - r["metric_cand"][2][0]) < 0.02
    assert r["metric"][0] > 0.4 and np.mean(r["metric"][1:]) < 0.15
    for v in r["chosen_perm"].values():
        assert v.sum() == Y.shape[1] - 1


def test_per_column_selection():
    """第 c 列的选择后预测必须等于它选中候选的固定预测（逐折）：用真实目标列核对。"""
    Xs, blocks, y, perm = data(seed=2)
    Y = cv.with_permutations(y, perm)
    r = nested_lobo_select(Xs, Y, blocks, "regression", CFG, DEV)
    for b, k in r["chosen"].items():
        m = blocks == b
        assert np.allclose(r["pred"][m, 0], r["pred_cand0"][k][m], atol=1e-6)


if __name__ == "__main__":
    test_fixed_equals_nested_lobo()
    test_selects_signal()
    test_per_column_selection()
    print("test_p120_select OK")
