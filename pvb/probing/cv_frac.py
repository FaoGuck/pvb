"""P119b（docs/15 第 7 节，2026-12-08 锁定）：训练折只用一部分试验的嵌套留一 block 交叉验证。新文件，cv.py 不改。

nested_lobo_frac 与 cv.nested_lobo 逐行相同，只多一步：每个外层折的训练集先按 train_keep[b_out]（长度 n 的布尔掩码）
筛一遍，内层留一 block 选正则、重拟合都只用筛剩的试验；**测试折不变**（全部试验）。
train_keep=None 或掩码全为 True 时结果与 cv.nested_lobo 逐位相同（tests/test_p119.py 检查）。

frac_masks：按 block 分层抽样——每个外层折、训练集里的每个 block 各自随机保留 round(frac × n_b) 个试验（至少 min_per_block 个）；
同一被试、同一 (frac, 抽样种子) 下所有预测器、所有置换列共用同一组掩码（可配对）。
"""
from __future__ import annotations

import numpy as np
import torch

from pvb.probing.cv import auc_cols, grid, logistic_all, logistic_all_newton, ridge_all, select_tie_largest, \
    spearman_cols, standardize


def frac_masks(blocks: np.ndarray, frac: float, seed_parts: list[int], min_per_block: int = 10) -> dict:
    """{b_out: 长度 n 的布尔掩码}（只在训练 block 上有 True）。frac ≥ 1 → 训练 block 全部 True。"""
    n = len(blocks)
    ub = np.unique(blocks)
    out = {}
    for i_out, b_out in enumerate(ub):
        keep = np.zeros(n, bool)
        rng = np.random.default_rng([*seed_parts, i_out])           # 种子 = (实验种子, 被试号, 抽样种子, 百分比, 外层折序号)
        for b in ub:
            if b == b_out:
                continue
            ids = np.where(blocks == b)[0]
            if frac >= 1:
                keep[ids] = True
                continue
            k = min(len(ids), max(min_per_block, int(round(frac * len(ids)))))
            keep[rng.choice(ids, k, replace=False)] = True
        out[b_out] = keep
    return out


def nested_lobo_frac(X: np.ndarray, Y: np.ndarray, blocks: np.ndarray, task: str, cfg: dict,
                     pca: int | None, dev: torch.device, boost_cols=None, train_keep: dict | None = None) -> dict:
    dt = torch.float32
    Xt_ = torch.as_tensor(X, dtype=dt, device=dev)
    Yt_ = torch.as_tensor(Y, dtype=dt, device=dev)
    if task == "regression":
        hp = torch.as_tensor(grid(cfg["ridge"]["alphas"]), dtype=dt, device=dev)
        fit = lambda a, b, c: ridge_all(a, b, c, hp)  # noqa: E731
        inner_metric = cfg["ridge"].get("inner_metric", "mse")
        tie_tol = None
    else:
        hp = torch.as_tensor(grid(cfg["logistic"]["lambdas"]), dtype=dt, device=dev)
        iters = int(cfg["logistic"].get("newton_iters", 25))
        tol = float(cfg["logistic"].get("tol", 1e-6))
        solver = cfg["logistic"].get("solver", "newton_cg")
        if solver == "newton_cg":
            fit = lambda a, b, c: logistic_all(a, b, c, hp, iters, tol)  # noqa: E731
        elif solver == "newton":
            fit = lambda a, b, c: logistic_all_newton(a, b, c, hp, iters, tol)  # noqa: E731
        else:
            raise ValueError(solver)
        inner_metric = cfg["logistic"].get("inner_metric", "auc")
        tie_tol = cfg["logistic"].get("tie_tol")

    n, C = Y.shape
    pred = torch.empty(n, C, dtype=dt, device=dev)
    chosen = {}
    for b_out in np.unique(blocks):
        te = np.where(blocks == b_out)[0]
        tr = np.where(blocks != b_out)[0]
        if train_keep is not None:
            tr = tr[train_keep[b_out][tr]]                          # ← 唯一的不同：训练集只留抽中的试验
        inner_pred = torch.empty(len(hp), len(tr), C, dtype=dt, device=dev)
        btr = blocks[tr]
        for b_in in np.unique(btr):
            vi = np.where(btr == b_in)[0]
            ti = np.where(btr != b_in)[0]
            Ztr, Zva = standardize(Xt_[tr[ti]], Xt_[tr[vi]], pca, boost_cols)
            inner_pred[:, vi, :] = fit(Ztr, Yt_[tr[ti]], Zva)
        Ytr = Yt_[tr]
        if inner_metric == "mse":
            score = -((inner_pred - Ytr[None]) ** 2).mean(1)
        elif inner_metric == "auc":
            score = auc_cols(inner_pred, Ytr)
        else:
            raise ValueError(inner_metric)
        if task != "regression" and tie_tol is not None:
            best = select_tie_largest(score, hp, tie_tol)
        else:
            best = torch.argmax(score, 0)
        Ztr, Zte = standardize(Xt_[tr], Xt_[te], pca, boost_cols)
        outer_all = fit(Ztr, Ytr, Zte)
        pred[te] = outer_all[best, :, torch.arange(C, device=dev)].T
        chosen[int(b_out)] = float(hp[best[0]])
    metric = spearman_cols(pred, Yt_) if task == "regression" else auc_cols(pred, Yt_)
    return {"pred": pred.cpu().numpy(), "metric": metric.cpu().numpy(), "chosen": chosen}
