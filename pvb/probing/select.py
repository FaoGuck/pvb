"""P120（docs/15 第 7 节，2026-12-08 锁定）：层与池化由训练折内的留一 block 交叉验证选择。

nested_lobo_select(Xs, Y, blocks, task, cfg, dev)
    Xs：K 个候选表征（同一批试验、行顺序相同；例如某模型某窗口的 全部层 × {meanpool, c4}）
    做法 = cv.nested_lobo 把“正则强度”的网格扩成“候选 × 正则强度”：
      外层留一 block；在外层训练集上做内层留一 block，对每个候选各自按 cv.nested_lobo 的规则选正则强度
      （回归：内层 MSE 的 argmax；分类：内层 AUC，配置了 tie_tol 时用打平规则取最大的 λ），
      该候选的内层分数 = 它所选正则强度下的内层分数；再在候选之间取内层分数最大的一个（完全相等时取顺序靠前的）。
      选定的候选 + 正则强度在整个外层训练集上重拟合，预测外层测试 block
    每一列（真实目标与每个置换目标）**各自独立**选候选和正则强度，所以置换零分布包含“选层 / 池化”带来的乐观偏差
    （与 cv.nested_lobo 对正则强度的处理一致）。
    顺带得到每个候选单独（固定选择）的结果：与对该候选单独调用 cv.nested_lobo 完全相同（tests/test_p120_select.py 核对）。
返回 {'pred': n × C（选择后的外层测试预测）, 'metric': C, 'metric_cand': K × C（固定选择）,
      'pred_cand0': K × n（固定选择、真实目标列的预测）, 'chosen': {外层 block: 真实目标列选中的候选下标},
      'chosen_perm': {外层 block: 置换列选中候选的计数（长 K）}}
"""
from __future__ import annotations

import numpy as np
import torch

from . import cv


def _fitter(task: str, cfg: dict, dt, dev):
    if task == "regression":
        hp = torch.as_tensor(cv.grid(cfg["ridge"]["alphas"]), dtype=dt, device=dev)
        return hp, (lambda a, b, c: cv.ridge_all(a, b, c, hp)), cfg["ridge"].get("inner_metric", "mse"), None
    hp = torch.as_tensor(cv.grid(cfg["logistic"]["lambdas"]), dtype=dt, device=dev)
    iters = int(cfg["logistic"].get("newton_iters", 25))
    tol = float(cfg["logistic"].get("tol", 1e-6))
    solver = cfg["logistic"].get("solver", "newton_cg")
    if solver == "newton_cg":
        fit = lambda a, b, c: cv.logistic_all(a, b, c, hp, iters, tol)  # noqa: E731
    elif solver == "newton":
        fit = lambda a, b, c: cv.logistic_all_newton(a, b, c, hp, iters, tol)  # noqa: E731
    else:
        raise ValueError(solver)
    return hp, fit, cfg["logistic"].get("inner_metric", "auc"), cfg["logistic"].get("tie_tol")


def nested_lobo_select(Xs: list[np.ndarray], Y: np.ndarray, blocks: np.ndarray, task: str, cfg: dict,
                       dev: torch.device, pca: int | None = None) -> dict:
    dt = torch.float32
    K = len(Xs)
    n, C = Y.shape
    assert all(len(X) == n for X in Xs)
    hp, fit, inner_metric, tie_tol = _fitter(task, cfg, dt, dev)
    Yt_ = torch.as_tensor(Y, dtype=dt, device=dev)
    cols = torch.arange(C, device=dev)
    pred_c = torch.empty(K, n, C, dtype=dt, device=dev)         # 每个候选（固定选择）的外层测试预测
    pred = torch.empty(n, C, dtype=dt, device=dev)
    chosen, chosen_perm = {}, {}
    for b_out in np.unique(blocks):
        te = np.where(blocks == b_out)[0]
        tr = np.where(blocks != b_out)[0]
        btr = blocks[tr]
        Ytr = Yt_[tr]
        S = torch.empty(K, C, dtype=dt, device=dev)               # 每个候选在所选正则强度下的内层分数
        for k, X in enumerate(Xs):
            Xt_ = torch.as_tensor(X, dtype=dt, device=dev)
            inner_pred = torch.empty(len(hp), len(tr), C, dtype=dt, device=dev)
            for b_in in np.unique(btr):
                vi = np.where(btr == b_in)[0]
                ti = np.where(btr != b_in)[0]
                Ztr, Zva = cv.standardize(Xt_[tr[ti]], Xt_[tr[vi]], pca)
                inner_pred[:, vi, :] = fit(Ztr, Yt_[tr[ti]], Zva)
            if inner_metric == "mse":
                score = -((inner_pred - Ytr[None]) ** 2).mean(1)  # A × C，越大越好
            elif inner_metric == "auc":
                score = cv.auc_cols(inner_pred, Ytr)
            else:
                raise ValueError(inner_metric)
            if task != "regression" and tie_tol is not None:
                best = cv.select_tie_largest(score, hp, tie_tol)
            else:
                best = torch.argmax(score, 0)
            S[k] = score[best, cols]
            Ztr, Zte = cv.standardize(Xt_[tr], Xt_[te], pca)
            pred_c[k][te] = fit(Ztr, Ytr, Zte)[best, :, cols].T
            del inner_pred
        sel = torch.argmax(S, 0)                                  # C：每列选中的候选
        pred[te] = pred_c[:, te, :].permute(1, 0, 2)[:, sel, cols]   # n_te × C：第 c 列取候选 sel[c] 的预测
        chosen[int(b_out)] = int(sel[0])
        chosen_perm[int(b_out)] = torch.bincount(sel[1:], minlength=K).cpu().numpy()
    mfun = cv.spearman_cols if task == "regression" else cv.auc_cols
    return {"pred": pred.cpu().numpy(), "metric": mfun(pred, Yt_).cpu().numpy(),
            "metric_cand": torch.stack([mfun(pred_c[k], Yt_) for k in range(K)]).cpu().numpy(),
            "pred_cand0": pred_c[:, :, 0].cpu().numpy(), "chosen": chosen, "chosen_perm": chosen_perm}
