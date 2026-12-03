"""P208（pvb/t2/p208.py）的模拟测试（2026-12-02）。python tests/test_p208.py（CPU，约 1–2 分钟）

合成 3 名患者：30 个电极、15 个互不共用电极的刺激对（每折 3 对）；每个电极有一个潜在“组”（两种节律之一），
log 幅度 = −距离 / 30 + 0.8 ×（记录电极与刺激电极同组）+ 噪声 → 只有看信号节律才能吃到“同组”这部分。
  1. 跨患者方式 A（3 组、每组 1 人）跑通：测试折每个单位都有预测
  2. 防泄漏：把测试患者 fold f 的 owner 段换成噪声、把 fold f 单位的目标打乱 → fold f 的预测逐位不变
  3. 灵敏：把测试患者另一折（训练折）的 owner 段换成噪声 → 预测改变
  4. 同一预测头接经典特征（这里没有观测池，只有 B0、B1）跑通
  5. 患者内方式 B 跑通
  6. （12-03 gate-2 后）zero 变体（嵌入全 0）：预测几乎只由距离决定（与 −距离 的 Spearman > 0.9）——
     原来距离与 4D 维嵌入一起过 LayerNorm 时，模型一侧连距离都学不到
  7. 预热（先线性探测）的几轮里编码器参数不变；预热之后才变
  8. （gate-3 后）TwoBranchHead 初始化时与 x 无关（g 的最后一层为 0）：x 换成随机数，输出逐位不变；B0 变了输出才变
  9. （gate-4 后）frozen 变体（冻结编码器、可用折全部段的平均嵌入）：测试折每个单位都有预测；
     测试折 owner 的段换成噪声 + 测试折目标打乱 → 预测逐位不变（防泄漏）；训练折的段换成噪声 → 预测改变（灵敏）
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
from pvb.t2 import folds as fo, p208  # noqa: E402

SF, NT, NCH = 512.0, 1531, 30


def make_patient(k: int) -> p208.Patient:
    rng = np.random.default_rng(100 + k)
    chans = [f"E{i:02d}" for i in range(1, NCH + 1)]
    xyz = np.c_[np.arange(NCH) % 6 * 10.0, np.arange(NCH) // 6 * 10.0, np.zeros(NCH)] + rng.normal(0, 1, (NCH, 3))
    grp = rng.integers(0, 2, NCH)
    pairs = [f"{chans[2 * i]}-{chans[2 * i + 1]}" for i in range(NCH // 2)]
    fold_of = fo.assign_folds(pairs, 5, 0)
    rows = []
    for p in pairs:
        a, b = (chans.index(e) for e in p.split("-"))
        for r in range(NCH):
            if r in (a, b):
                continue
            d = float(np.linalg.norm(xyz[r] - 0.5 * (xyz[a] + xyz[b])))
            same = float(grp[r] == grp[a])
            rows.append(dict(stim_pair=p, channel=chans[r], dist_mm=d, amp_log=-d / 30 + 0.8 * same + rng.normal(0, 0.2),
                             n1_detected=True, fold=fold_of[p]))
    u = pd.DataFrame(rows)
    u["winmin_uv"] = -np.exp(u.amp_log)                  # B1 要用（与 P205b 的目标 log(−winmin) 一致）
    t = np.arange(NT) / SF
    X, V, O = [], [], []
    for p in pairs:
        for _ in range(3):
            ph = rng.uniform(0, 2 * np.pi, NCH)
            f = np.where(grp == 0, 8.0, 30.0)
            x = 50 * np.sin(2 * np.pi * f[:, None] * t[None] + ph[:, None]) + rng.normal(0, 10, (NCH, NT))
            v = np.ones(NCH, bool)
            for e in p.split("-"):
                v[chans.index(e)] = False                 # owner 的刺激电极在自己的段里不可用（与 segment_valid 相同）
            x[~v] = 0
            X.append(x.astype(np.float16)); V.append(v); O.append(p)
    return p208.Patient(sub=f"sub-SIM{k}", units=u, source=u, fold_of=fold_of, pool=None, channels=chans,
                        seg_x=np.stack(X), seg_valid=np.stack(V), seg_owner=np.array(O), xyz=xyz)


CFG = p208.TrainCfg(epochs=3, lr_head=3e-3, lr_enc=1e-3, patience=3, n_test_segments=2, seed=0, warmup_epochs=1, accum=2)


def run_A(P, G=0, f=0):
    tt = p208.build_torch()
    tt["torch"].use_deterministic_algorithms(True)
    groups = {p.sub: i for i, p in enumerate(P)}
    tr, va, te = p208.plans_cross_patient(P, groups, G, f, 0.2, 0)
    ys = p208.target_stats(P, tr)
    items = lambda plan: p208.make_items(P, plan, ys)  # noqa: E731
    return p208.run_model(P, items(tr), items(va), items(te), lambda: tt["TinyEncoder"](16), 16, CFG, "cpu", log=lambda *_: None), te


def test_all():
    P = [make_patient(k) for k in range(3)]
    pred, te = run_A(P)
    n_te = int(te[0][2].sum())
    got = [k for k in pred if k[0] == 0]
    assert len(got) == n_te and np.isfinite([pred[k] for k in got]).all(), (len(got), n_te)
    print(f"  1 ✓ 方式 A：测试折 {n_te} 个单位都有预测")

    Q = copy.deepcopy(P)
    q = Q[0]
    f0 = q.seg_fold == 0
    q.seg_x[f0] = np.random.default_rng(9).normal(0, 300, q.seg_x[f0].shape).astype(np.float16)
    m = (q.units.fold == 0).to_numpy()
    q.units.loc[m, "amp_log"] = np.random.default_rng(8).permutation(q.units.loc[m, "amp_log"].to_numpy())
    pred2, _ = run_A(Q)
    assert all(pred[k] == pred2[k] for k in got), "测试折的预测变了（泄漏）"
    print("  2 ✓ 测试折 owner 的段换成噪声、测试折目标打乱 → 测试折预测逐位不变")

    R = copy.deepcopy(P)
    r = R[0]
    f1 = r.seg_fold == 1
    r.seg_x[f1] = np.random.default_rng(7).normal(0, 300, r.seg_x[f1].shape).astype(np.float16)
    pred3, _ = run_A(R)
    assert any(pred[k] != pred3[k] for k in got), "训练折的段改了预测却没变（测试不灵敏）"
    print("  3 ✓ 训练折 owner 的段换成噪声 → 预测改变")

    groups = {p.sub: i for i, p in enumerate(P)}
    tr, va, te = p208.plans_cross_patient(P, groups, 0, 0, 0.2, 0)
    pc = p208.run_classical(P, tr, va, te, CFG, p208.target_stats(P, tr), "cpu")
    assert len([k for k in pc if k[0] == 0]) == n_te
    print(f"  4 ✓ 同一预测头接经典特征：{len(pc)} 个预测")

    tt = p208.build_torch()
    trb, vab, teb = p208.plans_within(P, 1, 2, 0.2, 0)
    ys = p208.target_stats(P, trb)
    pb = p208.run_model(P, p208.make_items(P, trb, ys), p208.make_items(P, vab, ys), p208.make_items(P, teb, ys),
                        lambda: tt["TinyEncoder"](16), 16, CFG, "cpu", log=lambda *_: None)
    assert len(pb) == int(teb[0][2].sum())
    print(f"  5 ✓ 方式 B（患者内）：{len(pb)} 个预测")

    from scipy.stats import spearmanr
    tr, va, te = p208.plans_cross_patient(P, groups, 0, 0, 0.2, 0)
    ys = p208.target_stats(P, tr)
    cz = p208.TrainCfg(epochs=15, lr_head=3e-3, patience=5, n_test_segments=1, seed=0, warmup_epochs=0, accum=2)
    pz = p208.run_model(P, p208.make_items(P, tr, ys), p208.make_items(P, va, ys), p208.make_items(P, te, ys),
                        lambda: tt["ZeroEncoder"](16), 16, cz, "cpu", log=lambda *_: None)
    k0 = sorted(k for k in pz if k[0] == 0)
    d0 = P[0].units.dist_mm.to_numpy()[[k[1] for k in k0]]
    rho = spearmanr([pz[k] for k in k0], -d0)[0]
    assert rho > 0.9, f"zero 变体的预测没有跟随距离（ρ = {rho:.3f}）"
    print(f"  6 ✓ zero 变体：预测与 −距离 的 Spearman {rho:.3f}")

    import torch

    class Rec(torch.nn.Module):                         # 记录每次前向时是否在求梯度
        def __init__(self):
            super().__init__()
            self.e, self.grad = tt["TinyEncoder"](16), []

        def forward(self, x):
            self.grad.append(torch.is_grad_enabled())
            return self.e(x)

    items = lambda plan: p208.make_items(P, plan, ys)  # noqa: E731
    enc0 = Rec()
    w0 = {k: v.clone() for k, v in enc0.state_dict().items()}
    cw = p208.TrainCfg(epochs=2, lr_head=3e-3, lr_enc=1e-2, patience=5, n_test_segments=1, seed=0, warmup_epochs=2, accum=2)
    p208.run_model(P, items(tr), items(va), items(te), lambda: enc0, 16, cw, "cpu", log=lambda *_: None)
    assert not any(enc0.grad), "预热期间编码器在求梯度"
    assert all(torch.equal(w0[k], v) for k, v in enc0.state_dict().items()), "预热期间编码器参数变了"
    enc1 = Rec()
    cw2 = p208.TrainCfg(epochs=2, lr_head=3e-3, lr_enc=1e-2, patience=5, n_test_segments=1, seed=0, warmup_epochs=1, accum=2)
    p208.run_model(P, items(tr), items(va), items(te), lambda: enc1, 16, cw2, "cpu", log=lambda *_: None)
    assert any(enc1.grad), "预热之后编码器仍不求梯度"
    print("  7 ✓ 预热期间编码器不求梯度、参数逐位不变；预热之后求梯度")

    torch.manual_seed(0)
    h = tt["TwoBranchHead"](64, 3).eval()
    side = torch.randn(20, 3)
    o1, o2 = h(torch.randn(20, 64), side), h(torch.randn(20, 64) * 100, side)
    o3 = h(torch.randn(20, 64), torch.randn(20, 3))
    assert torch.equal(o1, o2) and not torch.equal(o1, o3), "初始化时输出不应依赖 x、应依赖 B0"
    print("  8 ✓ TwoBranchHead 初始化时只依赖 B0（x 换成随机数输出逐位不变）")

    def run_F(PP):
        torch.manual_seed(0)
        tr, va, te = p208.plans_cross_patient(PP, groups, 0, 0, 0.2, 0)
        ys = p208.target_stats(PP, tr)
        cf = p208.TrainCfg(epochs=5, lr_head=3e-3, patience=3, seed=0)
        enc_seed = lambda: (torch.manual_seed(5), tt["TinyEncoder"](16))[1]  # noqa: E731  每次同一组随机权重
        return p208.run_frozen(PP, tr, va, te, enc_seed, cf, ys, "cpu"), te

    pf, tef = run_F(P)
    gf = sorted(k for k in pf if k[0] == 0)
    assert len(gf) == int(tef[0][2].sum()) and np.isfinite([pf[k] for k in gf]).all(), (len(gf), int(tef[0][2].sum()))
    pf2, _ = run_F(Q)
    assert all(pf[k] == pf2[k] for k in gf), "frozen：测试折的预测变了（泄漏）"
    pf3, _ = run_F(R)
    assert any(pf[k] != pf3[k] for k in gf), "frozen：训练折的段改了预测却没变（不灵敏）"
    rho = spearmanr([pf[k] for k in gf], P[0].units.amp_log.to_numpy()[[k[1] for k in gf]])[0]
    print(f"  9 ✓ frozen：{len(gf)} 个预测；测试折换噪声 + 目标打乱 → 逐位不变；训练折换噪声 → 改变（模拟 ρ = {rho:.3f}）")


if __name__ == "__main__":
    test_all()
    print("OK")
