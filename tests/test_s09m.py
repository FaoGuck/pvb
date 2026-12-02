"""S9m（T1 合并主检验）的检查（2026-12-02）。python tests/test_s09m.py
1. 只有一层时：Z = 标准 Wilcoxon 正态近似（不连续校正）的 Z；翻转符号 p ≈ 精确 p
2. 秩统计：把某一层整体乘以正数，结果不变；两层都取反，双侧 p 不变、Z 变号
3. 流程跑通：用 S2R 的 D1 原结果（只读）同时当作 d1 和 d4，跑 run()（不写文件）；比较数 = 配置里的条数；d1 / d4 两层数值相同
"""
import copy
import os
import sys
from pathlib import Path

import numpy as np
import yaml
from scipy import stats as sst

CODE = Path(__file__).resolve().parents[1]
os.environ.setdefault("PRJ_CODE", str(CODE))
sys.path.insert(0, str(CODE / "scripts"))
import s09m_merged as M  # noqa: E402


def t1():
    rng = np.random.default_rng(1)
    d = rng.normal(0.3, 1, 15)
    r = M.stratified_signed_rank([d], "greater", 100_000, 0)
    w = sst.wilcoxon(d, alternative="greater", method="approx", correction=False)
    n = len(d)
    T = sst.rankdata(np.abs(d))[d > 0].sum()
    z = (T - n * (n + 1) / 4) / np.sqrt(n * (n + 1) * (2 * n + 1) / 24)
    assert abs(r["Z"] - z) < 1e-9 and abs(r["p_norm"] - w.pvalue) < 1e-9, (r, z, w)
    pe = sst.wilcoxon(d, alternative="greater", method="exact").pvalue
    assert abs(r["p"] - pe) < 0.005, (r["p"], pe)
    print(f"  1 ✓ Z={r['Z']:.4f} 置换 p={r['p']:.4f} 精确 p={pe:.4f}")


def t2():
    rng = np.random.default_rng(2)
    a, b = rng.normal(0.2, 1, 20), rng.normal(0.1, 1, 12)
    r0 = M.stratified_signed_rank([a, b], "two-sided")
    r1 = M.stratified_signed_rank([a, 7 * b], "two-sided")
    r2 = M.stratified_signed_rank([-a, -b], "two-sided")
    assert r0 == r1, (r0, r1)
    assert abs(r0["Z"] + r2["Z"]) < 1e-9 and abs(r0["p_norm"] - r2["p_norm"]) < 1e-12 and abs(r0["p"] - r2["p"]) < 0.005
    print(f"  2 ✓ Z={r0['Z']:.3f} p={r0['p']:.4f}（尺度不变、取反对称）")


def t3():
    s2r_out = CODE.parents[1] / "proj_S2R" / "out"
    p1 = yaml.safe_load(open(CODE / "configs" / "stats" / "s09_p1.yaml", encoding="utf-8"))
    cfg = yaml.safe_load(open(CODE / "configs" / "stats" / "s09_t1_merged.yaml", encoding="utf-8"))
    runs = {k: v for k, v in p1["runs"].items() if k in ("E101", "E103", "E104", "E106", "E106b", "E108", "E110")}
    cfg = copy.deepcopy(cfg)
    cfg["datasets"] = {"x": {"runs": runs}}
    cfg["variants"] = {"t": {"d1": "x", "d4": "x"}}
    cfg["exclude"] = {}
    cfg["n_flip"] = 2000
    T, A = M.run(cfg, "t", s2r_out)
    n_exp = 2 * len(cfg["main"]) + 2 * len(cfg["comparisons"]) + len(cfg["partial"])
    assert len(T) == n_exp, (len(T), n_exp)
    assert (T["n_d1"] == T["n_d4"]).all() and np.allclose(T["median_d1"], T["median_d4"])
    assert A["same_sign_as_d1"].all() and T["q"].notna().all()
    # 排除名单生效（12-02 第一次运行时 "CON015" 与 "sub-CON015" 没对上）：写不带 sub- 的名字，d4 应少 1 人
    cfg["exclude"] = {"d4": ["283"]}
    T2, _ = M.run(cfg, "t", s2r_out)
    assert (T2["n_d4"] == T2["n_d1"] - 1).all(), T2[["n_d1", "n_d4"]].drop_duplicates()
    print("  3b ✓ 排除名单生效（d4 少 1 人）")
    r = T[(T.kind == "paired") & (T.a == "reve_W4") & (T.b == "classical_W4") & (T.target == "y_cont")].iloc[0]
    print(f"  3 ✓ {len(T)} 个检验；S2R D1 当两层：reve_W4 − classical_W4 y_cont 中位 {r.median_d1:+.3f}、Z={r.Z:.2f}、p={r.p:.4f}")


if __name__ == "__main__":
    t1(); t2(); t3()
    print("OK")
