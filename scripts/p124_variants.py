#!/usr/bin/env python
"""P124：生成两个去漂移变体用的 qc 表（docs/21 第 1 节 🔒 2026-12-14）。本地运行，几秒；结果上传到 Bucket 的 pvb/ 前缀。

用法:
    python scripts/p124_variants.py --root D:/proj_LLM/proj/proj_PVB/data/interim
输入: <root>/{d1,d4}/qc_p117/sub-*_qc.parquet（P117 的副本：原表全部列 + mep_lnraw / keep_W3_QL / keep_W3_QT）
输出: <root>/{d1,d4}/qc_p124/sub-*_qc.parquet（输入全部列原样 + 下面 3 列）、<root>/p124_variants.md
    mep_cd      CD 因果去漂移：ln MEP − 中位数(ln MEP_{t−50 … t})，block 内；窗口里不足 10 个试验的为 NaN
    mep_ld      LD 线性去趋势：ln MEP 在 block 内对脉冲序号做最小二乘直线后的残差
    keep_W3_CD  keep_W3 且 mep_cd 有值（CD 变体去掉每个 block 的前 9 个）
计算集合 = 主分析去漂移用的集合（ln MEP 有值的试验，block 内按脉冲顺序）。
自检：在同一集合上用居中 51 试验滑动中位数重建的残差必须与原表 mep_resid 在 keep_W3 试验上相同（误差 < 1e-9）。
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

W, MIN_CD = 51, 10


def order_col(q: pd.DataFrame) -> str:
    return "trial_in_block" if "trial_in_block" in q else "trial"


def variants(q: pd.DataFrame) -> pd.DataFrame:
    q = q.sort_values("aligned_idx").reset_index(drop=True)
    ln = q["mep_lnraw"].to_numpy(float)
    ok = np.isfinite(ln)
    cen, cd, ld = (np.full(len(q), np.nan) for _ in range(3))
    tcol = order_col(q)
    for b in np.unique(q["block"]):
        i = np.where((q["block"].to_numpy() == b) & ok)[0]
        s = pd.Series(ln[i])
        cen[i] = ln[i] - s.rolling(W, center=True, min_periods=1).median().to_numpy()
        cd[i] = ln[i] - s.rolling(W, min_periods=MIN_CD).median().to_numpy()       # 当前及之前 50 个
        x = q[tcol].to_numpy(float)[i]
        A = np.c_[np.ones_like(x), x]
        coef, *_ = np.linalg.lstsq(A, ln[i], rcond=None)
        ld[i] = ln[i] - A @ coef
    k = q["keep_W3"].astype(bool).to_numpy()
    err = np.nanmax(np.abs(cen[k] - q["mep_resid"].to_numpy(float)[k])) if k.any() else 0.0
    assert err < 1e-9, f"{q['subject'].iloc[0]}：居中中位数重建与 mep_resid 不一致（最大差 {err:.3g}）"
    assert np.isfinite(ld[k]).all(), "LD 在保留试验上有缺失"
    q["mep_cd"], q["mep_ld"] = cd, ld
    q["keep_W3_CD"] = k & np.isfinite(cd)
    return q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    a = ap.parse_args()
    root = Path(a.root)
    rows = []
    for ds in ("d1", "d4"):
        src, dst = root / ds / "qc_p117", root / ds / "qc_p124"
        dst.mkdir(parents=True, exist_ok=True)
        for f in sorted(src.glob("sub-*_qc.parquet")):
            q = variants(pd.read_parquet(f))
            q.to_parquet(dst / f.name, index=False)
            rows.append({"ds": ds, "subject": f.name[4:-11], "keep_W3": int(q["keep_W3"].sum()),
                         "keep_CD": int(q["keep_W3_CD"].sum()), "lost_CD": int(q["keep_W3"].sum() - q["keep_W3_CD"].sum()),
                         "r_cd_main": float(np.corrcoef(q.loc[q.keep_W3_CD, "mep_cd"], q.loc[q.keep_W3_CD, "mep_resid"])[0, 1]),
                         "r_ld_main": float(np.corrcoef(q.loc[q.keep_W3, "mep_ld"], q.loc[q.keep_W3, "mep_resid"])[0, 1])})
    R = pd.DataFrame(rows)
    L = ["# P124 变体 qc 表（docs/21 第 1 节 🔒 2026-12-14）", "",
         "居中中位数重建与原 mep_resid 逐试验相同（脚本内断言）。r_* = 变体目标与主目标在保留试验上的 Pearson 相关（描述，不是结果）。", "",
         R.to_markdown(index=False, floatfmt=".3f"), "", "合计：", "",
         R.groupby("ds")[["keep_W3", "keep_CD", "lost_CD"]].agg(["sum", "min"]).to_markdown()]
    (root / "p124_variants.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(R.groupby("ds")[["keep_W3", "keep_CD", "lost_CD"]].agg(["sum", "min"]).to_string())
    print("SUMMARY_P124_VARIANTS OK", len(R))


if __name__ == "__main__":
    main()
