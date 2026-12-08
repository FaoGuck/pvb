#!/usr/bin/env python
"""P117：生成三个敏感性变体用的 qc 表（00 第 14 节 2026-12-08 锁定，docs/14）。本地运行，几秒；结果上传到 Bucket 的 pvb/ 前缀。

用法:
    python scripts/p117_variants.py --d1-qc D:/proj_LLM/proj/proj_S2R/data/interim/d1/qc \
        --d4-qc D:/proj_LLM/proj/proj_PVB/data/interim/d4/qc --d4-targets D:/proj_LLM/proj/proj_PVB/data/t1/d4/targets \
        --out D:/proj_LLM/proj/proj_PVB/data/interim
输出: <out>/d1/qc_p117/sub-*_qc.parquet、<out>/d4/qc_p117/sub-*_qc.parquet（原表全部列原样 + 下面 3 列）、<out>/p117_variants.md
    mep_lnraw    ln MEP 原值（ND：不去漂移）。D1 = log(max(mep_raw_uv, 1))；D4 = P112 的 mep_log（同一定义）
    keep_W3_QL   放宽：预激活 ≤ 100 µV、EEG 判定导联峰峰值 ≤ 200 µV、MEP 离群 k = 4
    keep_W3_QT   收紧：预激活 ≤ 25 µV、EEG ≤ 125 µV、k = 2.5
其余剔除规则（EMG 无效 / 读不出、保护带、坏导、侧不明）不变；MAD 的计算集合与原来相同（D1 S5：block 内 emg_valid 的试验；
D4 P112：run 内 valid 的试验，含后来因别的规则剔除的）。自检：用主分析阈值（50 / 150 / 3）重建的 keep 必须与原 keep_W3 逐试验相同。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
from pvb.preprocess.qc import mad_outlier  # noqa: E402

SCALE = 1.4826
VARIANTS = {"main": (50, 150, 3.0), "QL": (100, 200, 4.0), "QT": (25, 125, 2.5)}   # 预激活 µV、EEG µV、k


def mad_rej(r: np.ndarray, blk: np.ndarray, valid: np.ndarray, k: float) -> np.ndarray:
    out = np.zeros(len(r), bool)
    for b in np.unique(blk[valid]):
        i = np.where(valid & (blk == b))[0]
        out[i] = mad_outlier(r[i], k, SCALE)
    return out


def d1(qc_dir: Path, out: Path) -> list[dict]:
    rows = []
    for f in sorted(qc_dir.glob("sub-*_qc.parquet")):
        q = pd.read_parquet(f)
        v = q["emg_valid"].astype(bool).to_numpy()
        base = v & ~q["rej_guard_W3"].astype(bool).to_numpy() & ~q["rej_badchan"].astype(bool).to_numpy()
        r, blk = q["mep_resid"].to_numpy(float), q["block"].to_numpy()
        for name, (pt, et, k) in VARIANTS.items():
            keep = base & (q["pre_pp_uv"].to_numpy() <= pt) & (q["ptp_max_judged_W3"].to_numpy() <= et) & ~mad_rej(r, blk, v, k)
            if name == "main":
                assert (keep == q["keep_W3"].astype(bool).to_numpy()).all(), f"{f.name}: 主分析重建不一致"
            else:
                q[f"keep_W3_{name}"] = keep
        q["mep_lnraw"] = np.where(v, np.log(np.maximum(q["mep_raw_uv"].to_numpy(float), 1.0)), np.nan)
        q.to_parquet(out / f.name, index=False)
        rows.append({"ds": "d1", "subject": f.name[4:-11], "keep_W3": int(q["keep_W3"].sum()),
                     "keep_QL": int(q["keep_W3_QL"].sum()), "keep_QT": int(q["keep_W3_QT"].sum())})
    return rows


def d4(qc_dir: Path, tg_dir: Path, out: Path) -> list[dict]:
    rows = []
    for f in sorted(qc_dir.glob("sub-*_qc.parquet")):
        q = pd.read_parquet(f)
        s = f.name[:-11]
        T = pd.read_parquet(tg_dir / f"{s}_trials.parquet")
        T = T[T["side"] == q["side"].iloc[0]].sort_values(["run", "trial"]).reset_index(drop=True)
        v, blk, r = T["valid"].to_numpy(bool), T["run"].to_numpy(), T["mep_resid"].to_numpy(float)
        base = ~T[["rej_invalid", "rej_side_unknown", "rej_session", "rej_guard"]].any(axis=1).to_numpy()
        ptp = T["ptp_max_judged"].to_numpy(float)
        for name, (pt, et, k) in VARIANTS.items():
            keep = base & ~(v & (T["pre_pp_uv"].to_numpy(float) > pt)) & np.isfinite(ptp) & (ptp <= et) & ~mad_rej(r, blk, v, k)
            T[f"k_{name}"] = keep
        # 自检：重建的主分析 keep 与 P112 的 keep_W3 相同（再与 qc 表对齐）
        assert (T["k_main"].to_numpy() == T["keep_W3"].astype(bool).to_numpy()).all(), f"{s}: P112 keep_W3 重建不一致"
        m = q[["run", "trial", "side"]].merge(T[["run", "trial", "side", "k_QL", "k_QT", "mep_log", "keep_W3"]],
                                              on=["run", "trial", "side"], how="left", validate="1:1")
        assert m["k_QL"].notna().all(), f"{s}: qc 表有试验在 targets 里找不到"
        assert (m["keep_W3"].astype(bool).to_numpy() == q["keep_W3_p112"].astype(bool).to_numpy()).all(), s
        ok = q["ok_read"].astype(bool).to_numpy()
        q["keep_W3_QL"] = m["k_QL"].astype(bool).to_numpy() & ok
        q["keep_W3_QT"] = m["k_QT"].astype(bool).to_numpy() & ok
        assert np.allclose(m["mep_log"].to_numpy(float), q["mep_log"].to_numpy(float), equal_nan=True), s
        q["mep_lnraw"] = q["mep_log"]
        q.to_parquet(out / f.name, index=False)
        rows.append({"ds": "d4", "subject": s[4:], "keep_W3": int(q["keep_W3"].sum()),
                     "keep_QL": int(q["keep_W3_QL"].sum()), "keep_QT": int(q["keep_W3_QT"].sum())})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d1-qc", required=True)
    ap.add_argument("--d4-qc", required=True)
    ap.add_argument("--d4-targets", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    o1, o4 = out / "d1" / "qc_p117", out / "d4" / "qc_p117"
    o1.mkdir(parents=True, exist_ok=True)
    o4.mkdir(parents=True, exist_ok=True)
    R = pd.DataFrame(d1(Path(a.d1_qc), o1) + d4(Path(a.d4_qc), Path(a.d4_targets), o4))
    L = ["# P117 变体 qc 表（00 第 14 节 2026-12-08）", "", "主分析阈值重建的 keep 与原表逐试验相同（脚本内断言）。", "",
         R.to_markdown(index=False), "", "合计：", "", R.groupby("ds")[["keep_W3", "keep_QL", "keep_QT"]].agg(["sum", "min"]).to_markdown()]
    (out / "p117_variants.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(R.groupby("ds")[["keep_W3", "keep_QL", "keep_QT"]].agg(["sum", "min"]).to_string())
    print("SUMMARY_P117_VARIANTS OK", len(R))


if __name__ == "__main__":
    main()
