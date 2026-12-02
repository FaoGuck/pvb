"""P113–P116 的 D4 代码路径的模拟数据检查（2026-12-02；临时目录，不碰项目的 data / out）。

数据：tests/test_p112_sim.py 的生成器（P111 格式的 h5），一名被试、两个会话（async4ms、async9ms），各有 rest + spTMS run 01–06（100 % rMT；奇数左 M1、偶数右 M1），
每侧 6 个 run = 6 个 block；S_val 去掉 async4ms 的 03、04，每 run 60 个脉冲、间隔 5 s、第一个脉冲在 3.5 s（读不出 W4 → 应从 keep 去掉）；
rest 里 Oz 是平的 → 坏导、插值。先跑 P112 得到目标表，再跑：
  1. P113：W3 峰峰值与 P112 逐试验一致（flips = 0）；h5 的形状、大写导联名、刺激侧运动区；每个 run 第一个脉冲 ok_read = False 且 keep = False；
     S_val 列 = keep_W3 去掉 s_val 里列出的 run
  2. 防泄漏：把某个 run 第 k 个脉冲之后的 EEG 全换成大噪声，重跑 P113，这个 run 前 k 个试验（以及其他 run）的 master / clean 逐位不变
  3. s06 --dataset d4：特征无 NaN；loc_* 用的是 h5 里的刺激侧运动区
  4. s08：E101 / E110 的 D4 配置（--n-perm 5）能跑完、metrics 有行
运行：python tests/test_p113_sim.py（约 2–3 分钟）
"""
from __future__ import annotations

import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE / "tests"))
import test_p112_sim as sim  # noqa: E402

SESS = ("async4ms", "async9ms")


def make(data: Path, seed=0):
    rng = np.random.default_rng(seed)
    for ses in SESS:
        cont = data / "derived/d4/cont" / sim.SUB / f"ses-{ses}"
        sim.write_run(cont / f"{sim.SUB}_ses-{ses}_task-rest_run-01.h5", 0, rng, "rest", None, flat="Oz")
        for run in range(1, 7):
            ti = 0 if run % 2 == 1 else 1
            amps = np.exp(rng.normal(np.log(80), 0.5, 60))
            sim.write_run(cont / f"{sim.SUB}_ses-{ses}_task-spTMS_run-{run:02d}.h5", 60, rng, "spTMS", ti, amps)


def env(data, out, run_id):
    return {**os.environ, "PRJ_CODE": str(CODE), "PRJ_DATA": str(data), "PRJ_OUT": str(out), "PRJ_GIT": "simtest",
            "PRJ_RUN_ID": run_id, "MKL_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}


def call(args, data, out, run_id, ok_rc=(0,)):
    r = subprocess.run([sys.executable, "-X", "utf8", *args], cwd=CODE, env=env(data, out, run_id),
                       capture_output=True, text=True, encoding="utf-8")
    if r.returncode not in ok_rc:
        print(r.stdout[-4000:]); print(r.stderr[-4000:])
    assert r.returncode in ok_rc, (args, r.returncode)
    return r.stdout


def cfg_with_sval(code_tmp: Path):
    """临时配置：把 s_val 换成这名模拟被试的一个 run，检查 keep_W3_Sval。"""
    p = code_tmp / "p_d4_sim.yaml"
    c = yaml.safe_load(open(CODE / "configs/datasets/p_d4_ds004024.yaml", encoding="utf-8"))
    c["s_val"]["exclude_runs"] = {sim.SUB: [f"{sim.SES}_03", f"{sim.SES}_04"]}
    p.write_text(yaml.safe_dump(c, allow_unicode=True), encoding="utf-8")
    return p


def read_h5(path):
    import h5py
    with h5py.File(path, "r") as f:
        return {k: f[k][:] for k in f.keys()}, dict(f.attrs)


def main():
    tmp = Path(tempfile.mkdtemp(prefix="p113sim_"))
    data, out = tmp / "data", tmp / "out"
    try:
        make(data)
        call(["scripts/p112_d4_targets.py", "--procs", "1"], data, out, "sim112")
        T = pd.read_parquet(data / "t1/d4/targets" / f"{sim.SUB}_trials.parquet")
        print("P112 每侧 keep_W3:", T.groupby("side").keep_W3.sum().to_dict())
        cpath = cfg_with_sval(tmp)
        rel = str(cpath)                                   # 绝对路径：CODE / 绝对路径 = 绝对路径（临时目录可能在另一个盘）
        log = call(["scripts/p113_d4_epoch.py", "--procs", "1", "--config", rel], data, out, "sim113")
        print("\n".join(ln for ln in log.splitlines() if ln.startswith(("OK", "SUMMARY", "- 核对"))))
        assert "flips=0" in log and "leakage=PASS" in log
        ep = data / "interim/d4/epochs_pre"
        A, at = read_h5(ep / f"{sim.SUB}_pre.h5")
        Q = pd.read_parquet(data / "interim/d4/qc" / f"{sim.SUB}_qc.parquet")
        side = Q.side.iloc[0]
        ch = json.loads(at["ch_names"])
        assert len(ch) == 62 and all(c == c.upper() for c in ch) and "TP9" not in ch
        assert A["master"].shape == (len(Q), 62, 4000) and A["clean_W3"].shape == (len(Q), 62, 750)
        lap = json.loads(at["laplacian"])
        assert lap["center"] == {"L-M1": "C3", "R-M1": "C4"}[side], (side, lap)
        assert json.loads(at["bads"]) == ["OZ"] and at["master_interpolated"]
        first = Q.groupby("block").head(1)
        assert (~first.ok_read).all() and (~first.keep_W3).all() and (A["aligned_idx"][first.index] == -1).all()
        assert Q.ok_read.sum() == len(Q) - Q.block.nunique()
        assert Q.block.nunique() == 6 and set(Q.run) == {f"{ses}_0{r}" for ses in SESS for r in ((1, 3, 5) if side == "L-M1" else (2, 4, 6))}
        sv = Q.keep_W3 & ~Q.run.isin([f"{sim.SES}_03", f"{sim.SES}_04"])
        assert (Q.keep_W3_Sval == sv).all() and Q.keep_W3_Sval.sum() < Q.keep_W3.sum()
        # 坏导 Oz 在 master 里已插值（不再是平的）
        oz = ch.index("OZ")
        assert np.nanstd(A["master"][Q.ok_read.to_numpy(), oz]) > 1.0
        print(f"  1. P113 ✓ 侧 {side}、Laplacian {lap['center']}、试验 {len(Q)}、ok_read {int(Q.ok_read.sum())}、keep {int(Q.keep_W3.sum())}、S_val {int(Q.keep_W3_Sval.sum())}")

        # 2. 防泄漏：选中侧第二个 run 的第 k 个脉冲之后换成噪声
        run_lab = sorted(Q.run.unique())[1]
        k = 20
        data2 = tmp / "data2"
        shutil.copytree(data / "derived", data2 / "derived")
        shutil.copytree(data / "t1", data2 / "t1")
        import h5py
        rn = int(run_lab.rsplit("_", 1)[1])
        ses2 = run_lab.rsplit("_", 1)[0]
        f2 = data2 / "derived/d4/cont" / sim.SUB / f"ses-{ses2}" / f"{sim.SUB}_ses-{ses2}_task-spTMS_run-{rn:02d}.h5"
        with h5py.File(f2, "r+") as f:
            pk = int(f["pulse_sample_20k"][k - 1] // 20)        # 第 k 个脉冲（1 起）在 1 kHz 下的位置
            e = f["eeg"][:]
            e[:, pk:] = np.random.default_rng(1).normal(0, 1000, e[:, pk:].shape)
            f["eeg"][...] = e
        call(["scripts/p113_d4_epoch.py", "--procs", "1", "--config", rel], data2, tmp / "out2", "sim113b")
        B, _ = read_h5(data2 / "interim/d4/epochs_pre" / f"{sim.SUB}_pre.h5")
        same = ((Q.run != run_lab) | (Q.trial <= k)).to_numpy()
        changed = ((Q.run == run_lab) & (Q.trial > k)).to_numpy()
        for key in ["master", "clean_W4", "clean_W3", "clean_W1", "clean_W05"]:
            assert np.array_equal(A[key][same], B[key][same], equal_nan=True), key
        assert not np.array_equal(A["master"][changed], B["master"][changed], equal_nan=True)
        print(f"  2. 防泄漏 ✓ {run_lab} 第 {k} 个脉冲之后换成噪声：{int(same.sum())} 个试验逐位不变，之后的 {int(changed.sum())} 个改变")

        # 3. s06
        log = call(["scripts/s06_features_classical.py", "--dataset", "d4"], data, out, "sim114")
        assert "SUMMARY_S6 subjects_ok=1/1" in log
        F = pd.read_parquet(data / "features/d4/classical" / f"{sim.SUB}_classical.parquet")
        assert len(F) == int(Q.ok_read.sum()) and np.isfinite(F.drop(columns=["subject"]).to_numpy(float)).all()
        assert sum(c.startswith("pow_W1_") for c in F.columns) == 62 * 4 and "loc_W1_mu" in F.columns
        cj = json.loads(next((data / "features/d4/classical").glob("_s06_*_config.json")).read_text(encoding="utf-8"))
        assert cj["info"][sim.SUB]["laplacian"]["center"] == lap["center"]
        print(f"  3. s06 ✓ {len(F)} 行、{F.shape[1]} 列，Laplacian {cj['info'][sim.SUB]['laplacian']}")

        # 4. s08（经典 + 历史）
        for e in ["E101_classical_d4", "E110_history_d4", "E101_classical_d4_sval"]:
            log = call(["scripts/s08_probe.py", "--exp", f"configs/experiments/{e}.yaml", "--n-perm", "5", "--procs", "1"], data, out, "sim116")
            assert "SUMMARY_S8 subjects_ok=1/1" in log, log[-2000:]
            M = pd.read_csv(glob.glob(str(out / "runs" / e / "*" / "metrics.csv"))[0])
            print(f"  4. s08 {e} ✓ {len(M)} 行，n_trials {M.n_trials.unique().tolist()}，预测器 {sorted(M.predictor.unique())}")
        print("全部通过")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
