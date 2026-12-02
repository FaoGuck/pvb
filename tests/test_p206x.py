"""P206x（docs/08 R1 / R2）的多层提取与读法检查（2026-12-02）。python tests/test_p206x.py

用确定性的 spec_test 编码器（它的 embed_multi：“第 l 层” = 前 l 个频段，toksim = 4 个时间小窗的频段功率序列相关）：
  1. owner_embed_accumulators_multi 取末层 = owner_embed_accumulators（P206）逐位相同（表征与静态相似度）
  2. 防泄漏（00 第 6 节第 2 条）：脉冲后 T_tail 内换成噪声 → 全部累加量（含 toksim）逐位不变
  3. 防泄漏：留出刺激对 X 的刺激期换成噪声 → 其他 owner 的累加量（含 toksim）逐位不变
  4. pool_from_multi 建的观测池：fm_blocks 跑通；toksim 池的 Ms 的 smean / smax 有限
  5. scripts/p206_extract.py --multi 在模拟 run 上跑通，写到 t2/d5/fmx/，层 = layer_set 去掉末层
"""
from __future__ import annotations

import glob
import sys
import tempfile
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE)); sys.path.insert(0, str(CODE / "tests"))
import test_t2_observation as TO  # noqa: E402
import test_t2_p206 as T6  # noqa: E402
from pvb.t2 import encoders as encs, fm, observation as obs  # noqa: E402

ENC = {"spec": encs.SpecTest(sfreq=256)}


def multi(x, stim, layers=(2, 5), tok=True):
    segs = obs.segment_table(stim, TO.SF, x.shape[1], TO.CFG)
    return fm.owner_embed_accumulators_multi(TO.FakeReader(x), TO.NAMES, list(range(len(TO.NAMES))), segs, TO.SF, TO.CFG,
                                             ENC, {"spec": list(layers)}, {"spec": tok})["spec"]


KEYS = ["emb_sums_L2", "emb_counts_L2", "sim_sums_L2", "sim_counts_L2", "emb_sums_L5", "sim_sums_L5", "toksim_sums", "toksim_counts"]


def test_all():
    x, stim = TO.make()
    a = multi(x, stim)
    p6 = T6.emb_of(x, stim)
    assert np.array_equal(a["emb_sums_L5"], p6["emb_sums"]) and np.array_equal(a["sim_sums_L5"], p6["sim_sums"])
    assert np.array_equal(a["emb_counts_L5"], p6["emb_counts"]) and np.array_equal(a["sim_counts_L5"], p6["sim_counts"])
    assert a["toksim_counts"].sum() > 0
    print("  1 ✓ 末层 = P206 的累加量（逐位相同）；toksim 有计数")

    rng = np.random.default_rng(1)
    y = x.copy()
    g = int(round(TO.CFG["pre_gap"] * TO.SF))
    for s in stim.sample0.to_numpy():
        e = s + int(round(TO.CFG["t_tail"] * TO.SF))
        y[:, s:e] = rng.normal(0, 500, (len(TO.NAMES), e - s))
        y[:, s - g:s] = rng.normal(0, 500, (len(TO.NAMES), g))
    b = multi(y, stim)
    assert all(np.array_equal(a[k], b[k]) for k in KEYS)
    print("  2 ✓ 脉冲后 T_tail 内换成噪声 → 全部累加量逐位不变")

    X = sorted(stim.pair.unique())[0]
    z = x.copy()
    k = np.where(stim.pair.to_numpy() == X)[0]
    s0 = stim.sample0.to_numpy()
    lo, hi = s0[k[0]], (s0[k[-1] + 1] if k[-1] + 1 < len(s0) else x.shape[1])
    z[:, lo:hi] = np.random.default_rng(2).normal(0, 500, (len(TO.NAMES), hi - lo))
    c = multi(z, stim)
    oi = list(a["owners"]).index(X)
    others = [i for i in range(len(a["owners"])) if i != oi]
    assert all(np.array_equal(a[k_][others], c[k_][others]) for k_ in KEYS if a[k_].ndim >= 2)
    assert not np.array_equal(a["toksim_sums"][oi], c["toksim_sums"][oi])
    print(f"  3 ✓ 留出刺激对 {X} 的刺激期换成噪声 → 其他 owner 逐位不变（{X} 自己变了）")

    import pandas as pd
    units = pd.DataFrame({"stim_pair": [X] * 3, "channel": TO.NAMES[2:5]})
    allowed = set(a["owners"]) - {X}
    for key in ("L2", "toksim"):
        pool = fm.pool_from_multi([a], key)
        blk = fm.fm_blocks(units, pool, allowed)
        assert blk["Mh"].shape[0] == 3
        if key == "toksim":
            assert np.isfinite(blk["Ms"][:, 1:]).any()
    print("  4 ✓ pool_from_multi（L2、toksim）→ fm_blocks 跑通")

    import sim_d5
    tmp = Path(tempfile.mkdtemp(prefix="pvb_p206x_"))
    data, out = tmp / "data", tmp / "out"
    sim_d5.make_sim(str(data / "raw/ds004080"))
    T6.run_script(["scripts/p206_extract.py", "--models", "spec_test", "--subjects", sim_d5.SUB, "--workers", "1", "--multi"],
                  T6.env_for(data, out))
    f = glob.glob(str(data / f"t2/d5/fmx/spec_test/{sim_d5.SUB}/*_embx.npz"))
    assert len(f) == 1
    d = dict(np.load(f[0]))
    want = [l for l in encs.layer_set(5) if l != 5]
    assert list(d["layers"]) == want and "toksim_sums" not in d, (d["layers"], list(d))   # spec_test 不在 TOK_MODELS 里
    print(f"  5 ✓ p206_extract.py --multi：{Path(f[0]).name}，层 {want}")


if __name__ == "__main__":
    test_all()
    print("OK")
