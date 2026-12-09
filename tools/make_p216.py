#!/usr/bin/env python
"""P216 T2 外部复验（Mayo，docs/17；设计锁定 00 第 14 节 2026-12-09）的配置与工作流生成器。

用法：python tools/make_p216.py
产出：
  configs/datasets/p_p216_mayo.yaml       由 p_d5_ds004080.yaml 机械生成，只改 dataset、raw_dir、subjects_gate、channels.types
  workflows/pvb-p216-prep.yaml            一个任务 prep 里顺序跑：MEF3 → BrainVision → P202 → P203 → P204 → P205 → P205b
                                          由 workflows/pvb-p2full-t2.yaml 机械改写
数据与结果和 D5 分开：容器里 PRJ_DATA = data/p216、PRJ_OUT = out/p216，回传到 Bucket pvb/data/p216/、pvb/out/p216/
（脚本里写死的 t2/d5/… 相对路径因此落在 data/p216/t2/d5/… 下，不会覆盖 D5）
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
B = "s3://tenant-vww8n20rmcahx6ur-20260904-1fbu"
SRC = ["ds004696", "ds004457", "ds004977", "ds004774"]


def make_config():
    s = (ROOT / "configs/datasets/p_d5_ds004080.yaml").read_text(encoding="utf-8")
    rep = [
        ("dataset: d5_ds004080", "dataset: p216_mayo"),
        ("raw_dir: raw/ds004080                 # 相对 $PRJ_DATA", "raw_dir: raw/p216_mayo                # 相对 $PRJ_DATA（容器里 PRJ_DATA = data/p216）"),
        ("subjects_gate: [sub-ccepAgeUMCU01, sub-ccepAgeUMCU02, sub-ccepAgeUMCU03, sub-ccepAgeUMCU04, sub-ccepAgeUMCU05]",
         "subjects_gate: []                     # P216 不设闸门"),
        ("  types: [ECOG]                       # mnl_ccepAge 只用 ECOG 且 status == good",
         "  types: [SEEG, ECOG]                 # P216：Mayo 以 SEEG 为主（00 第 14 节 2026-12-09 锁定）"),
    ]
    for a, b in rep:
        assert s.count(a) == 1, a
        s = s.replace(a, b)
    head = ("# ★ P216 Mayo 外部复验：由 tools/make_p216.py 从 p_d5_ds004080.yaml 生成（2026-12-09），不要手改。\n"
            "# 只改 dataset、raw_dir、subjects_gate、channels.types；其余（N1、T_tail 2.0 s、观测段、分折、基线、P206）与 D5 逐字相同\n")
    (ROOT / "configs/datasets/p_p216_mayo.yaml").write_text(head + s, encoding="utf-8")


def split_tasks(y: str):
    i1 = y.index("  - name: t2raw\n")
    i2 = y.index("  - name: t2base\n")
    i3 = y.index("  timeout:\n")
    return y[:i1], y[i1:i2], y[i2:i3], y[i3:]


def common(t: str) -> str:
    a = "export PRJ_CODE=$ROOT/pvb PRJ_DATA=$ROOT/data PRJ_OUT=$ROOT/out"
    assert t.count(a) == 1
    t = t.replace(a, "export PRJ_CODE=$ROOT/pvb PRJ_DATA=$ROOT/data/p216 PRJ_OUT=$ROOT/out/p216   # P216：与 D5 分开\n"
                     "        mkdir -p $ROOT/out/logs")
    t = t.replace("    outputs:\n    - url: " + B + "/pvb/\n", "    outputs:\n    - url: " + B + "/pvb/\n")
    return t


D5_DATA = ('        D5=$ROOT/data/raw/ds004080\n'
           '        mkdir -p $D5 && cp -as {{input:2}}/. $D5/ && DATA_OK=OK\n')


def make_workflow():
    y = (ROOT / "workflows/pvb-p2full-t2.yaml").read_text(encoding="utf-8")
    head, raw, base, tail = split_tasks(y)
    # 去掉原注释头，换成本实验的
    head = head[head.index("workflow:\n"):]
    head = head.replace("  name: pvb-p2full-t2\n", "  name: pvb-p216-prep\n")
    head = head.replace("storage: 330Gi          # ds004080 全量 ≈ 269 GiB + 产出", "storage: 250Gi          # Mayo 原始 ≈ 29 GiB + 转换后 float32 ≈ 80 GiB + 产出")
    i = raw.index("        echo \"data_in:")
    j = raw.index("\n", i) + 1
    data_echo = raw[i:j]

    # ---- convert
    cv = common(raw)
    cv = cv.replace("  - name: t2raw\n", "  - name: convert\n")
    cv = cv.replace("PRJ_STEP: scripts/p2full_t2.py          # ★1", "PRJ_STEP: scripts/p216_convert_mef.py   # ★1")
    cv = cv.replace('PRJ_ARGS: "--stage raw --procs 32"      # ★2（P202 → P203 → P204，全部患者）', 'PRJ_ARGS: "--procs 24"                  # ★2（MEF3 → BrainVision，17 人）')
    cv = cv.replace("PRJ_DATA_IN: data/raw/ds004080   # 只用于日志", "PRJ_DATA_IN: data/p216/raw   # 只用于日志")
    cv = cv.replace("export PRJ_RUN_ID={{workflow_id}}_t2raw", "export PRJ_RUN_ID={{workflow_id}}_convert")
    cv = cv.replace("        PY=/osmo/run/workspace/envs/s2r/bin/python\n",
                    "        PY=/osmo/run/workspace/envs/s2r/bin/python\n"
                    "        # MEF3 读取库（只在转换这一步用，不进环境包）。12-09 修：pvb-p216-prep-1 不带 --no-deps 时 pip 把环境的\n"
                    "        # numpy 1.x 升到 2.2.6，pandas / pyarrow 随之失效（P202 写不了 parquet）→ 只装 pymef 本身，装前装后 numpy 版本必须相同\n"
                    "        NPV0=$($PY -c 'import numpy; print(numpy.__version__)')\n"
                    "        $PY -m pip install --no-cache-dir --no-deps pymef 2>&1 | tail -2\n"
                    "        NPV1=$($PY -c 'import numpy; print(numpy.__version__)')\n"
                    "        echo \"numpy 装前 $NPV0 装后 $NPV1\"; [ \"$NPV0\" = \"$NPV1\" ] || ENV_OK=FAIL\n"
                    "        $PY -c \"import pymef, numpy, pandas, pyarrow; print('pymef', getattr(pymef, '__version__', '?'), 'numpy', numpy.__version__, 'pyarrow', pyarrow.__version__)\" || ENV_OK=FAIL\n")
    link = "".join(f"        mkdir -p $PRJ_DATA/raw/{d} && cp -as {{{{input:{k + 2}}}}}/. $PRJ_DATA/raw/{d}/ || DATA_BAD=1\n"
                   for k, d in enumerate(SRC))
    cv = cv.replace(D5_DATA + data_echo,
                    "        DATA_BAD=0\n" + link +
                    "        [ $DATA_BAD = 0 ] && DATA_OK=OK\n"
                    "        echo \"data_in: $(find -L $PRJ_DATA/raw -type f | wc -l) 个文件，$(du -shL $PRJ_DATA/raw | cut -f1)\"\n")
    cv = cv.replace("    - url: " + B + "/pvb/data/raw/ds004080/   # 全量 ≈ 269 GiB（Bucket 内网）\n",
                    "".join(f"    - url: {B}/pvb/data/raw/{d}/\n" for d in SRC))

    # ---- t2raw
    r = common(raw)
    r = r.replace('PRJ_ARGS: "--stage raw --procs 32"      # ★2（P202 → P203 → P204，全部患者）',
                  'PRJ_ARGS: "--stage raw --procs 32 --config configs/datasets/p_p216_mayo.yaml"      # ★2（P202 → P203 → P204）')
    r = r.replace("PRJ_DATA_IN: data/raw/ds004080   # 只用于日志", "PRJ_DATA_IN: data/p216/raw/p216_mayo   # 只用于日志")
    r = r.replace(D5_DATA + data_echo,
                  "        RAW=$PRJ_DATA/raw/p216_mayo\n"
                  "        mkdir -p $RAW && cp -as {{input:2}}/. $RAW/ && DATA_OK=OK\n"
                  "        echo \"data_in: $(ls -d $RAW/sub-* | wc -l) 名患者，$(find -L $RAW -type f | wc -l) 个文件，$(du -shL $RAW | cut -f1)\"\n")
    r = r.replace("    - url: " + B + "/pvb/data/raw/ds004080/   # 全量 ≈ 269 GiB（Bucket 内网）\n",
                  f"    - url: {B}/pvb/data/p216/raw/p216_mayo/   # convert 的产出\n    - task: convert\n")

    # ---- t2base
    b = common(base)
    b = b.replace('PRJ_ARGS: "--stage base --procs 48"     # ★2（P205 → P205b，全部有标签的患者）',
                  'PRJ_ARGS: "--stage base --procs 48 --config configs/datasets/p_p216_mayo.yaml"     # ★2（P205 → P205b）')
    b = b.replace("PRJ_DATA_IN: data/t2/d5                 # ★3", "PRJ_DATA_IN: data/p216/t2/d5           # ★3")
    b = b.replace("    - url: " + B + "/pvb/data/t2/d5/   # ★4（t2raw 回传后的最新版本）\n",
                  f"    - url: {B}/pvb/data/p216/t2/d5/   # ★4（t2raw 回传后的最新版本）\n")

    # 一个任务里顺序跑完（Bucket 上还不存在的目录不能作为后续任务的输入；见 make_c_t2.py 的说明）
    run_old = ("          PYTHONPATH=$PRJ_CODE MPLBACKEND=Agg $PY $PRJ_STEP $PRJ_ARGS\n"
               "          RC=$?\n")
    assert cv.count(run_old) == 1
    cfg = "configs/datasets/p_p216_mayo.yaml"
    cv = cv.replace(run_old,
                    "          export PYTHONPATH=$PRJ_CODE MPLBACKEND=Agg\n"
                    "          $PY $PRJ_STEP $PRJ_ARGS \\\n"
                    f"            && $PY scripts/p2full_t2.py --stage raw --procs 32 --config {cfg} \\\n"
                    f"            && $PY scripts/p2full_t2.py --stage base --procs 48 --config {cfg}\n"
                    "          RC=$?\n")
    cv = cv.replace("  - name: convert\n", "  - name: prep\n").replace("_convert\n", "_prep\n")
    r = b = ""
    tail = tail.replace("exec_timeout: 6h", "exec_timeout: 8h")
    hdr = ("# P216 T2 外部复验（Mayo）准备：一个任务 prep 里顺序跑 MEF3 → BrainVision → P202 → P203 → P204 → P205 → P205b\n"
           "# 由 tools/make_p216.py 从 pvb-p2full-t2.yaml 机械改写（2026-12-09），不手改。设计锁定见 00 第 14 节 2026-12-09、docs/17\n"
           "# 与 D5 分开：PRJ_DATA = data/p216、PRJ_OUT = out/p216 → Bucket pvb/data/p216/、pvb/out/p216/\n")
    out = hdr + head + cv + r + b + tail
    for k in ("name: prep", "--stage raw", "--stage base", "p_p216_mayo.yaml", "pip install --no-cache-dir --no-deps pymef", "pvb/data/raw/ds004774/"):
        assert k in out, k
    assert "ds004080" not in out.replace("p_d5_ds004080", ""), "还有 ds004080 的路径没换掉"
    (ROOT / "workflows/pvb-p216-prep.yaml").write_text(out, encoding="utf-8")


if __name__ == "__main__":
    make_config()
    make_workflow()
    print("ok: configs/datasets/p_p216_mayo.yaml、workflows/pvb-p216-prep.yaml")
