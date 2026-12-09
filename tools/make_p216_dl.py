#!/usr/bin/env python
"""P216 T2 外部复验数据（Mayo 的单脉冲 SEEG / ECoG）下载工作流生成器（2026-12-09）。

用法：python tools/make_p216_dl.py   → workflows/pvb-p216-dl-<数据集>.yaml（4 份）

模板 workflows/pvb-download-sync.yaml 的改动只有：
  ① name、★1–★5、storage；
  ② Bucket 里没有清单 _manifest/<DL_NAME>.keys.tsv 时，在容器里用 aws s3 ls 当场生成，
     格式与 pvb-download-list 相同（相对路径 \\t 字节数），并随 _manifest/ 一起回传，
     这样省掉单独一轮 list 任务。

去重依据（2026-12-09 本地核对 BIDS 元数据，电极坐标逐个比对）：
  ds004457 的 sub-1 / 2 / 4 = ds004696 的 sub-04 / 01 / 05；ds004977 的 sub-2 = ds004696 的 sub-02；
  ds003708 = ds004774 的 MAYO01（不下载 ds003708）；ds004774 的 UMCU 部分与 D5（ds004080）同源，只下 Mayo。
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TPL = (ROOT / "workflows" / "pvb-download-sync.yaml").read_text(encoding="utf-8")

# 数据集 → (include, 预计 GiB；由本地清单 + fnmatch 算出)
JOBS = {
    "ds004696": ("", 19.46),
    "ds004457": ("*sub-3/* *sub-5/* *.json *.tsv README* CHANGES", 4.32),
    "ds004977": ("*sub-1/* *sub-3/* *sub-4/* *.json *.tsv README* CHANGES", 1.27),
    "ds004774": ("*MAYO0* *.json *.tsv README* CHANGES", 3.99),
}

OLD_KEYS = 'KEYS=$IN1/$DL_NAME.keys.tsv\n'
NEW_KEYS = (
    'KEYS=$IN1/$DL_NAME.keys.tsv\n'
    '        if [ ! -f "$KEYS" ]; then\n'
    '          ts "Bucket 里没有清单，当场生成（P216 的改动）"\n'
    '          mkdir -p $MAN\n'
    '          for i in 1 2 3; do\n'
    '            if $AWS s3 ls --no-sign-request --recursive "${DL_SOURCE%/}/" > /tmp/ls.txt; then break; fi\n'
    '            sleep 30\n'
    '          done\n'
    '          $ENV/bin/python /tmp/mkkeys.py /tmp/ls.txt "$DL_NAME/" $MAN/$DL_NAME.keys.tsv && KEYS=$MAN/$DL_NAME.keys.tsv\n'
    '          echo "清单 $(wc -l < $KEYS) 个文件"\n'
    '        fi\n'
)
MKKEYS = '''    - path: /tmp/mkkeys.py
      contents: |
        # 用法：python mkkeys.py <aws s3 ls --recursive 的输出> <前缀> <keys.tsv>（与 pvb-download-list 的 keys.tsv 同格式）
        import sys
        ls_txt, prefix, out = sys.argv[1:4]
        with open(out, "w", encoding="utf-8") as f:
            for line in open(ls_txt, encoding="utf-8", errors="replace"):
                p = line.rstrip("\\n").split(None, 3)
                if len(p) < 4 or not p[2].isdigit() or p[3].endswith("/"):
                    continue
                k = p[3][len(prefix):] if p[3].startswith(prefix) else p[3]
                f.write(k + "\\t" + p[2] + "\\n")
'''


def main():
    assert TPL.count(OLD_KEYS) == 1 and TPL.count("    files:\n") == 1
    for ds, (inc, gib) in JOBS.items():
        storage = max(20, int(gib * 1.5) + 5)
        tmo = int(gib / 0.011 * 3 / 60) + 30  # 4 个任务同时下、带宽分摊：按单任务速度的 3 倍时间 + 30 min（列清单、SHA256）
        y = TPL
        y = y.replace("  name: pvb-download-sync\n", f"  name: pvb-p216-dl-{ds}\n")
        y = y.replace("storage: 200Gi", f"storage: {storage}Gi")
        y = y.replace("DL_NAME: ds004080                          # ★1", f"DL_NAME: {ds}                          # ★1")
        y = y.replace("DL_SOURCE: s3://openneuro.org/ds004080     # ★2", f"DL_SOURCE: s3://openneuro.org/{ds}     # ★2")
        y = y.replace('DL_INCLUDE: "dataset_description.json participants.tsv"   # ★3', f'DL_INCLUDE: "{inc}"   # ★3')
        y = y.replace("DL_BATCH: meta                             # ★4", "DL_BATCH: p216                             # ★4")
        y = y.replace("exec_timeout: 30m        # ★5", f"exec_timeout: {tmo}m        # ★5 约 {gib} GiB")
        y = y.replace(OLD_KEYS, NEW_KEYS)
        y = y.replace("    files:\n", "    files:\n" + MKKEYS, 1)
        head = (f"# P216 T2 外部复验数据：{ds}（约 {gib} GiB）。由 tools/make_p216_dl.py 从 pvb-download-sync.yaml 生成"
                f"（2026-12-09），不手改。去重依据见生成器说明\n")
        for k in ("pvb-p216-dl", ds, f"{storage}Gi", "# ★5"):
            assert k in y, k
        (ROOT / "workflows" / f"pvb-p216-dl-{ds}.yaml").write_text(head + y, encoding="utf-8")
        print(ds, f"storage={storage}Gi timeout={tmo}m include={inc or '（全部）'}")


if __name__ == "__main__":
    main()
