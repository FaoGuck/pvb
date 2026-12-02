"""T1 合并主检验的补跑配置（2026-12-02，00 第 14 节“T1 合并主检验的写法”①）。不手写，从 D1 原配置机械生成：
  E104 / E106 / E106b / E108 各生成三份：
    <exp>_d1_tie.yaml   D1 + 分类内层选 λ 的打平规则（= P101b 的做法：只加 tie_tol、改 exp_id）
    <exp>_d4.yaml       D4 主分析（再改 dataset: d4）
    <exp>_d4_sval.yaml  D4 敏感性 S_val（再改 keep_column: keep_W3_Sval）
  与已有的 E101 / E103 / E110 的 _d1_tie、_d4、_d4_sval 三份完全同一种改法。
用法：python tools/make_t1_merged_cfgs.py
"""
from pathlib import Path

EXP = Path(__file__).resolve().parents[1] / "configs" / "experiments"
SRC = {"E104": "E104_random_init_d1", "E106": "E106_window_d1", "E106b": "E106b_window_classical_d1", "E108": "E108_pool_d1"}
TIE = "  tie_tol: 1.0e-4                     # 2026-11-29 打平规则（00 第 14 节 P112 ⑦）：内层 AUC ≥ 最大值 − 1e-4 的 λ 里取最大\n"
KEEP_OLD = "  keep_column: keep_W3 "


def rep(s, a, b):
    assert s.count(a) == 1, (a, s.count(a))
    return s.replace(a, b)


def main():
    for short, name in SRC.items():
        s = (EXP / f"{name}.yaml").read_text(encoding="utf-8")
        assert "tie_tol" not in s
        base = name[: -len("_d1")]
        # 只在 logistic 一节的 inner_metric: auc 之后加 tie_tol
        lo = s.index("\nlogistic:\n")
        hi = s.index("inner_metric: auc", lo)
        eol = s.index("\n", hi) + 1
        tie = s[:eol] + TIE + s[eol:]
        tie = rep(tie, f"exp_id: {name}\n", f"exp_id: {base}_d1_tie\n")
        d1 = (f"# T1 合并主检验补跑（2026-12-02，00 第 14 节）：{name} 按分类内层选 λ 的打平规则重跑（同 P101b）；"
              f"除 exp_id 与 tie_tol 外与原文件逐字相同（由 tools/make_t1_merged_cfgs.py 生成）\n") + tie
        body = rep(rep(tie, f"exp_id: {base}_d1_tie\n", f"exp_id: {base}_d4\n"), "\ndataset: d1\n", "\ndataset: d4\n")
        d4 = (f"# T1 合并主检验补跑（2026-12-02，00 第 14 节）：{base}_d1_tie 的 D4 版本（主分析）。除 exp_id、dataset 外与 D1 的 _tie 配置逐字相同"
              f"（由 tools/make_t1_merged_cfgs.py 生成）\n") + body
        sv = rep(d4, f"exp_id: {base}_d4\n", f"exp_id: {base}_d4_sval\n")
        sv = rep(sv, KEEP_OLD, "  keep_column: keep_W3_Sval ")
        sv = rep(sv, "# S5 方案 C 的主分析保留标记", "# S_val：keep_W3 且不在 s_val.exclude_runs 里（P113 写的列）")
        sv = rep(sv, "的 D4 版本（主分析）", "的 D4 版本（敏感性 S_val：去掉 P112 伪迹校正验证未通过的 15 个 run）")
        for tag, txt in [("_d1_tie", d1), ("_d4", d4), ("_d4_sval", sv)]:
            p = EXP / f"{base}{tag}.yaml"
            p.write_text(txt, encoding="utf-8", newline="\n")
            print("写", p.name)


if __name__ == "__main__":
    main()
