#!/usr/bin/env python
"""P206x 的准备：探查每个模型各层的输出形状（docs/08 R1 / R2 要用中间层与逐时间步的 token）。2026-12-02。

模型按 P206 完全相同的方式加载（pvb.t2.encoders.make + configs/models/p206_encoders.yaml），输入用 8 个通道、2.99 s 的假数据
（形状与真实观测段相同，按各模型的采样率），在每个 nn.ModuleList 的每个子模块上挂 forward hook，记录输出里第一个张量的形状。
打印：每个 ModuleList 的路径、长度、子模块类名、第一个 / 中间 / 最后一个子模块的输出形状；以及 embed() 的最终输出形状。
不读任何真实数据、不写结果，只打印（日志回传）。最后一行 SUMMARY_PROBE <模型>=OK|FAIL。
用法：python scripts/p206x_probe_layers.py --models brainbert,mvpformer_s,mvpformer_m,popt,chronos --models-dir $PRJ_DATA/models
"""
from __future__ import annotations

import argparse
import os
import sys
import traceback
from pathlib import Path

import numpy as np
import yaml

CODE = Path(os.environ.get("PRJ_CODE", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(CODE))
from pvb.t2 import encoders as encs  # noqa: E402


def torch_modules(enc):
    """Encoder 里所有 torch 模块（PopT 的模型按电极数建，embed 之后才有）。"""
    out = {}
    for k in ("m", "_m", "p", "bb"):
        v = getattr(enc, k, None)
        if v is None:
            continue
        if k == "p":
            out["p.model"] = v.model
        elif k == "_m":
            out.update({f"_m[{n}]": mm for n, mm in v.items()})
        elif k == "bb":
            out["bb.m"] = v.m
        else:
            out[k] = v
    return out


def first_tensor(o):
    import torch
    if isinstance(o, torch.Tensor):
        return o
    if isinstance(o, (tuple, list)):
        for x in o:
            t = first_tensor(x)
            if t is not None:
                return t
    if isinstance(o, dict):
        for x in o.values():
            t = first_tensor(x)
            if t is not None:
                return t
    if hasattr(o, "last_hidden_state"):
        return o.last_hidden_state
    return None


def probe(name, enc_cfg, models_dir):
    import torch
    enc = encs.make(name, enc_cfg, models_dir, "cuda" if torch.cuda.is_available() else "cpu")
    n_ch, n = 8, int(round(2.99 * enc.sfreq))
    rng = np.random.default_rng(0)
    x = rng.normal(0, 50, (n_ch, n)).astype(np.float32)
    xyz = np.c_[np.linspace(-40, 40, n_ch), np.linspace(-20, 20, n_ch), np.full(n_ch, 30.0)]
    ctx = {"names": [f"C{i}" for i in range(n_ch)], "xyz": xyz}
    lines = [f"## {name}  sfreq={enc.sfreq}  输入 ({n_ch}, {n})"]
    e0 = enc.embed(x, ctx)                                 # 先跑一次（PopT 在这里建模型）
    rec, hooks = {}, []
    for root, mod in torch_modules(enc).items():
        for mname, ml in mod.named_modules():
            if isinstance(ml, torch.nn.ModuleList) and len(ml) > 0:
                key = f"{root}.{mname}"
                rec[key] = {"cls": type(ml[0]).__name__, "len": len(ml), "shapes": {}}
                for i, ch in enumerate(ml):
                    def hk(_m, _i, o, _k=key, _j=i):
                        t = first_tensor(o)
                        rec[_k]["shapes"].setdefault(_j, tuple(t.shape) if t is not None else None)
                    hooks.append(ch.register_forward_hook(hk))
    e = enc.embed(x, ctx)
    for h in hooks:
        h.remove()
    lines.append(f"- embed 输出 {e.shape}（第一次 {e0.shape}），NaN 行 {int(np.isnan(e).any(axis=1).sum())}")
    for k, v in rec.items():
        L = v["len"]
        idx = sorted({0, L // 3, L // 2, L - 1})
        sh = "; ".join(f"[{i}] {v['shapes'].get(i)}" for i in idx)
        lines.append(f"- ModuleList {k}：{L} × {v['cls']}；输出 {sh}")
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True)
    ap.add_argument("--models-dir", default=os.path.join(os.environ.get("PRJ_DATA", "data"), "models"))
    ap.add_argument("--config", default="configs/models/p206_encoders.yaml")
    a = ap.parse_args()
    enc_cfg = yaml.safe_load(open(CODE / a.config, encoding="utf-8"))
    res = {}
    for m in [x for x in a.models.split(",") if x]:
        try:
            for ln in probe(m, enc_cfg, a.models_dir):
                print(ln, flush=True)
            res[m] = "OK"
        except Exception:  # noqa: BLE001
            print(f"## {m} FAIL\n{traceback.format_exc()}", flush=True)
            res[m] = "FAIL"
    print("SUMMARY_PROBE " + " ".join(f"{k}={v}" for k, v in res.items()), flush=True)


if __name__ == "__main__":
    main()
