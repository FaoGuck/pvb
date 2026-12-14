"""F1：研究设计（12-14 第七版，E 组；Yunkai 同意把结论移到新 Fig 2 = fig2_headline.py，Fig 1 只讲设计）。

四个小图，各讲一件事，全部用真实数据：
  A  TMS：预测的是逐次试验的起伏。头像 + 线圈（右 M1）+ 左手 FDI；连续 3 次脉冲（刺激前 EEG 窗口拼接）+ 每次的 MEP；
     右侧是该被试 6 个 block、480 次试验的目标序列（漂移校正后的 log MEP）
  B  SPES：预测的是一张响应图谱的排序。fsaverage + UMCU01 真实电极，评估集里检出 N1 的记录点按幅度定大小；
     刺激间隔期 iEEG → 脉冲；右侧 6 个记录点的 CCEP（按 N1 幅度排序 = 目标）
  C  不泄漏的交叉验证：TMS 留一 block（嵌套；置换在 block 内）；SPES 按刺激对 5 折（共用电极的刺激对同折，
     UMCU01 的真实分折），观测段只取训练折刺激对的刺激间隔期；与刺激对相邻的记录点不评分
  D  同一把尺子：上限 / 平凡基线 / 经典 / 9 个模型 / 随机初始化，同一套折与读出；
     打分 = Spearman ρ，TMS 减去置换零分布均值（逐被试零分布均值的真实分布，均值 < 0）
插图：头像 = BioRender（figs/assets_biorender/tms_head.png，免费方案草稿，投稿前换出版授权版；镜像成右侧视角）；
     大脑 = figs/f1_brain.py（fsaverage + ds004080 坐标）
用法：D:/miniconda/envs/sleep_staging/python.exe -X utf8 pvb/figs/fig1_design.py
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle
from PIL import Image
from scipy import signal

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import style as S  # noqa: E402

PRJ = HERE.parents[1]
OUT = PRJ / "out"
DATA = PRJ / "data"
FW, FH = 190, 196                  # mm
STIM = "#c2185b"                   # 刺激（线圈侧、刺激对、脉冲线）；不属于预测器配色
LIGHT = "#d9d9d9"
SNIP = sorted(glob.glob(str(OUT / "runs/F1_snippets/*/DONE")))
SNIP = Path(SNIP[-1]).parent if SNIP else None
USED = {}
YA, YB, YC = FH - 1, FH - 59, FH - 118      # A、B 的顶（通栏）；C、D 的顶（并排）


# ------------------------------------------------------------------------------------------ 基本元素
def txt(ax, x, y, s, size=8, color=S.INK, **kw):
    kw.setdefault("va", "center"); kw.setdefault("ha", "left"); kw.setdefault("zorder", 9)
    ax.text(x, y, s, fontsize=size, color=color, **kw)


def head(ax, x, y, letter, title, sub=""):
    txt(ax, x, y, letter, size=S.PL, fontweight="bold", va="top")
    txt(ax, x + 5, y - 0.2, title, size=9, fontweight="bold", va="top")
    if sub:
        txt(ax, x + 5, y - 4.6, sub, color=S.INK2, va="top")


def arrow(ax, p0, p1, color=S.INK2, lw=0.8, ms=7, style="-|>"):
    ax.annotate("", xy=p1, xytext=p0, arrowprops=dict(arrowstyle=style, color=color, lw=lw, mutation_scale=ms,
                                                      shrinkA=0, shrinkB=0), zorder=6)


def hbar(ax, x0, x1, y, lab, col=S.INK, below=False):
    """横向括线 + 标签。"""
    d = -0.8 if not below else 0.8
    ax.plot([x0, x0, x1, x1], [y + d, y, y, y + d], color=col, lw=0.6, zorder=6)
    txt(ax, (x0 + x1) / 2, y + (0.5 if not below else -0.5), lab, ha="center", va="bottom" if not below else "top",
        color=col)


def bp(x, fs, lo, hi):
    b, a = signal.butter(3, [lo / (fs / 2), hi / (fs / 2)], "band")
    return signal.filtfilt(b, a, x)


def robust(y):
    y = np.asarray(y, float) - np.nanmedian(y)
    return y / (np.nanpercentile(np.abs(y), 99.5) + 1e-12)


def tw(s, size=8):
    from matplotlib.textpath import TextPath
    from matplotlib.font_manager import FontProperties
    return TextPath((0, 0), s, size=size, prop=FontProperties(family="Arial")).get_extents().width * 0.3528


def chip(ax, x, y, s, col, h=3.9, tint=0.24):
    w = tw(s) + 2.4
    ax.add_patch(FancyBboxPatch((x, y - h / 2), w, h, boxstyle=f"round,pad=0,rounding_size={h / 2}",
                                fc=to_rgba(col, tint), ec="none", zorder=5))
    txt(ax, x + w / 2, y - 0.1, s, ha="center", zorder=6)
    return x + w


# ------------------------------------------------------------------------------------------ 数据
def tms_data():
    """连续 3 次脉冲的刺激前 EEG（C4）+ MEP（左 FDI），优先用分析侧（右 M1，run-04）；没有就退回 run-03（左 M1）作草稿。"""
    run = "run-04" if SNIP is not None and (SNIP / "tms_run-04_emg.npy").exists() else "run-03"
    meta = json.loads((SNIP / "meta.json").read_text(encoding="utf-8"))[f"tms_{run}"]
    E = np.load(SNIP / f"tms_{run}_eeg.npy"); M = np.load(SNIP / f"tms_{run}_emg.npy")
    fe, fm = meta["sfreq_eeg"], meta["sfreq_emg"]
    ch = "C4" if run == "run-04" else "C3"
    emg_name = "EMG Left" if run == "run-04" else "EMG Right"
    ci, ti = meta["eeg_ch"].index(ch), meta["emg_ch"].index(emg_name)
    t = np.arange(M.shape[2]) / fm - 0.05
    w = (t >= 0.015) & (t <= 0.055)
    ptp = np.nanmax(M[:, ti, w], 1) - np.nanmin(M[:, ti, w], 1)
    ok = np.isfinite(ptp) & np.isfinite(E[:, 0, 0])
    med = np.nanmedian(ptp[ok])
    cands = [k for k in range(2, len(ptp)) if ok[k] and ok[k - 1] and ok[k - 2]]
    k = min(cands, key=lambda j: abs(ptp[j] - med))                 # 最后一个的 MEP 最接近该 run 中位数
    eeg, emg = [], []
    sel = (t >= -0.005) & (t <= 0.06)
    for j in (k - 2, k - 1, k):
        x = bp(E[j, ci, : -int(0.01 * fe)], fe, 1, 45)            # 止于脉冲前 10 ms（与分析流程一致）
        eeg.append(x[-int(4.4 * fe):])
        m_ = M[j, ti, sel].astype(float)
        m_[(t[sel] > -0.001) & (t[sel] < 0.008)] = np.nan          # TMS 伪迹留空
        emg.append(m_ - np.nanmedian(m_[:20]))
    USED["tms"] = f"真实：{meta['file']} 第 {k - 1}–{k + 1} 个脉冲，{ch}、{emg_name}，MEP {np.round(ptp[k - 2:k + 1])} µV"
    if run != "run-04":
        USED["tms"] += "（草稿：run-03 是左 M1，不在分析侧；等 pvb-f1-snippets-3）"
    return dict(run=run, k=k, eeg=eeg, emg=emg, ptp=ptp[k - 2:k + 1], ch=ch)


def tms_targets():
    """CON001 分析用的 6 个 block、480 次试验的目标序列（mep_resid = 漂移校正后的 log MEP）。"""
    t = pd.read_parquet(DATA / "t1/d4/targets/sub-CON001_trials.parquet")
    e = pd.read_parquet(DATA / "interim/d4/epochs_pre/sub-CON001_trials.parquet")
    blocks = e.drop_duplicates("run").sort_values("block")[["run", "block"]]
    t = t.merge(blocks, on="run").sort_values(["block", "trial"]).reset_index(drop=True)
    keep = (t["valid"] & ~t["rej_mep_mad"].astype(bool)).to_numpy()
    return t, keep


def ccep_sites():
    z = np.load(sorted(glob.glob(str(DATA / "t2/d5/ccep_labels/sub-ccepAgeUMCU01/*run-061233_ccep.npz")))[0])
    pi = list(z["stim_pairs"]).index("F55-F56")
    tt = z["tt"]
    lab = pd.read_parquet(DATA / "t2/d5/ccep_labels/sub-ccepAgeUMCU01_labels.parquet")
    r = lab[lab["run_id"].str.endswith("061233") & (lab["stim_pair"] == "F55-F56")].set_index("channel")
    js = json.loads((OUT / "figs/assets_f1/brain_umcu01.json").read_text(encoding="utf-8"))
    out = []
    for ch in js["resp_uv"]:
        y = z["avg"][pi, list(z["channels"]).index(ch)].astype(float)
        y = y - np.median(y[(tt > -0.2) & (tt < -0.01)])
        out.append(dict(ch=ch, y=y, amp=float(r.loc[ch, "winmin_uv"]), lat=float(r.loc[ch, "n1_latency_ms"]) / 1000))
    USED["ccep"] = "真实：UMCU01 run-061233 F55-F56，评估集里检出 N1 的 6 个记录点：" + \
        ", ".join(f"{o['ch']} {o['amp']:.0f}" for o in sorted(out, key=lambda o: o["amp"]))
    return tt, out


def ieeg_pre():
    meta = json.loads((SNIP / "meta.json").read_text(encoding="utf-8"))["spes"]
    X = np.load(SNIP / "spes_F55-F56.npy")
    fs = meta["sfreq"]; ci = meta["channels"].index("F54")
    return bp(X[1, ci, : int(3.0 * fs)].astype(float), fs, 1, 45)[-int(2.5 * fs):]


# ------------------------------------------------------------------------------------------ A
def tms_art(ax, x0, y0, w):
    bio = HERE / "assets_biorender" / "tms_head.png"
    im = np.asarray(Image.open(bio))[:, ::-1]                       # 镜像：右侧视角（右 M1、左手）
    h = w * im.shape[0] / im.shape[1]
    ax.imshow(im, extent=[x0, x0 + w, y0, y0 + h], zorder=3, interpolation="lanczos")
    USED["art"] = "BioRender（镜像）：" + str(bio)

    def mm(px, py):                                                  # 原图（镜像前）像素 → mm
        return x0 + (im.shape[1] - px) / im.shape[1] * w, y0 + h - py / im.shape[0] * h
    e1, e2 = mm(458, 418), mm(480, 356)
    for e in (e1, e2):
        ax.add_patch(Circle(e, 0.6, fc=S.INK, ec="white", lw=0.3, zorder=6))
    end = mm(560, 590)
    for e in (e1, e2):
        ax.plot([e[0], end[0]], [e[1], end[1]], color=S.INK2, lw=0.5, zorder=5)
    return mm


def panel_a(ax, fig):
    y0 = YA
    head(ax, 1, y0, "A", "TMS → MEP: predict trial-to-trial fluctuations",
         "TMS-1 (n = 20), TMS-2 (n = 12); one TMS-2 participant shown")
    mm = tms_art(ax, 0.5, y0 - 48, 31)
    txt(ax, 1.0, y0 - 11.5, "Coil over right M1", va="top")
    cx, cy = mm(240, 120)
    ax.plot([8.0, cx], [y0 - 14.6, cy + 0.8], color=S.INK2, lw=0.5, zorder=8)
    txt(ax, 21.0, y0 - 49.5, "EMG:\nleft FDI", va="top", color=S.INK2, linespacing=1.1)
    d = tms_data()
    xa, xb = 36.0, 122.0
    yt = y0 - 23.0
    seg = (xb - xa) / 3
    wpre = seg * 4.4 / 5.0
    allm = np.concatenate(d["emg"])
    for i, x in enumerate(d["eeg"]):
        xs = xa + i * seg
        ax.add_patch(Rectangle((xs, yt - 5.5), wpre, 11, fc=S.GRID if i == 2 else "#f4f4f4", ec="none", zorder=1))
        ax.plot(np.linspace(xs, xs + wpre, len(x)), yt + 4.6 * np.clip(robust(x), -1.1, 1.1), color=S.INK, lw=0.45,
                zorder=4)
        xp = xs + wpre + 1.2
        ax.plot([xp, xp], [yt - 7.0, yt + 7.0], color=STIM, lw=1.0, zorder=6)
        bx, by, bw, bh = xp - 7.0, yt - 22.0, 12.0, 9.0                 # MEP 小窗（时间展开）
        ax.plot([xp, xp], [yt - 7.0, by + bh], color=STIM, lw=0.4, ls=(0, (1.2, 1.2)), zorder=4)
        m_ = d["emg"][i]
        amp = (bh / 2 - 0.4) / np.nanmax(np.abs(allm))
        ax.add_patch(Rectangle((bx, by), bw, bh, fc="white", ec=LIGHT, lw=0.5, zorder=3))
        ax.plot(np.linspace(bx, bx + bw, len(m_)), by + bh / 2 + m_ * amp, color=S.INK, lw=0.6, zorder=5)
        txt(ax, bx + bw + 0.8, by + bh / 2, f"{d['ptp'][i] / 1000:.1f} mV", va="center")
    xe = xa + 2 * seg + wpre
    hbar(ax, xe - wpre * 4 / 4.4, xe, yt + 7.0, "4 s")
    hbar(ax, xe - wpre * 1 / 4.4, xe, yt - 6.8, "1 s", below=True)
    txt(ax, xa, yt + 11.0, f"Pre-stimulus EEG ({d['ch']}) before three consecutive pulses", va="bottom")
    txt(ax, xa, yt + 7.0, "input: 1-s or 4-s window", va="bottom", color=S.INK2)
    txt(ax, xa, yt - 26.5, "MEP per pulse (hand EMG, 0–60 ms)", va="top", color=S.INK2)
    # 右：目标序列（6 个 block，480 次）
    t, keep = tms_targets()
    axs = fig.add_axes([146 / FW, (y0 - 47) / FH, 42 / FW, 31 / FH])
    xx = np.arange(len(t))
    blk = t["block"].to_numpy()
    for b in range(6):
        idx = np.flatnonzero(blk == b)
        if b % 2 == 0:
            axs.axvspan(idx[0] - 0.5, idx[-1] + 0.5, color="#f0f1f3", lw=0, zorder=0)
        axs.text(idx.mean(), -0.06, f"{b + 1}", transform=axs.get_xaxis_transform(), ha="center", va="top",
                 fontsize=8, color=S.INK2)
    yv = t["mep_resid"].to_numpy(float)
    axs.scatter(xx[keep], yv[keep], s=1.5, color="#8a8a8a", lw=0, zorder=2)
    if d["run"] == "run-04":
        r0 = np.flatnonzero(t["run"].to_numpy() == "async4ms_04")
        for j in (d["k"] - 2, d["k"] - 1, d["k"]):
            axs.scatter([r0[j]], [yv[r0[j]]], s=12, color=S.INK, lw=0, zorder=4)
    axs.axhline(0, color=S.INK2, lw=0.5, ls=(0, (2, 2)))
    axs.set_xlim(-5, len(t) + 5)
    axs.set_xticks([])
    axs.set_ylabel("log MEP", labelpad=1)
    axs.spines["bottom"].set_visible(False)
    txt(ax, 146, y0 - 51.5, "Block (480 trials, detrended)", va="top", color=S.INK2)
    txt(ax, 137, y0 - 12.0, "Target: single-trial MEP amplitude", va="bottom")


# ------------------------------------------------------------------------------------------ B
def brain_art(ax, x0, y0, w):
    im = np.asarray(Image.open(OUT / "figs/assets_f1/brain_umcu01.png"))
    js = json.loads((OUT / "figs/assets_f1/brain_umcu01.json").read_text(encoding="utf-8"))
    a = im[..., 3] > 0
    r0, r1 = np.flatnonzero(a.any(1))[[0, -1]]; c0, c1 = np.flatnonzero(a.any(0))[[0, -1]]
    im = im[r0:r1 + 1, c0:c1 + 1]
    h = w * im.shape[0] / im.shape[1]
    ax.imshow(im, extent=[x0, x0 + w, y0, y0 + h], zorder=3, interpolation="lanczos")

    def mm(p):
        return x0 + (p[0] - c0) / im.shape[1] * w, y0 + h - (p[1] - r0) / im.shape[0] * h
    return [mm(p) for p in js["stim"]], {k: mm(v) for k, v in js["resp"].items()}, h


def panel_b(ax):
    y0 = YB
    head(ax, 1, y0, "B", "SPES → CCEP: predict which sites respond most",
         "UMCU (n = 73); Mayo (n = 11, external); one UMCU patient shown")
    yb = y0 - 46
    stim, resp, h = brain_art(ax, 1.0, yb, 37)
    sx, sy = np.mean(stim, 0)
    txt(ax, 17, yb + h + 1.0, "Stimulated pair", va="bottom")
    ax.plot([24, sx], [yb + h + 0.9, sy + 0.9], color=STIM, lw=0.6, zorder=8)
    tt, sites = ccep_sites()
    order = sorted(sites, key=lambda s_: s_["amp"])                 # 最负（最大）在前
    for rk, s_ in enumerate(order, 1):
        px, py = resp[s_["ch"]]
        dx, dy = {1: (-2.4, 1.4), 2: (1.6, 1.8), 3: (-0.8, -2.4), 4: (2.2, -1.2), 5: (-2.2, -1.6), 6: (-2.2, 1.4)}[rk]
        txt(ax, px + dx, py + dy, str(rk), ha="center", va="center", fontweight="bold")
    txt(ax, 1.5, yb - 1.2, "Dot size: N1 amplitude at scored sites;\ngray: other contacts", va="top",
        color=S.INK2, linespacing=1.1)
    xa, xe, xp = 44.0, 64.0, 69.0
    yt = y0 - 26.0
    ax.add_patch(Rectangle((xa, yt - 5.5), xe - xa, 11, fc=S.GRID, ec="none", zorder=1))
    v = ieeg_pre()
    ax.plot(np.linspace(xa, xe, len(v)), yt + 4.6 * np.clip(robust(v), -1.1, 1.1), color=S.INK, lw=0.45, zorder=4)
    xm = (xe + xp) / 2
    ax.plot([xe + 0.3, xp - 0.3], [yt, yt], color=S.INK2, lw=0.5, ls=(0, (1.2, 1.2)), zorder=4)
    for dx in (-0.55, 0.55):
        ax.plot([xm + dx - 0.6, xm + dx + 0.6], [yt - 1.4, yt + 1.4], color=S.INK, lw=0.7, zorder=6)
    ax.plot([xp, xp], [yt - 7.0, yt + 7.0], color=STIM, lw=1.0, zorder=6)
    txt(ax, xp, yt - 8.0, "Pulse", ha="center", va="top")
    txt(ax, xa, yt + 11.0, "Inter-stimulus iEEG", va="bottom")
    txt(ax, xa, yt + 7.0, "input: training-fold pairs", va="bottom", color=S.INK2)
    hbar(ax, xa, xa + (xe - xa) / 2.5, yt - 6.8, "1 s", below=True)
    arrow(ax, (xp + 1.2, yt), (xp + 6.5, yt))
    # 右：6 个记录点的 CCEP，按 N1 排序
    x0, x1 = 79.0, 189.0
    n = len(order)
    pw = (x1 - x0) / n
    sel = (tt >= 0) & (tt <= 0.3)
    big = max(abs(s_["amp"]) for s_ in order)
    base = yt + 4.0
    for i, s_ in enumerate(order):
        bx = x0 + i * pw + 0.6
        bw_ = pw - 3.2
        y = s_["y"][sel].copy()
        y[tt[sel] < 0.009] = np.nan
        yy = np.clip(y, -1.1 * big, 0.6 * big) * (13.0 / big)
        ax.plot(np.linspace(bx, bx + bw_, len(y)), base + yy, color=S.INK, lw=0.6, zorder=5)
        ax.plot([bx, bx], [base - 15.5, base + 3.0], color=STIM, lw=0.6, zorder=4)
        k = int(np.nanargmin(np.where(np.abs(tt[sel] - s_["lat"]) < 0.004, yy, np.nan)))
        xk = bx + k / len(y) * bw_
        ax.plot(xk + 1.3, base + yy[k], marker=">", ms=0, color=S.INK, zorder=6)
        ax.plot(xk, base + yy[k] - 1.1, marker="^", ms=3.0, color=S.INK, zorder=6)
        txt(ax, bx + 1.2, base + 6.0, f"{i + 1}", fontweight="bold", va="center")
        txt(ax, bx + 4.2, base + 6.0, s_["ch"], va="center", color=S.INK2)
        txt(ax, bx + bw_ / 2, base - 17.0, f"{abs(s_['amp']) / 1000:.2f} mV", ha="center", va="top")
    txt(ax, x0 + 0.6, base + 10.5, "CCEP at each scored site (mean of 10 pulses, 0–300 ms; ▲ N1)", va="bottom")
    ya = yb + 1.2
    arrow(ax, (x0 + 0.6, ya), (x1 - 1, ya), color=S.INK2, lw=0.6)
    txt(ax, x0 + 0.6, ya - 1.4, "Target: rank of N1 amplitude across sites (1 = largest)", va="top")


# ------------------------------------------------------------------------------------------ C
def panel_c(ax):
    y0 = YC
    head(ax, 1, y0, "C", "Cross-validation without leakage")
    yt = y0 - 13.0
    txt(ax, 2, yt + 3.6, "TMS: leave one block out, within each participant", va="bottom")
    bx0, bw, bh, gap = 2.0, 11.0, 2.6, 1.0
    for f in range(3):
        yy = yt - f * 3.8
        for b in range(6):
            ax.add_patch(Rectangle((bx0 + b * (bw + gap), yy - bh / 2), bw, bh, fc=S.INK if b == f else "#cfcfcf",
                                   ec="none", zorder=4))
        txt(ax, bx0 + 6 * (bw + gap) + 0.6, yy, f"fold {f + 1}" if f < 2 else "… 6 folds", va="center",
            color=S.INK2)
    fj = json.loads((OUT / "figs/assets_f1/umcu01_folds.json").read_text(encoding="utf-8"))
    pairs, fold, comp = fj["pairs"], fj["fold"], fj["comp"]
    ys = y0 - 33.0
    txt(ax, 2, ys + 3.4, f"SPES: {len(pairs)} stimulation pairs in 5 folds (one patient)", va="bottom")
    groups = {}
    for p in pairs:
        groups.setdefault(comp[p], []).append(p)
    gl = sorted(groups.values(), key=lambda g: (fold[g[0]], -len(g)))
    x, s_, g_ = 2.0, 2.8, 0.5
    yy = ys
    for g in gl:
        w = len(g) * (s_ + g_)
        if x + w > 92.0:
            x, yy = 2.0, yy - 4.8
        test = fold[g[0]] == 0
        for j, p in enumerate(g):
            ax.add_patch(Rectangle((x + j * (s_ + g_), yy - s_ / 2), s_, s_, fc=S.INK if test else "#cfcfcf",
                                   ec=STIM if p == "F55-F56" else "none", lw=1.0, zorder=4))
        x += w + 1.6
    yl = yy - 6.0
    ax.add_patch(Rectangle((2, yl - 1.0), 2.0, 2.0, fc=S.INK, ec="none"))
    txt(ax, 4.8, yl, "test fold: scored", va="center")
    ax.add_patch(Rectangle((38, yl - 1.0), 2.0, 2.0, fc="#cfcfcf", ec="none"))
    txt(ax, 40.8, yl, "training folds: iEEG input", va="center")


# ------------------------------------------------------------------------------------------ D
def panel_d(ax, fig):
    x0 = 97.0
    y0 = YC
    head(ax, x0, y0, "D", "Every predictor: same folds, same readout")
    rows = [
        ("Ceiling", S.C["ceiling"], ["Split-half reliability (SPES)", "Shared-state reference (TMS)"]),
        ("Pretrained foundation models", S.C["model"], ["REVE", "LaBraM", "CBraMod", "BrainBERT", "PopT",
                                                        "MVPFormer-S", "MVPFormer-M", "Chronos", "MOMENT"]),
        ("Random initialization", S.C["random"], ["Same 9 models, random weights"]),
        ("Classical features", S.C["classical"], ["Band power (TMS)", "Connectivity (SPES)"]),
        ("Trivial baselines", S.C["trivial"], ["Previous MEP", "Distance", "Receiver prior"]),
    ]
    y = y0 - 8.0                 # 与 C 的 “TMS: leave one block out” 行对齐
    xr = x0 + 2.0
    ytop = y + 1.5
    for name, col, items in rows:
        ax.add_patch(Rectangle((xr, y - 1.2), 1.0, 2.4, fc=col, ec="none", zorder=5))
        txt(ax, xr + 1.8, y, name, va="center", color=S.INK2)
        y -= 4.0
        x = xr
        for it in items:
            if x + tw(it) + 2.4 > x0 + 92.5:
                x, y = xr, y - 4.3
            x = chip(ax, x, y, it, col) + 0.7
        y -= 3.9
    # 置换零分布均值（真实，TMS 逐被试）：只画图
    n = pd.read_csv(OUT / "summary/f7_t1_nullmean.csv")
    n = n[n["target"] == "y_cont"]
    axn = fig.add_axes([(x0 + 4) / FW, 13.0 / FH, 84 / FW, 12 / FH])
    bins = np.linspace(-0.1, 0.02, 25)
    for ds, col, lab, ht in (("D1", "#b5b5b5", "TMS-1", "stepfilled"), ("D4", S.INK, "TMS-2", "step")):
        v = n[n["ds"] == ds]["mean"].to_numpy(float)
        axn.hist(v, bins=bins, color=col, label=f"{lab} (n = {len(v)})", histtype=ht, lw=1.0)
    axn.axvline(0, ymax=0.5, color=S.INK2, lw=0.8, ls=(0, (2, 2)))
    axn.set_xlim(-0.105, 0.025)
    axn.set_xticks([-0.1, -0.075, -0.05, -0.025, 0])
    axn.set_xticklabels(["−0.1", "−0.075", "−0.05", "−0.025", "0"])
    axn.set_yticks([])
    axn.spines["left"].set_visible(False)
    axn.set_xlabel("TMS chance level: permutation-null mean ρ per participant", labelpad=1)
    axn.legend(frameon=False, loc="upper right", handlelength=1.0, borderaxespad=0, ncol=1, handletextpad=0.3,
               bbox_to_anchor=(1.0, 1.15), labelspacing=0.25)


def main():
    S.setup_large()
    fig = plt.figure(figsize=(FW * S.MM, FH * S.MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, FW); ax.set_ylim(0, FH); ax.axis("off")
    panel_a(ax, fig)
    ax.plot([2, FW - 2], [YB + 2.5, YB + 2.5], color=S.GRID, lw=0.8)
    panel_b(ax)
    ax.plot([2, FW - 2], [YC + 2.5, YC + 2.5], color=S.GRID, lw=0.8)
    panel_c(ax)
    ax.plot([95, 95], [3, YC - 1], color=S.GRID, lw=0.8)
    panel_d(ax, fig)
    S.save(fig, "F1_design")
    with mpl.rc_context({"svg.fonttype": "none"}):
        fig.savefig(S.OUT / "F1_design.svg", bbox_inches="tight", pad_inches=0.02)
    for k, v in USED.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
