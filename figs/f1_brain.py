"""Fig 1B 的大脑插图：fsaverage 左半球外侧面 + UMCU01 的真实 ECoG 电极（ds004080 electrodes.tsv，fsaverage 坐标）。

不是生成式 AI：表面 = FreeSurfer fsaverage（MNE fetch_fsaverage，放在 proj_PVB/data/mne/），电极 = 数据集自带坐标。
电极已投影到 pial 表面（到最近顶点距离 = 0）；为了好看，画在 pial_semi_inflated 上的同一顶点（fsaverage 各表面顶点一一对应）。
输出：out/figs/assets_f1/brain_umcu01.png（透明背景）+ brain_umcu01.json（刺激对 / 记录点 / 其余电极的像素坐标，供 fig1_design.py 标注）
用法：D:/miniconda/envs/sleep_staging/python.exe -X utf8 pvb/figs/f1_brain.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

PRJ = Path(__file__).resolve().parents[2]
SURF = PRJ / "data/mne/fsaverage/surf"
ELEC = PRJ / "data/raw/ds004080/sub-ccepAgeUMCU01/ses-1/ieeg/sub-ccepAgeUMCU01_ses-1_electrodes.tsv"
OUTD = PRJ / "out/figs/assets_f1"
STIM, REC = ("F55", "F56"), "F54"
STIM_COL = "#c2185b"


def read_surf(p):
    """FreeSurfer 三角面文件（不依赖 nibabel）。"""
    with open(p, "rb") as f:
        assert f.read(3) == b"\xff\xff\xfe"
        f.readline(); f.readline()
        nv, nf = np.frombuffer(f.read(8), ">i4")
        v = np.frombuffer(f.read(nv * 12), ">f4").reshape(nv, 3).astype(float)
        fa = np.frombuffer(f.read(nf * 12), ">i4").reshape(nf, 3)
    return v, fa


def read_curv(p):
    with open(p, "rb") as f:
        assert f.read(3) == b"\xff\xff\xff"
        nv, _nf, _vpv = np.frombuffer(f.read(12), ">i4")
        return np.frombuffer(f.read(nv * 4), ">f4")


def main():
    import pyvista as pv
    from scipy.spatial import cKDTree
    pv.OFF_SCREEN = True
    vp, _ = read_surf(SURF / "lh.pial")
    v, f = read_surf(SURF / "lh.pial_semi_inflated")
    sulc = read_curv(SURF / "lh.sulc")
    e = pd.read_csv(ELEC, sep="\t").dropna(subset=["x"]).reset_index(drop=True)
    d, vid = cKDTree(vp).query(e[["x", "y", "z"]].values)
    assert np.median(d) < 0.5, d
    nrm = pv.PolyData(v, np.hstack([np.full((len(f), 1), 3), f]).ravel()).compute_normals(point_normals=True)
    P = v[vid] + 1.2 * nrm.point_data["Normals"][vid]          # 沿法向往外 1.2 mm，避免陷进表面
    mesh = nrm
    g = np.clip(195 - 45 * np.tanh(sulc * 1.5), 0, 255)       # 沟深 → 灰度
    mesh.point_data["c"] = np.repeat(g[:, None], 3, 1).astype(np.uint8)

    p = pv.Plotter(window_size=(1800, 1350))
    p.set_background("white")
    p.add_mesh(mesh, scalars="c", rgb=True, smooth_shading=True, specular=0.1, ambient=0.3, diffuse=0.75)
    names = e["name"].astype(str).str.upper().values
    # 12-14：响应点按 N1 幅度（评估集里检出 N1 的记录点，刺激对 F55-F56，run-061233）定大小；其余触点浅灰小点
    resp = {"F63": -1641.4, "F64": -744.4, "F54": -502.6, "PT48": -309.6, "F62": -225.1, "F53": -181.5}
    other = ~np.isin(names, list(STIM) + list(resp))
    p.add_points(P[other], color="#8a8a8a", point_size=11, render_points_as_spheres=True)
    p.add_points(P[np.isin(names, STIM)], color=STIM_COL, point_size=30, render_points_as_spheres=True)
    for nm, a_ in resp.items():
        sz = 16 + 22 * (np.log(-a_) - np.log(150)) / (np.log(1700) - np.log(150))
        p.add_points(P[names == nm], color="#111111", point_size=float(sz), render_points_as_spheres=True)
    p.camera_position = "yz"
    p.camera.azimuth = 180
    p.camera.zoom(1.45)
    OUTD.mkdir(parents=True, exist_ok=True)
    p.screenshot(str(OUTD / "brain_umcu01.png"), transparent_background=True)

    # 像素坐标（左上原点）
    ren = p.renderer
    W, H = p.window_size

    def px(x):
        ren.SetWorldPoint(*x, 1.0); ren.WorldToDisplay()
        dx, dy, _ = ren.GetDisplayPoint()
        return [dx, H - dy]
    js = dict(size=[W, H], stim=[px(P[names == s_][0]) for s_ in STIM], rec=px(P[names == REC][0]),
              resp={nm: px(P[names == nm][0]) for nm in resp}, resp_uv=resp,
              note="ds004080 sub-ccepAgeUMCU01; fsaverage pial_semi_inflated, left lateral; resp = N1 (µV) for F55-F56")
    (OUTD / "brain_umcu01.json").write_text(json.dumps(js, indent=1), encoding="utf-8")
    print("saved", OUTD / "brain_umcu01.png", js)


if __name__ == "__main__":
    main()
