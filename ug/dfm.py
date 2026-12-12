"""Depth from motion (dense optical flow triangulation).

A second, independent dense method.  Dense optical flow is computed between
two posed views in both directions; every pixel then gives a correspondence
that is triangulated with the known relative orientation.  Forward-backward
flow consistency, the epipolar constraint and the depth range remove
outliers.  The result is a depth map and a colour point cloud, useful for
validation and for image pairs with weak texture where window matching can
fail.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable

import cv2
import numpy as np

from .camera import Camera, CameraModel
from .geo import triangulate_two


@dataclass
class DFMConfig:
    work_width: int = 720
    max_depth: float = 200.0
    min_depth: float = 0.05
    fb_tolerance: float = 2.0       # pixels
    epipolar_tolerance: float = 3.0  # pixels
    max_points: int = 400000
    verbose: Callable[[str], None] | None = None


def _flow(gray_a: np.ndarray, gray_b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Bidirectional dense flow (DIS with a Farneback fallback)."""
    def one(a, b):
        try:
            dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
            return dis.calc(a, b, None)
        except Exception:
            return cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 4, 21, 4, 7, 1.5, 0)

    a8 = (np.clip(gray_a, 0, 1) * 255).astype(np.uint8)
    b8 = (np.clip(gray_b, 0, 1) * 255).astype(np.uint8)
    fwd = one(a8, b8)
    bwd = one(b8, a8)
    return fwd, bwd


def depth_from_motion(img_a: np.ndarray, img_b: np.ndarray,
                      cam_a: Camera, cam_b: Camera,
                      cfg: DFMConfig | None = None) -> dict:
    """Depth map of view A from dense flow to view B."""
    cfg = cfg or DFMConfig()
    log = cfg.verbose or (lambda s: None)
    t0 = time.time()
    s = min(1.0, cfg.work_width / float(img_a.shape[1]))
    if s < 1.0:
        size = (int(round(img_a.shape[1] * s)), int(round(img_a.shape[0] * s)))
        img_a = cv2.resize(img_a, size, interpolation=cv2.INTER_AREA)
        img_b = cv2.resize(img_b, size, interpolation=cv2.INTER_AREA)
    ga = cv2.cvtColor(img_a, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    gb = cv2.cvtColor(img_b, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    H, W = ga.shape
    fwd, bwd = _flow(ga, gb)

    jj, ii = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    pa = np.stack([jj, ii], axis=-1).reshape(-1, 2)
    flow = fwd.reshape(-1, 2)
    pb = pa + flow
    # forward-backward consistency
    pb_round = np.clip(np.round(pb), [0, 0], [W - 1, H - 1]).astype(np.int32)
    back = bwd[pb_round[:, 1], pb_round[:, 0]]
    err = np.linalg.norm(flow + back, axis=1)
    inside = (pb[:, 0] > 1) & (pb[:, 0] < W - 2) & (pb[:, 1] > 1) & (pb[:, 1] < H - 2)
    good = inside & (err < cfg.fb_tolerance)

    # cameras at the working resolution
    def scaled(cam: Camera) -> Camera:
        m = cam.model.scaled(s) if s < 1.0 else cam.model.copy()
        return Camera(R=cam.R, t=cam.t, model=m, name=cam.name)

    ca, cb = scaled(cam_a), scaled(cam_b)
    rays_a = ca.model.pixel_rays(pa)
    rays_b = cb.model.pixel_rays(pb)
    dirs_a = rays_a @ ca.R
    dirs_b = rays_b @ cb.R

    Ca, Cb = ca.center, cb.center
    X = np.zeros((len(pa), 3))
    za = np.zeros(len(pa))
    idx = np.nonzero(good)[0]
    # triangulate all valid pixels (midpoint method, vectorised)
    d1 = dirs_a[idx]
    d2 = dirs_b[idx]
    b = np.sum(d1 * d2, axis=1)
    det = 1.0 - b * b
    w0 = Cb[None, :] - Ca[None, :]
    a1 = np.sum(d1 * w0, axis=1)
    c1 = np.sum(d2 * w0, axis=1)
    ok = np.abs(det) > 1e-8
    s1 = np.zeros(len(idx))
    s2 = np.zeros(len(idx))
    s1[ok] = (a1[ok] - b[ok] * c1[ok]) / det[ok]
    s2[ok] = (a1[ok] * b[ok] - c1[ok]) / det[ok]
    Xidx = Ca[None, :] + s1[:, None] * d1
    # depth along the optical axis of A
    zc = np.sum((Xidx - Ca[None, :]) * ca.view_dir[None, :], axis=1)
    valid = ok & (s1 > cfg.min_depth) & (s1 < cfg.max_depth) & (s2 > 0)
    # epipolar check with the fundamental matrix derived from the poses
    R = cb.R @ ca.R.T
    t = cb.t - R @ ca.t
    tx = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]])
    E = tx @ R
    na = ca.model.normalize(pa[idx])
    nb = cb.model.normalize(pb[idx])
    pa_h = np.concatenate([na, np.ones((len(na), 1))], axis=1)
    pb_h = np.concatenate([nb, np.ones((len(nb), 1))], axis=1)
    lines = pa_h @ E.T
    num = np.abs(np.sum(pb_h * lines, axis=1))
    den = np.sqrt(np.maximum(lines[:, 0] ** 2 + lines[:, 1] ** 2, 1e-12))
    epi_px = num / den * ca.model.f
    valid &= epi_px < cfg.epipolar_tolerance

    keep = idx[valid]
    depth = np.zeros(H * W, np.float32)
    depth[keep] = s1[valid].astype(np.float32)
    depth = depth.reshape(H, W)
    Xout = Xidx[valid]
    colors = img_a.reshape(-1, 3)[keep]
    # subsample for the cloud
    step = max(1, len(Xout) // cfg.max_points)
    cloud = {"points": Xout[::step], "colors": colors[::step],
             "pixels": pa[keep][::step], "depth": zc[valid][::step]}
    stats = {
        "valid_fraction": float(np.mean(depth > 0)),
        "median_depth": float(np.median(depth[depth > 0])) if np.any(depth > 0) else 0.0,
        "points": int(len(cloud["points"])),
        "seconds": round(time.time() - t0, 2),
    }
    log(f"depth-from-motion: {stats['valid_fraction'] * 100:.1f}% valid pixels, "
        f"{stats['points']} points")
    return {"depth": depth, "cloud": cloud, "stats": stats, "scale": s,
            "camera_a": ca, "camera_b": cb}
