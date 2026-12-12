"""Dense multi-view stereo by hierarchical plane-sweep matching.

The algorithm runs three stages per reference view:

1. **Coarse plane sweep** at reduced resolution.  Planes are sampled
   uniformly in inverse depth (disparity), which is the correct sampling
   for perspective cameras.  The matching cost is 1 - NCC, averaged over
   the neighbouring views, and every view is warped by the exact plane
   homography  H = K_n (R + t n^T / Z) K_r^-1.
2. **Per-pixel refinement** at full resolution.  Because the coarse
   depthes are already close, each pixel is refined along its own ray with
   a local warp built by projecting every pixel into the neighbours.
   Two passes narrow the search step by a factor of six each time, and a
   parabola fit gives sub-pixel depth.
3. **Fusion**: left-right consistency, cost/margin/texture tests, a median
   filter, then voxel-hash fusion into one coloured point cloud and a
   welded triangle mesh.

All images are first undistorted, so the pinhole model is exact.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Callable

import cv2
import numpy as np

from . import gpu as gpu_mod, memory as memory_mod
from .camera import Camera, CameraModel


# ----------------------------------------------------------------------------
# Configuration / result
# ----------------------------------------------------------------------------

@dataclass
class MVSConfig:
    max_width: int = 1280
    coarse_scale: float = 0.25
    coarse_planes: int = 96
    mid_scale: float = 0.5        # second sweep level (0 = off)
    mid_planes: int = 48
    refine_offsets: int = 3
    refine_passes: int = 2
    refine_step_div: float = 6.0
    n_neighbors: int = 3
    lr_neighbors: int = 4
    ncc_coarse: int = 7
    ncc_fine: int = 7
    max_cost: float = 0.5
    min_texture: float = 3e-5
    min_confidence: float = 0.0
    exposure_compensation: bool = True
    slant_refine: bool = False    # plane-aware patch refinement (needs mid_scale)
    slant_strength: float = 0.6
    lr_tol: float = 0.05
    voxel_fraction: float = 0.0012
    max_points: int = 1_500_000
    mesh_stride: int = 3
    build_mesh: bool = True
    threads: int = 8
    gpu: str = "auto"          # auto | on | off for the dense kernels
    verbose: Callable[[str], None] | None = None
    progress: Callable[[float], None] | None = None   # 0..1 of this stage


@dataclass
class DenseResult:
    points: np.ndarray              # (N,3) world
    colors: np.ndarray              # (N,3) uint8
    normals: np.ndarray             # (N,3) float32
    vertices: np.ndarray | None     # mesh vertices
    faces: np.ndarray | None
    vertex_colors: np.ndarray | None
    depths: dict[int, np.ndarray]   # image index -> inverse depth (H,W), 0 invalid
    work_cams: dict[int, Camera]
    work_model: CameraModel
    work_images: dict[int, np.ndarray]
    views: list[int]
    stats: dict


# ----------------------------------------------------------------------------
# Image preparation (undistortion + resize)
# ----------------------------------------------------------------------------

def prepare_views(images: dict[int, np.ndarray], cameras: dict[int, Camera],
                  model: CameraModel, max_width: int = 1280):
    """Undistort every view and scale it to a common working resolution."""
    w0, h0 = model.width, model.height
    if w0 <= 0 or h0 <= 0:
        h0, w0 = images[next(iter(images))].shape[:2]
    scale = min(1.0, max_width / float(w0))
    nw, nh = int(round(w0 * scale)), int(round(h0 * scale))
    K = np.array([[model.f, 0, model.cx], [0, model.f, model.cy], [0, 0, 1]], np.float64)
    newK = np.array([[model.f * scale, 0, (model.cx + 0.5) * scale - 0.5],
                     [0, model.f * scale, (model.cy + 0.5) * scale - 0.5],
                     [0, 0, 1]], np.float64)
    dist = np.array([model.k1, 0.0, 0.0, 0.0, 0.0], np.float64)
    mapx, mapy = cv2.initUndistortRectifyMap(K, dist, None, newK, (nw, nh), cv2.CV_32FC1)
    work_images = {}
    work_cams = {}
    wm = model.copy(f=newK[0, 0], cx=newK[0, 2], cy=newK[1, 2], k1=0.0,
                    width=nw, height=nh)
    for i, img in images.items():
        h, w = img.shape[:2]
        if (w, h) != (nw, nh) and scale != 1.0 or model.k1 != 0.0:
            img = cv2.remap(img, mapx, mapy, cv2.INTER_LINEAR)
        elif (w, h) != (nw, nh):
            img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
        work_images[i] = img
        c = cameras[i]
        work_cams[i] = Camera(R=c.R, t=c.t, model=wm, name=c.name)
    return work_images, work_cams, wm, scale


def _exposure_gains(work_images: dict[int, np.ndarray]) -> dict[int, float]:
    """Per-view colour gain that matches the first view.

    Only the fused colours are corrected.  The matching itself uses NCC,
    which already ignores a gain and an offset, and changing the pixels
    before matching only lowers the local contrast on this test data.
    """
    stats = {}
    for i, img in work_images.items():
        g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        stats[i] = (float(np.mean(g)), float(np.std(g)) + 1e-6)
    ref_i = next(iter(work_images))
    ref_s = stats[ref_i][1]
    return {i: float(np.clip(ref_s / s, 0.75, 1.33))
            for i, (_m, s) in stats.items()}


# ----------------------------------------------------------------------------
# Small utilities
# ----------------------------------------------------------------------------

def _gray(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0


def _ncc_stats(ref: np.ndarray, win: int):
    """Box statistics of the reference image, computed once per level."""
    mu = cv2.boxFilter(ref, -1, (win, win), normalize=True, borderType=cv2.BORDER_REFLECT)
    ref2 = ref * ref
    mu2 = cv2.boxFilter(ref2, -1, (win, win), normalize=True, borderType=cv2.BORDER_REFLECT)
    var = np.maximum(mu2 - mu * mu, 0.0)
    return mu, var


def _ncc(ref, ref_mu, ref_var, warped, valid, win):
    """Normalised cross-correlation between ref and a warped neighbour."""
    mu_b = cv2.boxFilter(warped, -1, (win, win), normalize=True, borderType=cv2.BORDER_REFLECT)
    cov = cv2.boxFilter(ref * warped, -1, (win, win), normalize=True,
                        borderType=cv2.BORDER_REFLECT) - ref_mu * mu_b
    mu2b = cv2.boxFilter(warped * warped, -1, (win, win), normalize=True,
                         borderType=cv2.BORDER_REFLECT)
    var_b = np.maximum(mu2b - mu_b * mu_b, 0.0)
    denom = np.sqrt(ref_var * var_b)
    ncc = np.where(denom > 1e-6, cov / np.maximum(denom, 1e-9), 0.0)
    good = valid & (var_b > 2e-6) & (ref_var > 2e-6)
    return ncc, good



def _pixel_dirs(model, w: int, h: int) -> np.ndarray:
    """Pixel rays with z = 1, so a scale factor equals the camera depth."""
    jj, ii = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    uv = np.stack([jj.ravel(), ii.ravel()], axis=1)
    d = model.pixel_rays(uv)
    return (d / d[:, 2:3]).reshape(h, w, 3)

def _plane_homography(Kr, Kn, R, t, Z):
    """Homography from reference to neighbour for a fronto-parallel plane at depth Z."""
    return Kn @ (R + np.outer(t, np.array([0.0, 0.0, 1.0])) / Z) @ np.linalg.inv(Kr)


def _parabola(c_m, c_0, c_p):
    denom = c_m - 2.0 * c_0 + c_p
    out = np.zeros_like(c_0)
    ok = np.abs(denom) > 1e-7
    out[ok] = 0.5 * (c_m[ok] - c_p[ok]) / denom[ok]
    return np.clip(out, -0.5, 0.5)


# ----------------------------------------------------------------------------
# Neighbour selection
# ----------------------------------------------------------------------------

def select_neighbours(view: int, views: list[int], cams: dict[int, Camera],
                      visible: dict[int, np.ndarray], max_n: int = 4) -> list[int]:
    """Pick neighbouring views with overlap and a usable stereo baseline."""
    C = cams[view].center
    dir_v = cams[view].view_dir
    cand = []
    sv = set(np.asarray(visible.get(view, [])).tolist())
    for j in views:
        if j == view:
            continue
        Cj = cams[j].center
        baseline = float(np.linalg.norm(Cj - C))
        if baseline < 1e-9:
            continue
        cosang = float(np.dot(dir_v, cams[j].view_dir))
        ang = np.degrees(np.arccos(np.clip(cosang, -1, 1)))
        if ang > 55.0:
            continue
        shared = 0
        if sv:
            sj = set(np.asarray(visible.get(j, [])).tolist())
            shared = len(sv & sj)
        # preference: overlap, then smaller view angle, then a moderate baseline
        score = shared * 10.0 - ang * 2.0
        if shared == 0:
            score = 100.0 - ang
        cand.append((score, j, baseline, ang, shared))
    cand.sort(key=lambda c: -c[0])
    return [c[1] for c in cand[:max_n]]


# ----------------------------------------------------------------------------
# Per-view depth estimation
# ----------------------------------------------------------------------------

def _depth_range(view, cam: Camera, points: np.ndarray):
    if points is None or len(points) == 0:
        return 1.0, 100.0
    Xc = cam.to_camera(points)
    z = Xc[:, 2]
    z = z[z > 1e-6]
    if len(z) < 8:
        return 1.0, 100.0
    lo, hi = np.percentile(z, [10, 90])
    med = float(np.median(z))
    # Cap only the far end: when the sparse points are mostly background,
    # the object can sit well in front of the median depth, and a clamp on
    # the near end would delete it.  A few deep points still cannot stretch
    # the sweep across the whole scene.
    lo = max(float(lo) * 0.65, 1e-3)
    hi = max(min(float(hi), 4.0 * med) * 1.5, lo * 1.5)
    return lo, hi


def _sweep_level(view: int, gray_ref: np.ndarray, cam: Camera, neighbours: list[int],
                 gray_neigh: dict[int, np.ndarray], cams: dict[int, Camera],
                 q_lo: float, q_hi: float, n_planes: int, scale: float,
                 ncc_win: int, cfg: MVSConfig, log=None):
    """One plane sweep at a chosen resolution.

    Returns inverse depth, cost and margin at the full resolution, the
    inverse-depth step of this level and whether the GPU was used.
    """
    H, W = gray_ref.shape
    s = float(scale)
    hw, hh = max(8, int(round(W * s))), max(8, int(round(H * s)))
    ref_c = cv2.resize(gray_ref, (hw, hh), interpolation=cv2.INTER_AREA)
    mean_c, var_c = _ncc_stats(ref_c, ncc_win)
    Kr = cam.model.scaled(s).K
    ones = np.ones((hh, hw), np.float32)
    n_planes = max(8, int(n_planes))
    qs = np.linspace(float(q_lo), float(q_hi), n_planes).astype(np.float32)
    cost_sum = np.zeros((n_planes, hh, hw), np.float32)
    count = np.zeros((n_planes, hh, hw), np.float32)
    use_gpu = cfg.gpu != "off" and gpu_mod.load()
    gpu_warned = False
    for j in neighbours:
        cj = cams[j]
        gn = cv2.resize(gray_neigh[j], (hw, hh), interpolation=cv2.INTER_AREA)
        Kn = np.array([[cj.model.f * s, 0, (cj.model.cx + 0.5) * s - 0.5],
                       [0, cj.model.f * s, (cj.model.cy + 0.5) * s - 0.5], [0, 0, 1]])
        R = cj.R @ cam.R.T
        t = cj.t - R @ cam.t
        if use_gpu:
            try:
                Hs = np.stack([_plane_homography(Kr, Kn, R, t, 1.0 / q)
                               for q in qs]).astype(np.float32)
                vol, okv = gpu_mod.ncc_planes(ref_c, gn, mean_c, var_c, Hs, ncc_win)
                cost_sum += np.where(okv > 0, vol, 0.0)
                count += okv
                continue
            except Exception as exc:  # noqa: BLE001 - fall back to the CPU loop
                use_gpu = False
                if not gpu_warned and log is not None:
                    log(f"  depth {view}: plane-sweep kernel failed "
                        f"({type(exc).__name__}: {exc}); using the cpu path")
                    gpu_warned = True
        for k, q in enumerate(qs):
            Z = 1.0 / q
            Hm = _plane_homography(Kr, Kn, R, t, Z)
            warped = cv2.warpPerspective(gn, Hm, (hw, hh),
                                         flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                         borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            valid = cv2.warpPerspective(ones, Hm, (hw, hh),
                                        flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
                                        borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0.999
            ncc, good = _ncc(ref_c, mean_c, var_c, warped, valid, ncc_win)
            cost_sum[k] += np.where(good, 1.0 - ncc, 0.0).astype(np.float32)
            count[k] += good
    cost = np.where(count > 0, cost_sum / np.maximum(count, 1), 1.0).astype(np.float32)
    del cost_sum, count

    k_best = np.argmin(cost, axis=0)
    best = np.take_along_axis(cost, k_best[None], axis=0)[0]
    tmp = cost.copy()
    np.put_along_axis(tmp, k_best[None], 2.0, axis=0)
    second = np.min(tmp, axis=0)
    del tmp
    km = np.clip(k_best - 1, 0, n_planes - 1)
    kp = np.clip(k_best + 1, 0, n_planes - 1)
    cm = np.take_along_axis(cost, km[None], axis=0)[0]
    cp = np.take_along_axis(cost, kp[None], axis=0)[0]
    delta = _parabola(cm, best, cp)
    step_q = float(qs[1] - qs[0])
    q_small = np.clip(qs[0] + (k_best + delta) * step_q, qs[0], qs[-1])
    q = cv2.resize(q_small.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
    cost_full = cv2.resize(best, (W, H), interpolation=cv2.INTER_LINEAR)
    margin_full = cv2.resize((second - best), (W, H), interpolation=cv2.INTER_LINEAR)
    return q, cost_full, margin_full, step_q, use_gpu


def _plane_refine(q: np.ndarray, cost: np.ndarray, margin: np.ndarray,
                  gray_ref: np.ndarray, gray_neigh: dict[int, np.ndarray],
                  cam: Camera, neighbours: list[int], cams: dict[int, Camera],
                  cfg: MVSConfig, scale: float, step: float,
                  q_lo: float, q_hi: float, log=None):
    """Refine the depth with slanted planes, at the mid-sweep resolution.

    Every pixel gets a local surface normal from the sweep depth, then a
    small 5-point patch is compared through the plane-induced warp.  Three
    tilts of the normal and three depth offsets are tried.  A plane that
    matches better than the fronto-parallel sweep replaces the depth there.
    """
    H, W = q.shape
    valid = q > 0
    if not valid.any():
        return q, cost, margin
    s = float(scale)
    ray_model = cam.model.scaled(s)
    rays = _pixel_dirs(ray_model, W, H)
    Z = np.where(valid, 1.0 / np.maximum(q, 1e-9), 0.0)
    Xc = rays * Z[..., None]

    # local normals from the point cloud of this level
    def shift(a, dy, dx):
        return np.roll(a, (dy, dx), axis=(0, 1))

    vx = shift(Xc, 0, -1) - shift(Xc, 0, 1)
    vy = shift(Xc, -1, 0) - shift(Xc, 1, 0)
    n = np.cross(vx, vy)
    norm = np.linalg.norm(n, axis=-1, keepdims=True)
    nb = (norm[..., 0] < 1e-9) | ~valid
    n = n / np.maximum(norm, 1e-9)
    n[nb] = np.array([0.0, 0.0, -1.0], np.float32)
    flip = np.sum(n * Xc, axis=-1) > 0.0
    n[flip] *= -1.0
    for k in range(3):
        n[..., k] = cv2.boxFilter(n[..., k], -1, (5, 5), normalize=True,
                                  borderType=cv2.BORDER_REFLECT)
    norm = np.linalg.norm(n, axis=-1, keepdims=True)
    n = n / np.maximum(norm, 1e-9)

    # two tangents for the normal tilts
    zaxis = np.array([0.0, 0.0, 1.0], np.float32)
    t1 = np.cross(n, zaxis)
    tnorm = np.linalg.norm(t1, axis=-1, keepdims=True)
    bad = tnorm[..., 0] < 1e-6
    t1 = t1 / np.maximum(tnorm, 1e-9)
    t1[bad] = np.array([1.0, 0.0, 0.0], np.float32)
    t2 = np.cross(n, t1)
    t2 /= np.maximum(np.linalg.norm(t2, axis=-1, keepdims=True), 1e-9)
    strength = float(np.clip(cfg.slant_strength, 0.05, 1.5))
    normals = [n,
               (n + strength * t1) / np.maximum(np.linalg.norm(n + strength * t1,
                                                               axis=-1, keepdims=True), 1e-9),
               (n + strength * t2) / np.maximum(np.linalg.norm(n + strength * t2,
                                                               axis=-1, keepdims=True), 1e-9)]

    ref = cv2.resize(gray_ref, (W, H), interpolation=cv2.INTER_AREA)
    use = [j for j in neighbours[:2] if j in gray_neigh]
    if not use:
        return q, cost, margin
    gn = {j: cv2.resize(gray_neigh[j], (W, H), interpolation=cv2.INTER_AREA) for j in use}

    patch = [(0, 0), (-2, 0), (2, 0), (0, -2), (0, 2)]
    pad = 2
    refp = np.pad(ref, pad, mode="edge")
    raysp = np.pad(rays, ((pad, pad), (pad, pad), (0, 0)), mode="edge")
    ref_k = [refp[pad + oy:pad + oy + H, pad + ox:pad + ox + W] for ox, oy in patch]
    ray_k = [raysp[pad + oy:pad + oy + H, pad + ox:pad + ox + W] for ox, oy in patch]
    offs = (-1, 0, 1)
    costs = np.ones((len(normals), len(offs), H, W), np.float32)
    for ni, nn in enumerate(normals):
        for oi, off in enumerate(offs):
            qc = np.clip(q + off * step, q_lo * 0.8, q_hi * 1.25)
            X0 = rays * (1.0 / qc)[..., None]
            d = np.sum(nn * X0, axis=-1)
            cost_sum = np.zeros((H, W), np.float32)
            cost_n = np.zeros((H, W), np.float32)
            for j in use:
                cj = cams[j]
                R = cj.R @ cam.R.T
                t = cj.t - R @ cam.t
                sr = np.zeros((H, W), np.float32)
                sr2 = np.zeros((H, W), np.float32)
                sw = np.zeros((H, W), np.float32)
                sw2 = np.zeros((H, W), np.float32)
                srw = np.zeros((H, W), np.float32)
                cnt = np.zeros((H, W), np.float32)
                for k, rk in enumerate(ray_k):
                    den = np.sum(nn * rk, axis=-1)
                    zz = np.where(np.abs(den) > 1e-6, d / den, 0.0)
                    Xk = rk * zz[..., None]
                    Xw = (Xk - cam.t) @ cam.R
                    uv, zc, ok = cj.project_depth(Xw.reshape(-1, 3))
                    u = uv[:, 0].reshape(H, W)
                    v = uv[:, 1].reshape(H, W)
                    good = (ok.reshape(H, W) & (zz > 0) & np.isfinite(zz) &
                            (u >= 0) & (u < cj.model.width - 1) &
                            (v >= 0) & (v < cj.model.height - 1))
                    warped = cv2.remap(gn[j], u.astype(np.float32), v.astype(np.float32),
                                       cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                                       borderValue=0)
                    rv = ref_k[k]
                    wv = warped
                    g = good.astype(np.float32)
                    sr += rv * g
                    sr2 += rv * rv * g
                    sw += wv * g
                    sw2 += wv * wv * g
                    srw += rv * wv * g
                    cnt += g
                n_valid = cnt >= 3.0
                cov = srw - sr * sw / np.maximum(cnt, 1.0)
                vr = np.maximum(sr2 - sr * sr / np.maximum(cnt, 1.0), 0.0)
                vw = np.maximum(sw2 - sw * sw / np.maximum(cnt, 1.0), 0.0)
                den_ncc = np.sqrt(vr * vw)
                ncc = np.where(n_valid & (den_ncc > 1e-6),
                               cov / np.maximum(den_ncc, 1e-9), 0.0)
                cost_n += n_valid.astype(np.float32)
                cost_sum += np.where(n_valid, 1.0 - ncc, 0.0).astype(np.float32)
            costs[ni, oi] = np.where(cost_n > 0, cost_sum / np.maximum(cost_n, 1.0), 1.0)

    flat = costs.reshape(len(normals) * len(offs), H, W)
    idx = np.argmin(flat, axis=0)
    best = np.take_along_axis(flat, idx[None], axis=0)[0]
    tmp = flat.copy()
    np.put_along_axis(tmp, idx[None], 2.0, axis=0)
    second = np.min(tmp, axis=0)
    del tmp
    ni = idx // len(offs)
    oi = idx % len(offs)
    im = ni * len(offs) + np.clip(oi - 1, 0, len(offs) - 1)
    ip = ni * len(offs) + np.clip(oi + 1, 0, len(offs) - 1)
    cm = np.take_along_axis(flat, im[None], axis=0)[0]
    cp = np.take_along_axis(flat, ip[None], axis=0)[0]
    delta = _parabola(cm, best, cp)
    q_new = np.clip(q + (oi - 1 + delta) * step, q_lo * 0.8, q_hi * 1.25)
    better = valid & (best < cost - 1e-4) & (best < cfg.max_cost)
    q_out = np.where(better, q_new, q).astype(np.float32)
    cost_out = np.where(better, best, cost).astype(np.float32)
    margin_out = np.where(better, np.clip(second - best, 0.0, 1.0), margin).astype(np.float32)
    if log is not None:
        log(f"  depth: plane refinement changed {np.mean(better) * 100:.1f}% of the pixels")
    return q_out, cost_out, margin_out


def _confidence(cost: np.ndarray, margin: np.ndarray, cfg: MVSConfig) -> np.ndarray:
    """How sure the depth is: cost margin and absolute cost together."""
    return (np.clip(margin, 0.0, 1.0) *
            np.clip(1.0 - cost / max(cfg.max_cost, 1e-6), 0.0, 1.0)).astype(np.float32)


def _estimate_depth(view: int, gray_full: np.ndarray, cam: Camera, neighbours: list[int],
                    gray_neigh: dict[int, np.ndarray], cams: dict[int, Camera],
                    points: np.ndarray, cfg: MVSConfig, log=None):
    """Return inverse depth (H,W) float32, best cost, margin, texture mask."""
    H, W = gray_full.shape
    z_lo, z_hi = _depth_range(view, cam, points)
    q_lo, q_hi = 1.0 / z_hi, 1.0 / z_lo          # inverse depth range
    if not np.isfinite([q_lo, q_hi]).all() or q_lo >= q_hi:
        q_lo, q_hi = 1 / 100.0, 1 / 0.5

    # ---------------- coarse sweep, then a narrower mid sweep ----------------
    t_stage = time.time()
    q1, cost1, margin1, step1, use_gpu = _sweep_level(
        view, gray_full, cam, neighbours, gray_neigh, cams,
        q_lo, q_hi, cfg.coarse_planes, cfg.coarse_scale, cfg.ncc_coarse, cfg, log)

    # The mid sweep only visits the depth range that the coarse sweep found.
    # It has a smaller NCC step, so fine texture and thin structures get a
    # better starting depth before the full-resolution refinement.
    good1 = (q1 > 0) & np.isfinite(q1)
    if good1.any():
        vals = q1[good1]
        lo_p = float(np.percentile(vals, 1.0))
        hi_p = float(np.percentile(vals, 99.0))
    else:
        lo_p, hi_p = q_lo, q_hi
    q_lo2 = max(float(q_lo), lo_p - 4.0 * step1)
    q_hi2 = min(float(q_hi), hi_p + 4.0 * step1)
    q = q1
    cost = cost1
    margin = margin1
    step = float(step1)
    if cfg.mid_scale > 0 and q_hi2 > q_lo2 * 1.001:
        ncc_mid = min(11, int(cfg.ncc_coarse) + 2)
        q2, cost2, margin2, step2, use_gpu = _sweep_level(
            view, gray_full, cam, neighbours, gray_neigh, cams,
            q_lo2, q_hi2, cfg.mid_planes, cfg.mid_scale, ncc_mid, cfg, log)
        # Use the mid depth only when it agrees with the coarse depth.  A
        # finer window can lock onto texture that the coarse window missed,
        # but it can also jump to a wrong surface; the coarse depth is the
        # safer answer in that case.
        agree = np.abs(q2 - q1) <= 0.20 * np.maximum(q1, 1e-9)
        use_mid = (q2 > 0) & (cost2 < cfg.max_cost) & (margin2 > 0) & agree
        q = np.where(use_mid, q2, q1).astype(np.float32)
        cost = np.where(use_mid, cost2, cost1).astype(np.float32)
        margin = np.where(use_mid, margin2, margin1).astype(np.float32)
        # keep the coarse inverse-depth step for the full-resolution pass: the
        # mid depth is a starting point, and the coarse step can still recover
        # a mid value that is a little off.
        step = float(step1)
        if cfg.slant_refine:
            s = float(cfg.mid_scale)
            hw, hh = max(8, int(round(W * s))), max(8, int(round(H * s)))
            qm = cv2.resize(q, (hw, hh), interpolation=cv2.INTER_AREA)
            cm = cv2.resize(cost, (hw, hh), interpolation=cv2.INTER_AREA)
            mm = cv2.resize(margin, (hw, hh), interpolation=cv2.INTER_AREA)
            qm, cm, mm = _plane_refine(qm, cm, mm, gray_full, gray_neigh, cam,
                                       neighbours, cams, cfg, s, step2,
                                       q_lo, q_hi, log=log)
            q = cv2.resize(qm, (W, H), interpolation=cv2.INTER_LINEAR).astype(np.float32)
            cost = cv2.resize(cm, (W, H), interpolation=cv2.INTER_LINEAR).astype(np.float32)
            margin = cv2.resize(mm, (W, H), interpolation=cv2.INTER_LINEAR).astype(np.float32)

    cost_full = cost
    margin_full = margin
    step_full = float(step)

    t_coarse = time.time() - t_stage
    # ---------------- per-pixel refinement ----------------
    t_stage = time.time()
    rays = _pixel_dirs(cam.model, W, H)
    best_cost = cost_full
    second_cost = best_cost + margin_full
    q = q.astype(np.float32)
    q_coarse = q.copy()
    coarse_valid = (cost_full < cfg.max_cost) & (margin_full > 0.0)
    step = step_full
    ref = gray_full
    mean_f, var_f = _ncc_stats(ref, cfg.ncc_fine)
    cnt = np.zeros((1, H, W), np.float32)
    gpu_warned = False
    for pass_i in range(cfg.refine_passes):
        offs = np.arange(-cfg.refine_offsets, cfg.refine_offsets + 1)
        stack = np.zeros((len(offs), H, W), np.float32)
        cnt = np.zeros((len(offs), H, W), np.float32)
        for j in neighbours:
            cj = cams[j]
            if use_gpu:
                # one call covers all offsets: the kernel projects each depth
                # candidate itself and runs the same affine-window ZNCC as the
                # two-step maps path (the CPU window below can differ by ~1e-2)
                try:
                    c_g, g_g = gpu_mod.ncc_refine(
                        ref, gray_neigh[j], mean_f, var_f, rays, q,
                        q_lo, q_hi, step, cfg.refine_offsets,
                        cam.R, cam.t, cj.R, cj.t,
                        (cj.model.f, cj.model.cx, cj.model.cy, cj.model.k1),
                        cfg.ncc_fine)
                    stack += np.where(g_g > 0, c_g, 0.0).astype(np.float32)
                    cnt += g_g
                    continue
                except Exception as exc:  # noqa: BLE001 - keep the CPU path
                    use_gpu = False
                    if not gpu_warned and log is not None:
                        log(f"  depth {view}: refine kernel failed "
                            f"({type(exc).__name__}: {exc}); using the cpu path")
                        gpu_warned = True
            for oi, off in enumerate(offs):
                qq = np.clip(q + off * step, q_lo * 0.8, q_hi * 1.25)
                Z = (1.0 / qq).reshape(-1)
                Xc = rays.reshape(-1, 3) * Z[:, None]
                Xw = (Xc - cam.t) @ cam.R  # R^T (Xc - t)
                uv, zc, ok = cj.project_depth(Xw)
                mapx = uv[:, 0].reshape(H, W).astype(np.float32)
                mapy = uv[:, 1].reshape(H, W).astype(np.float32)
                inside = ok & (uv[:, 0] >= 0) & (uv[:, 0] < W - 1) & \
                         (uv[:, 1] >= 0) & (uv[:, 1] < H - 1)
                inside = inside.reshape(H, W)
                warped = cv2.remap(gray_neigh[j], mapx, mapy, cv2.INTER_LINEAR,
                                   borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                ncc, good = _ncc(ref, mean_f, var_f, warped, inside, cfg.ncc_fine)
                stack[oi] += np.where(good, 1.0 - ncc, 0.0).astype(np.float32)
                cnt[oi] += good
        new_cost = np.where(cnt > 0, stack / np.maximum(cnt, 1), 1.0)
        k = np.argmin(new_cost, axis=0)
        if len(offs) >= 3:
            km_ = np.clip(k - 1, 0, len(offs) - 1)
            kp_ = np.clip(k + 1, 0, len(offs) - 1)
            kk = k[None]
            c0 = np.take_along_axis(new_cost, kk, axis=0)[0]
            cm_ = np.take_along_axis(new_cost, km_[None], axis=0)[0]
            cp_ = np.take_along_axis(new_cost, kp_[None], axis=0)[0]
            delta = _parabola(cm_, c0, cp_)
            tmp = new_cost.copy()
            np.put_along_axis(tmp, kk, 2.0, axis=0)
            sec = np.min(tmp, axis=0)
            del tmp
        else:
            delta = np.zeros_like(q)
            c0 = np.take_along_axis(new_cost, k[None], axis=0)[0]
            sec = c0 + 0.01
        q = np.clip(q + (k + delta - cfg.refine_offsets) * step, q_lo * 0.8, q_hi * 1.25)
        best_cost = c0.astype(np.float32)
        second_cost = sec.astype(np.float32)
        step = step / cfg.refine_step_div
        if cnt.max() == 0:
            break

    # keep the refined depth only where it matched better than the sweep
    use_fine = coarse_valid & (best_cost < cost_full * 0.98)
    q = np.where(use_fine, q, q_coarse)
    q = np.where(best_cost < cfg.max_cost, q, q_coarse)
    # texture: reject flat pixels (sky, uniform walls)
    var_ok = var_f > cfg.min_texture
    q = np.where(coarse_valid & var_ok, q, 0.0).astype(np.float32)
    best_cost = np.where(use_fine, best_cost, cost_full).astype(np.float32)
    margin = np.clip(second_cost - best_cost, 0.0, 1.0).astype(np.float32)
    if log is not None:
        log(f"  depth {view}: coarse {t_coarse:.1f}s, refine {time.time() - t_stage:.1f}s, "
            f"gpu {'yes' if use_gpu else 'no'}")
    return q, best_cost, margin


# ----------------------------------------------------------------------------
# Left-right consistency and fusion
# ----------------------------------------------------------------------------

def _sample_map(m: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """Bilinear sample of a float map at uv (N,2)."""
    h, w = m.shape
    x = np.clip(uv[:, 0], 0, w - 1.001)
    y = np.clip(uv[:, 1], 0, h - 1.001)
    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    dx = x - x0
    dy = y - y0
    out = (m[y0, x0] * (1 - dx) * (1 - dy) + m[y0 + 1, x0] * dx * (1 - dy) +
           m[y0, x0 + 1] * (1 - dx) * dy + m[y0 + 1, x0 + 1] * dx * dy)
    return out


def _left_right(view: int, q: np.ndarray, cam: Camera, partner: int, q_other: np.ndarray,
                cam_other: Camera, tol: float) -> np.ndarray:
    H, W = q.shape
    rays = _pixel_dirs(cam.model, W, H)
    valid = q > 0
    Z = np.where(valid, 1.0 / np.maximum(q, 1e-9), 0.0).reshape(-1)
    Xc = rays.reshape(-1, 3) * Z[:, None]
    Xw = (Xc - cam.t) @ cam.R
    uv, zc, ok = cam_other.project_depth(Xw)
    inside = ok & (uv[:, 0] > 1) & (uv[:, 0] < cam_other.model.width - 2) & \
             (uv[:, 1] > 1) & (uv[:, 1] < cam_other.model.height - 2) & valid.reshape(-1)
    qo = _sample_map(q_other, uv)
    good = inside & (qo > 0)
    expected = 1.0 / np.maximum(zc, 1e-9)
    rel = np.abs(expected - qo) / np.maximum(qo, 1e-9)
    out = np.zeros(H * W, bool)
    out[good] = rel[good] < tol
    return out.reshape(H, W)


def _voxel_downsample(points, colors, normals, voxel, weights=None, origin=None):
    """Voxel fusion with optional per-point confidence weights.

    ``origin`` anchors the grid, so several chunks can share one grid.
    """
    if len(points) == 0:
        return points, colors, normals, np.zeros(0, np.float32)
    mn = points.min(axis=0) if origin is None else np.asarray(origin, np.float64)
    key = np.floor((points - mn) / max(voxel, 1e-9)).astype(np.int64)
    # pack into one int64 (scene fits comfortably in 20 bits per axis)
    key = (key[:, 0] * 73856093) ^ (key[:, 1] * 19349663) ^ (key[:, 2] * 83492791)
    order = np.argsort(key)
    key_sorted = key[order]
    starts = np.flatnonzero(np.r_[True, key_sorted[1:] != key_sorted[:-1]])
    ends = np.r_[starts[1:], len(key_sorted)]
    counts = ends - starts
    if weights is None:
        # no confidence threshold: keep one representative point per voxel,
        # the plain fusion that the earlier dense stage used
        pick = starts
        out_p = points[order][pick]
        out_c = colors[order][pick]
        out_n = normals[order][pick]
        out_w = np.ones(len(starts), np.float32)
        return (out_p, np.clip(out_c, 0, 255).astype(np.uint8),
                out_n.astype(np.float32), out_w)
    w = np.clip(np.asarray(weights, np.float64).reshape(-1), 1e-6, 1.0)
    wsum = np.add.reduceat(w[order], starts)
    wv = w[order, None]
    out_p = np.add.reduceat(points[order] * wv, starts, axis=0) / wsum[:, None]
    out_c = np.add.reduceat(colors[order].astype(np.float64) * wv, starts, axis=0) / wsum[:, None]
    out_n = np.add.reduceat(normals[order].astype(np.float64) * wv, starts, axis=0)
    n_l = np.linalg.norm(out_n, axis=1, keepdims=True)
    out_n = out_n / np.maximum(n_l, 1e-9)
    out_w = (wsum / counts).astype(np.float32)
    return out_p, np.clip(out_c, 0, 255).astype(np.uint8), out_n.astype(np.float32), out_w


def _scene_extent(sparse_points, cams):
    """Scene span and a stable voxel-grid origin from the sparse points."""
    centers = np.array([c.center for c in cams.values()], np.float64)
    lo_c = np.percentile(centers, 4, axis=0)
    hi_c = np.percentile(centers, 96, axis=0)
    cam_span = float(np.linalg.norm(hi_c - lo_c))
    pts = (np.asarray(sparse_points, np.float64)
           if sparse_points is not None else np.zeros((0, 3)))
    if len(pts):
        pts = pts[np.isfinite(pts).all(axis=1)]
    if len(pts) >= 8:
        # The percentiles ignore a stray far point; the camera span keeps a
        # one-sided set from getting a span that is too small.
        lo = np.percentile(pts, 4, axis=0)
        hi = np.percentile(pts, 96, axis=0)
        span = float(np.linalg.norm(hi - lo))
        span = max(span, 0.5 * cam_span, 1e-3)
        if np.isfinite(span):
            return span, lo - 0.05 * span
    span = max(cam_span * 1.5, 1e-3)
    return span, lo_c - 0.25 * span


def _merge_voxels(chunks, voxel, origin, weighted):
    """Merge per-view voxel chunks on one shared grid."""
    points = np.concatenate([c[0] for c in chunks])
    colors = np.concatenate([c[1] for c in chunks])
    normals = np.concatenate([c[2] for c in chunks])
    weights = np.concatenate([c[3] for c in chunks]) if weighted else None
    return _voxel_downsample(points, colors, normals, voxel, weights=weights,
                             origin=origin)


def _depth_worker_bytes(W: int, H: int, cfg: MVSConfig) -> int:
    """Rough peak bytes of one depth worker at this working resolution."""
    hp = float(W) * float(H)
    layers = 2.0 * float(cfg.refine_offsets) + 1.0
    fine = hp * (3.0 * layers + 16.0) * 4.0 + hp * 3.0 * 8.0
    coarse = hp * float(cfg.coarse_scale) ** 2 * float(cfg.coarse_planes) * 4.0 * 2.5
    mid = 0.0
    if cfg.mid_scale > 0:
        mid = hp * float(cfg.mid_scale) ** 2 * float(cfg.mid_planes) * 4.0 * 2.5
    return int(fine + coarse + mid + 128 * 1024**2)


def _mesh_from_depths(depths, cams, colors_map, stride):
    verts, cols, tris = [], [], []
    base = 0
    for i, q in depths.items():
        if q is None:
            continue
        H, W = q.shape
        cam = cams[i]
        rays = _pixel_dirs(cam.model, W, H)
        valid = q > 0
        Z = np.where(valid, 1.0 / np.maximum(q, 1e-9), 0.0)
        Xc = rays * Z[..., None]
        Xw = (Xc - cam.t) @ cam.R
        sl = (slice(0, H - stride, stride), slice(0, W - stride, stride))
        # two triangles per cell
        v00 = valid[sl]
        v01 = valid[(slice(stride, H, stride), slice(0, W - stride, stride))]
        v10 = valid[(slice(0, H - stride, stride), slice(stride, W, stride))]
        v11 = valid[(slice(stride, H, stride), slice(stride, W, stride))]
        z00 = Z[sl]
        z01 = Z[(slice(stride, H, stride), slice(0, W - stride, stride))]
        z10 = Z[(slice(0, H - stride, stride), slice(stride, W, stride))]
        z11 = Z[(slice(stride, H, stride), slice(stride, W, stride))]
        thr = 0.03 * np.maximum(z00, 1e-3)
        ok_a = v00 & v01 & v10 & (np.abs(z00 - z01) < thr) & (np.abs(z00 - z10) < thr)
        ok_b = v11 & v01 & v10 & (np.abs(z11 - z01) < thr) & (np.abs(z11 - z10) < thr)
        hh, ww = z00.shape
        idx = np.arange(hh * ww).reshape(hh, ww)
        i00 = idx
        i01 = idx + 1
        i10 = idx + ww
        i11 = idx + ww + 1
        # vertices for this view
        p = Xw[sl].reshape(-1, 3)
        c = colors_map[i][sl].reshape(-1, 3)
        verts.append(p)
        cols.append(c)
        a = np.stack([i00[ok_a], i01[ok_a], i10[ok_a]], axis=1) + base
        b = np.stack([i01[ok_b], i11[ok_b], i10[ok_b]], axis=1) + base
        tris.append(np.concatenate([a, b], axis=0))
        base += len(p)
    if not verts:
        return None, None, None
    V = np.concatenate(verts).astype(np.float64)
    C = np.concatenate(cols).astype(np.uint8)
    F = np.concatenate(tris).astype(np.int64)
    F = F[(F[:, 0] < len(V)) & (F[:, 1] < len(V)) & (F[:, 2] < len(V))]
    # weld vertices on a fine voxel grid so overlapping views share a surface
    mn = V.min(axis=0)
    span = V.max(axis=0) - mn
    vox = max(float(span.max()) / 1200.0, 1e-6)
    key = np.floor((V - mn) / vox).astype(np.int64)
    key = key[:, 0] * 1000003 + key[:, 1] * 1009 + key[:, 2]
    uniq, inv = np.unique(key, return_inverse=True)
    Vw = np.zeros((len(uniq), 3))
    Cw = np.zeros((len(uniq), 3))
    cntw = np.zeros(len(uniq))
    np.add.at(Vw, inv, V)
    np.add.at(Cw, inv, C.astype(np.float64))
    np.add.at(cntw, inv, 1)
    Vw /= cntw[:, None]
    Cw /= cntw[:, None]
    Fw = inv[F]
    # drop degenerate and duplicate faces
    good = (Fw[:, 0] != Fw[:, 1]) & (Fw[:, 1] != Fw[:, 2]) & (Fw[:, 0] != Fw[:, 2])
    Fw = Fw[good]
    if len(Fw):
        srt = np.sort(Fw, axis=1)
        _, first = np.unique(srt, axis=0, return_index=True)
        Fw = Fw[np.sort(first)]
    return Vw.astype(np.float32), Fw.astype(np.int32), np.clip(Cw, 0, 255).astype(np.uint8)


# ----------------------------------------------------------------------------
# Main entry point
# ----------------------------------------------------------------------------

def dense_reconstruct(images: dict[int, np.ndarray], cameras: dict[int, Camera],
                      model: CameraModel, sparse_points: np.ndarray | None = None,
                      visible: dict[int, np.ndarray] | None = None,
                      cfg: MVSConfig | None = None) -> DenseResult:
    cfg = cfg or MVSConfig()
    log = cfg.verbose or (lambda s: None)
    tick = cfg.progress or (lambda f: None)
    t0 = time.time()
    views = sorted(images.keys())
    log(f"dense MVS on {len(views)} views (undistort + scale)")
    tick(0.02)
    work_images, work_cams, wm, scale = prepare_views(images, cameras, model, cfg.max_width)
    gains = _exposure_gains(work_images) if cfg.exposure_compensation else {}
    if gains and max(abs(g - 1.0) for g in gains.values()) > 0.05:
        log(f"  colour exposure matched: gain "
            f"{min(gains.values()):.2f}-{max(gains.values()):.2f}")
    H, W = wm.height, wm.width
    log(f"  working resolution {W}x{H} (scale {scale:.2f})")
    threads = max(1, int(cfg.threads))
    per_worker = _depth_worker_bytes(W, H, cfg)
    # working images, grey copies, depths and confidence maps live for every
    # view; count them once, so a 200-photo set cannot fill the free memory
    fixed = len(views) * W * H * (3 + 4 + 4 + 4)
    threads = memory_mod.limit_workers(threads, per_worker, fraction=0.7,
                                       fixed=fixed)
    if threads < cfg.threads:
        log(f"  memory guard: {threads} of {cfg.threads} depth threads "
            f"({fixed / 1024**3:.1f} GB shared, {per_worker / 1024**3:.1f} GB each)")
    tick(0.06)

    if visible is None:
        visible = {i: np.empty((0, 3)) for i in views}
    gray = {i: _gray(work_images[i]) for i in views}

    neighbours = {}
    for i in views:
        neighbours[i] = select_neighbours(i, views, work_cams, visible, cfg.n_neighbors)
        if len(neighbours[i]) < 2:
            log(f"  warning: view {i} has only {len(neighbours[i])} neighbours")
    if cfg.gpu != "off" and gpu_mod.load():
        log("  dense kernels on the gpu: " + gpu_mod.status_line())

    # dense depths, computed in parallel threads (OpenCV releases the GIL)
    from concurrent.futures import ThreadPoolExecutor

    def job(i):
        vis = np.asarray(visible.get(i, []), dtype=np.int64).reshape(-1)
        if sparse_points is not None and len(vis):
            pts = np.asarray(sparse_points, np.float64)[vis]
        else:
            pts = np.asarray(sparse_points if sparse_points is not None else [],
                             np.float64).reshape(-1, 3)
        q, cost, margin = _estimate_depth(i, gray[i], work_cams[i], neighbours[i],
                                          gray, work_cams, pts, cfg, log=log)
        log(f"  depth {i}: {np.mean(q > 0) * 100:.0f}% valid, "
            f"median cost {np.median(cost[q > 0]) if np.any(q > 0) else 0:.3f}")
        conf = _confidence(cost, margin, cfg)
        with _count_lock:
            _count[0] += 1
            done = _count[0]
        tick(0.06 + 0.58 * done / max(len(views), 1))
        return i, q, conf

    depths, conf_maps = {}, {}
    _count, _count_lock = [0], threading.Lock()
    refine0 = (gpu_mod.info()["calls"].get("ncc_refine", 0)
               if cfg.gpu != "off" else 0)
    with ThreadPoolExecutor(max_workers=threads) as ex:
        for i, q, conf in ex.map(job, views):
            depths[i] = q
            conf_maps[i] = conf
    del gray

    # left-right consistency against the neighbouring views (needs all depths)
    valid = {}
    tick(0.66)
    for n_lr, i in enumerate(views):
        m = np.zeros_like(depths[i], bool)
        for j in neighbours[i][:max(1, int(cfg.lr_neighbors))]:
            if j not in depths:
                continue
            m |= _left_right(i, depths[i], work_cams[i], j, depths[j],
                             work_cams[j], cfg.lr_tol)
        valid[i] = m & (depths[i] > 0)
        log(f"  view {i}: LR-consistent {np.mean(valid[i]) * 100:.0f}%")
        tick(0.66 + 0.10 * (n_lr + 1) / max(len(views), 1))

    # median filter of the depth, then drop isolated pixels
    for i in views:
        q = depths[i]
        qs = cv2.medianBlur(np.where(valid[i], q, 0).astype(np.float32), 3)
        # median filter can bridge across invalid pixels; keep only where both agree
        ratio = np.where(qs > 0, q / np.maximum(qs, 1e-9), 0)
        keep = valid[i] & (qs > 0) & (np.abs(ratio - 1.0) < 0.05)
        depths[i] = np.where(keep, qs, 0.0).astype(np.float32)
    del valid

    # confidence: a large cost margin and a low absolute cost mean a stable
    # depth.  Low-confidence pixels are dropped before fusion and the rest
    # get a weight, so a noisy view cannot dominate a voxel.
    weighted = cfg.min_confidence > 0
    conf_means = []
    conf_kept = []
    for i in views:
        valid_before = depths[i] > 0
        if valid_before.any():
            c = conf_maps[i]
            ok = c >= cfg.min_confidence
            kept = valid_before & ok
            conf_kept.append(float(np.mean(ok[valid_before])))
            conf_means.append(float(np.mean(c[kept])) if kept.any() else 0.0)
            if weighted:
                depths[i] = np.where(ok, depths[i], 0.0).astype(np.float32)
        else:
            conf_kept.append(0.0)
            conf_means.append(0.0)
    if not weighted:
        # the confidence values only weight the fusion when a threshold is on
        del conf_maps
        conf_maps = None

    # ---------------- fusion ----------------
    tick(0.78)
    # The voxel size comes from the sparse points, so the raw dense cloud
    # never has to be held in memory.  Every view is reduced on the shared
    # grid and the small chunks are merged as they arrive.
    span, origin = _scene_extent(sparse_points, work_cams)
    voxel = max(span * cfg.voxel_fraction, 1e-4)
    log(f"  fusion voxel {voxel:.4f} (scene span {span:.3f}), "
        f"{'weighted' if weighted else 'plain'} merge")
    acc = None
    pending = []
    pending_n = 0
    chunk_limit = max(200_000, int(cfg.max_points // 2))

    def flush():
        nonlocal acc, pending, pending_n, voxel
        if not pending:
            return
        merged = _merge_voxels(pending, voxel, origin, weighted)
        acc = (merged if acc is None
               else _merge_voxels([acc, merged], voxel, origin, weighted))
        pending, pending_n = [], 0
        while len(acc[0]) > cfg.max_points:
            voxel *= 1.4
            acc = _voxel_downsample(acc[0], acc[1], acc[2], voxel,
                                    weights=acc[3] if weighted else None,
                                    origin=origin)

    for i in views:
        if i not in work_images:
            continue
        q = depths[i]
        m = q > 0
        if not m.any():
            continue
        cam = work_cams[i]
        rays = _pixel_dirs(cam.model, W, H)
        Z = np.where(m, 1.0 / np.maximum(q, 1e-9), 0.0)
        Xc = rays * Z[..., None]
        Xw = (Xc - cam.t) @ cam.R
        # normals from local depth gradients
        P = Xw
        dxp = np.roll(P, -1, axis=1) - np.roll(P, 1, axis=1)
        dyp = np.roll(P, -1, axis=0) - np.roll(P, 1, axis=0)
        nrm = np.cross(dxp, dyp)
        nl = np.linalg.norm(nrm, axis=-1, keepdims=True)
        nrm = nrm / np.maximum(nl, 1e-9)
        # orient towards the camera
        view_vec = cam.center[None, None, :] - P
        flip = np.sum(nrm * view_vec, axis=-1) < 0
        nrm[flip] *= -1
        img = work_images[i]
        gain = gains.get(i, 1.0)
        col = np.clip(img[m].astype(np.float32) * gain, 0, 255).astype(np.uint8)
        conf_i = conf_maps[i] if weighted else None
        pv, cv, nv, wv = _voxel_downsample(
            P[m], col, nrm[m].astype(np.float32), voxel,
            weights=conf_i[m] if weighted else None, origin=origin)
        pending.append((pv, cv, nv, wv))
        pending_n += len(pv)
        del rays, Z, Xc, Xw, P, dxp, dyp, nrm, col, conf_i, q
        if weighted:
            conf_maps[i] = None
        if pending_n >= chunk_limit:
            flush()
    flush()
    if acc is None or len(acc[0]) == 0:
        raise RuntimeError("dense reconstruction produced no points")
    points, colors, normals, weights = acc
    conf_mean = float(np.mean(conf_means)) if conf_means else 0.0
    del conf_maps, conf_means, acc, pending
    log(f"  fused cloud: {len(points)} points (voxel {voxel:.4f}, "
        f"mean confidence {conf_mean:.3f})")
    tick(0.88)

    vertices = faces = vcolors = None
    if cfg.build_mesh:
        stride = max(1, int(cfg.mesh_stride))
        while (len(views) * max(1, W // stride) * max(1, H // stride) > 3_000_000
               and stride < 32):
            stride += 1
        if stride != cfg.mesh_stride:
            log(f"  mesh stride {stride} instead of {cfg.mesh_stride} "
                "(memory limit)")
        color_maps = {i: work_images[i] for i in views}
        vertices, faces, vcolors = _mesh_from_depths(
            {i: depths[i] for i in views}, work_cams, color_maps, stride)
        if vertices is not None:
            log(f"  mesh: {len(vertices)} vertices, {len(faces)} triangles")
        tick(0.97)

    refine_calls = 0
    if cfg.gpu != "off":
        refine_calls = gpu_mod.info()["calls"].get("ncc_refine", 0) - refine0
    stats = {
        "views": len(views),
        "working_width": W,
        "working_height": H,
        "points": int(len(points)),
        "voxel": float(voxel),
        "seconds": round(time.time() - t0, 2),
        "valid_fraction": float(np.mean([np.mean(depths[i] > 0) for i in views])),
        "mesh_vertices": int(len(vertices)) if vertices is not None else 0,
        "mesh_triangles": int(len(faces)) if faces is not None else 0,
        "gpu_refine": bool(refine_calls > 0),
        "gpu_refine_calls": int(refine_calls),
        "mid_scale": float(cfg.mid_scale if cfg.mid_scale > 0 else 0.0),
        "mid_planes": int(cfg.mid_planes) if cfg.mid_scale > 0 else 0,
        "slant_refine": bool(cfg.slant_refine and cfg.mid_scale > 0),
        "neighbours": int(cfg.n_neighbors),
        "lr_neighbours": int(cfg.lr_neighbors),
        "exposure": bool(gains),
        "confidence_mean": round(conf_mean, 4),
        "confidence_kept": round(float(np.mean(conf_kept)) if conf_kept else 0.0, 4),
    }
    log(f"dense reconstruction finished: {stats}")
    tick(1.0)
    return DenseResult(points=points, colors=colors, normals=normals,
                       vertices=vertices, faces=faces, vertex_colors=vcolors,
                       depths=depths, work_cams=work_cams, work_model=wm,
                       work_images=work_images, views=views, stats=stats)
