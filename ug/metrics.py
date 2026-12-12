"""Accuracy assessment against ground truth.

The reconstruction has no metric scale (no control points), so it is aligned
to the reference with a similarity transformation (Umeyama) computed on the
camera centres.  Then the usual photogrammetric quality measures are
reported:

* camera position / rotation errors,
* sparse reprojection statistics,
* dense cloud accuracy (median, 90th percentile) and completeness against a
  reference surface cloud sampled from the ground-truth depth maps,
* orthophoto similarity (NCC of intensity and of gradient magnitude),
* DSM error statistics on the common grid.

Every number is computed from data, nothing is hard-coded.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
from scipy.spatial import cKDTree

from .camera import Camera
from .geo import rotation_angle_deg, umeyama
from .io_utils import read_image, read_json


# ----------------------------------------------------------------------------
# Reference data
# ----------------------------------------------------------------------------

def load_gt_cameras(gt_dir) -> dict[int, Camera]:
    path = Path(gt_dir) / "cameras.json"
    if not path.exists():
        return {}
    data = read_json(path)
    out = {}
    for i, c in enumerate(data):
        out[i] = Camera.from_dict(c)
    return out


def gt_surface_cloud(gt_dir, views: list[int], max_per_view: int = 40000,
                     rng: np.random.Generator | None = None) -> np.ndarray:
    """Reference 3-D surface sampled from the ground-truth depth maps."""
    gt_dir = Path(gt_dir)
    cams = load_gt_cameras(gt_dir)
    rng = rng or np.random.default_rng(0)
    clouds = []
    for i in views:
        if i not in cams:
            continue
        cam = cams[i]
        depth_path = gt_dir / "depth" / f"{cam.name}.npy"
        if not depth_path.exists():
            continue
        Z = np.load(depth_path)
        mask = Z > 0
        ys, xs = np.nonzero(mask)
        if len(xs) == 0:
            continue
        sel = rng.choice(len(xs), size=min(max_per_view, len(xs)), replace=False)
        xy = np.stack([xs[sel], ys[sel]], axis=1).astype(np.float64)
        rays = cam.model.pixel_rays(xy)
        rays = rays / rays[:, 2:3]        # z = 1: the scale is the depth
        Xc = rays * Z[ys[sel], xs[sel]][:, None]
        clouds.append(cam.to_world(Xc))
    if not clouds:
        return np.zeros((0, 3))
    return np.concatenate(clouds)


# ----------------------------------------------------------------------------
# Similarity alignment / pose errors
# ----------------------------------------------------------------------------

def align_to_gt(cameras: dict[int, Camera], gt: dict[int, Camera]):
    ids = [i for i in sorted(cameras) if i in gt]
    if len(ids) < 3:
        return None
    est = np.array([cameras[i].center for i in ids])
    ref = np.array([gt[i].center for i in ids])
    s, R, t = umeyama(est, ref, with_scale=True)
    return {"ids": ids, "s": float(s), "R": R, "t": t}


def pose_errors(cameras: dict[int, Camera], gt: dict[int, Camera], align) -> dict:
    if align is None:
        return {}
    errs, rerrs = [], []
    for i in align["ids"]:
        c, g = cameras[i], gt[i]
        C = align["s"] * (c.center @ align["R"].T) + align["t"]
        errs.append(float(np.linalg.norm(C - g.center)))
        R_equiv = c.R @ align["R"].T
        rerrs.append(rotation_angle_deg(g.R @ R_equiv.T))
    return {
        "position_mean_m": float(np.mean(errs)),
        "position_median_m": float(np.median(errs)),
        "position_max_m": float(np.max(errs)),
        "rotation_mean_deg": float(np.mean(rerrs)),
        "rotation_median_deg": float(np.median(rerrs)),
        "rotation_max_deg": float(np.max(rerrs)),
        "n_cameras": len(errs),
        "scale": align["s"],
    }


# ----------------------------------------------------------------------------
# Cloud accuracy
# ----------------------------------------------------------------------------

def cloud_accuracy(points: np.ndarray, reference: np.ndarray,
                   completeness_radius: float) -> dict:
    if len(points) == 0 or len(reference) == 0:
        return {}
    tree = cKDTree(reference)
    d, _ = tree.query(points, k=1, workers=-1)
    d = d[np.isfinite(d)]
    # completeness: share of reference points that have a reconstructed point near
    tree2 = cKDTree(points)
    dc, _ = tree2.query(reference, k=1, workers=-1)
    return {
        "accuracy_median_m": float(np.median(d)),
        "accuracy_p90_m": float(np.percentile(d, 90)),
        "accuracy_rmse_m": float(np.sqrt(np.mean(d ** 2))),
        "completeness": float(np.mean(dc < completeness_radius)),
    }


# ----------------------------------------------------------------------------
# Orthophoto comparison
# ----------------------------------------------------------------------------

def _ncc(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(np.float64).ravel()
    b = b.astype(np.float64).ravel()
    if len(a) < 10:
        return float("nan")
    a -= a.mean()
    b -= b.mean()
    den = math.sqrt(float(a @ a) * float(b @ b))
    return float(a @ b / den) if den > 1e-12 else float("nan")


def _grad(img: np.ndarray) -> np.ndarray:
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.magnitude(gx, gy)


def compare_ortho(ortho_rgb: np.ndarray, origin_x: float, origin_y: float, gsd: float,
                  gt_dir, verbose=None) -> dict:
    """Resample the reconstruction orthophoto into the reference grid and compare."""
    gt_dir = Path(gt_dir)
    gt_path = gt_dir / "ortho.png"
    ext_path = gt_dir / "extent.json"
    if not gt_path.exists() or not ext_path.exists():
        return {}
    gt = read_image(gt_path)
    meta = read_json(ext_path)
    extent = float(meta["extent"])
    H, W = gt.shape[:2]
    g_gsd = 2.0 * extent / W
    # GT grid: x = -extent + (j+0.5)*g, y = extent - (i+0.5)*g
    xs = -extent + (np.arange(W) + 0.5) * g_gsd
    ys = extent - (np.arange(H) + 0.5) * g_gsd
    GX, GY = np.meshgrid(xs, ys)
    # recon grid: origin lower-left, row 0 at top
    h, w = ortho_rgb.shape[:2]
    y1 = origin_y + h * gsd
    u = (GX - origin_x) / gsd - 0.5
    v = (y1 - GY) / gsd - 0.5
    inside = (u >= 0) & (u < w - 1) & (v >= 0) & (v < h - 1)
    mapx = u.astype(np.float32)
    mapy = v.astype(np.float32)
    warped = cv2.remap(ortho_rgb, mapx, mapy, cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    mask = inside & (warped.sum(axis=2) > 0)
    if mask.sum() < 100:
        return {"overlap": float(mask.mean())}
    a = _grad(warped)[mask]
    b = _grad(gt)[mask]
    ncc_grad = _ncc(a, b)
    ga = cv2.cvtColor(warped, cv2.COLOR_RGB2GRAY)[mask]
    gb = cv2.cvtColor(gt, cv2.COLOR_RGB2GRAY)[mask]
    ncc_int = _ncc(ga, gb)
    # colour agreement in Lab-like space (mean absolute error of RGB)
    mae = float(np.mean(np.abs(warped[mask].astype(np.float32) - gt[mask].astype(np.float32))))
    return {
        "overlap": float(mask.mean()),
        "ncc_gradient": ncc_grad,
        "ncc_intensity": ncc_int,
        "rgb_mae": mae,
        "reference_size": [W, H],
    }


def compare_dsm(dsm: np.ndarray, origin_x: float, origin_y: float, gsd: float,
                gt_dir) -> dict:
    gt_dir = Path(gt_dir)
    dsm_path = gt_dir / "dsm.npy"
    ext_path = gt_dir / "extent.json"
    if not dsm_path.exists() or not ext_path.exists():
        return {}
    ref = np.load(dsm_path)
    meta = read_json(ext_path)
    extent = float(meta["extent"])
    H, W = ref.shape
    g = 2.0 * extent / W
    xs = -extent + (np.arange(W) + 0.5) * g
    ys = extent - (np.arange(H) + 0.5) * g
    GX, GY = np.meshgrid(xs, ys)
    h, w = dsm.shape
    y1 = origin_y + h * gsd
    u = (GX - origin_x) / gsd - 0.5
    v = (y1 - GY) / gsd - 0.5
    inside = (u >= 0) & (u < w - 1) & (v >= 0) & (v < h - 1)
    warped = cv2.remap(dsm.astype(np.float32), u.astype(np.float32), v.astype(np.float32),
                       cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=-9999)
    mask = inside & (warped > -9000) & (ref > -9000)
    if mask.sum() < 100:
        return {}
    # the reconstruction is scale-free; compare the *shape* after removing the
    # mean offset and fitting a single scale (heights are ratios here)
    a = warped[mask].astype(np.float64)
    b = ref[mask].astype(np.float64)
    a0, b0 = a - a.mean(), b - b.mean()
    scale = float((a0 @ b0) / max(a0 @ a0, 1e-12))
    resid = b0 - scale * a0
    return {
        "dsm_rmse_m": float(np.sqrt(np.mean(resid ** 2))),
        "dsm_median_abs_m": float(np.median(np.abs(resid))),
        "dsm_height_scale": scale,
        "dsm_overlap": float(mask.mean()),
    }


# ----------------------------------------------------------------------------
# Full evaluation
# ----------------------------------------------------------------------------

def evaluate(sfm, dense, ortho, gt_dir, verbose: Callable[[str], None] | None = None) -> dict:
    log = verbose or (lambda s: None)
    gt_dir = Path(gt_dir)
    gt = load_gt_cameras(gt_dir)
    report = {"reference": str(gt_dir)}
    if not gt:
        log("no ground truth found - skipping accuracy assessment")
        return report
    align = align_to_gt(sfm.cameras, gt)
    if align is None:
        log("not enough reference cameras to align")
        return report
    report["poses"] = pose_errors(sfm.cameras, gt, align)
    log(f"pose error: median {report['poses']['position_median_m']:.3f} m, "
        f"rotation {report['poses']['rotation_median_deg']:.2f} deg")

    if dense is None:
        log("no dense reconstruction - pose accuracy only")
        return report
    pts = np.asarray(dense.points)
    pts_aligned = align["s"] * (pts @ align["R"].T) + align["t"]
    ref = gt_surface_cloud(gt_dir, align["ids"])
    if len(ref):
        span = float(np.linalg.norm(np.percentile(ref, 98, axis=0) -
                                   np.percentile(ref, 2, axis=0)))
        radius = 0.01 * span
        report["cloud"] = cloud_accuracy(pts_aligned, ref, radius)
        report["cloud"]["reference_points"] = int(len(ref))
        report["cloud"]["span_m"] = span
        log(f"cloud accuracy: median {report['cloud']['accuracy_median_m']:.3f} m, "
            f"completeness {report['cloud']['completeness'] * 100:.1f}%")

    if ortho is not None:
        # the orthophoto is in the reconstruction frame; convert its grid to
        # the reference frame before comparing
        od = compare_ortho_recon(ortho, align, gt_dir)
        if od:
            report["orthophoto"] = od
            if "ncc_gradient" in od:
                log(f"orthophoto NCC (gradient) {od['ncc_gradient']:.3f}, "
                    f"intensity {od['ncc_intensity']:.3f}, overlap {od['overlap'] * 100:.0f}%")
        dsd = compare_dsm_recon(ortho, align, gt_dir)
        if dsd:
            report["dsm"] = dsd
            log(f"DSM RMSE {dsd.get('dsm_rmse_m', float('nan')):.3f} m")
    return report


def _recon_to_gt_ortho(ortho, align):
    """Resample a reconstruction orthophoto into the reference grid."""
    # transform the four corners of the ortho grid into the reference frame
    h, w = ortho.rgb.shape[:2]
    xs = [ortho.origin_x, ortho.origin_x + w * ortho.gsd]
    ys = [ortho.origin_y, ortho.origin_y + h * ortho.gsd]
    corners = np.array([[x, y, 0.0] for x in xs for y in ys])
    gt_corners = align["s"] * (corners @ align["R"].T) + align["t"]
    return gt_corners


def _ground_mapping(align, xs, ys):
    """GT ground coordinates -> reconstruction ground coordinates.

    Both orthophotos are vertical projections of the same surface, so the
    mapping between their planes is the 2-D part of the similarity.  Heights
    cancel; only x and y matter.
    """
    GX, GY = np.meshgrid(xs, ys)
    P = np.stack([GX, GY], axis=-1).reshape(-1, 2)
    R2 = align["R"][:2, :2]
    t2 = align["t"][:2]
    inv_s = 1.0 / max(align["s"], 1e-9)
    Pr = inv_s * ((P - t2) @ R2)
    return Pr, GX.shape


def compare_ortho_recon(ortho, align, gt_dir) -> dict:
    """Compare against the reference orthophoto by warping the recon into GT space."""
    gt_dir = Path(gt_dir)
    gt_path = gt_dir / "ortho.png"
    ext_path = gt_dir / "extent.json"
    if not gt_path.exists() or not ext_path.exists():
        return {}
    ref = read_image(gt_path)
    meta = read_json(ext_path)
    extent = float(meta["extent"])
    H, W = ref.shape[:2]
    g = 2.0 * extent / W
    xs = -extent + (np.arange(W) + 0.5) * g
    ys = extent - (np.arange(H) + 0.5) * g
    Pr, shape = _ground_mapping(align, xs, ys)
    u = (Pr[:, 0] - ortho.origin_x) / ortho.gsd - 0.5
    v = (ortho.origin_y + ortho.height * ortho.gsd - Pr[:, 1]) / ortho.gsd - 0.5
    inside = (u >= 0) & (u < ortho.width - 1) & (v >= 0) & (v < ortho.height - 1)
    warped = cv2.remap(ortho.rgb, u.reshape(H, W).astype(np.float32),
                       v.reshape(H, W).astype(np.float32), cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    mask = inside.reshape(H, W) & (warped.sum(axis=2) > 0)
    if mask.sum() < 100:
        return {"overlap": float(mask.mean())}
    a = _grad(warped)[mask]
    b = _grad(ref)[mask]
    ga = cv2.cvtColor(warped, cv2.COLOR_RGB2GRAY)[mask]
    gb = cv2.cvtColor(ref, cv2.COLOR_RGB2GRAY)[mask]
    return {
        "overlap": float(mask.mean()),
        "ncc_gradient": _ncc(a, b),
        "ncc_intensity": _ncc(ga, gb),
        "rgb_mae": float(np.mean(np.abs(warped[mask].astype(np.float32) -
                                         ref[mask].astype(np.float32)))),
    }


def compare_dsm_recon(ortho, align, gt_dir) -> dict:
    gt_dir = Path(gt_dir)
    dsm_path = gt_dir / "dsm.npy"
    ext_path = gt_dir / "extent.json"
    if not dsm_path.exists() or not ext_path.exists():
        return {}
    ref = np.load(dsm_path)
    meta = read_json(ext_path)
    extent = float(meta["extent"])
    H, W = ref.shape
    g = 2.0 * extent / W
    xs = -extent + (np.arange(W) + 0.5) * g
    ys = extent - (np.arange(H) + 0.5) * g
    Pr, shape = _ground_mapping(align, xs, ys)
    u = (Pr[:, 0] - ortho.origin_x) / ortho.gsd - 0.5
    v = (ortho.origin_y + ortho.height * ortho.gsd - Pr[:, 1]) / ortho.gsd - 0.5
    inside = (u >= 0) & (u < ortho.width - 1) & (v >= 0) & (v < ortho.height - 1)
    warped = cv2.remap(ortho.dsm.astype(np.float32), u.reshape(H, W).astype(np.float32),
                       v.reshape(H, W).astype(np.float32), cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_CONSTANT, borderValue=-9999)
    mask = inside.reshape(H, W) & (ref > -9000) & (warped > -9000)
    if mask.sum() < 100:
        return {}
    h_r = warped[mask].astype(np.float64)
    b = ref[mask].astype(np.float64)
    # the datum of both models is arbitrary: compare heights relative to the
    # median surface, scaled by the similarity scale
    hr = align["s"] * (h_r - np.median(h_r))
    bg = b - np.median(b)
    resid = hr - bg
    return {
        "dsm_rmse_m": float(np.sqrt(np.mean(resid ** 2))),
        "dsm_median_abs_m": float(np.median(np.abs(resid))),
        "dsm_overlap": float(mask.mean()),
    }
