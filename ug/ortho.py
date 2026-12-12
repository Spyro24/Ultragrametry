"""Digital orthophoto generation (true orthophoto) and DSM rasterisation.

The workflow is the classical digital-photogrammetry one:

1. a digital surface model (DSM) is rasterised from the dense cloud,
2. holes are filled and the DSM is smoothed,
3. every orthophoto pixel is intersected with the DSM, projected into each
   image with the collinearity equations, tested for visibility against the
   dense depth map of that image (a per-camera z-buffer), and blended with
   weights that favour a small incidence angle, a short range and a pixel far
   from the image border (feathered seams).

The result is a georeferenced orthophoto, a confidence map, a hillshade and
a DSM GeoTIFF with a world file, i.e. the standard deliverables of a
photogrammetric project.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt, median_filter, sobel

from . import io_utils
from .camera import Camera, CameraModel
from .mvs import DenseResult


@dataclass
class OrthoConfig:
    gsd: float | None = None         # ground sampling distance, automatic if None
    max_pixels: int = 2000
    fill_holes: bool = True
    smooth_dsm: int = 5
    blend_mode: str = "best"         # weighted | best
    feather_px: float = 48.0
    verbose: Callable[[str], None] | None = None
    progress: Callable[[float], None] | None = None   # 0..1 of this stage


@dataclass
class OrthoResult:
    rgb: np.ndarray                 # (H,W,3) uint8
    alpha: np.ndarray               # (H,W) uint8, 255 where covered
    confidence: np.ndarray          # (H,W) uint8
    dsm: np.ndarray                 # (H,W) float32
    hillshade: np.ndarray           # (H,W,3) uint8
    origin_x: float
    origin_y: float
    gsd: float
    width: int
    height: int
    stats: dict


# ----------------------------------------------------------------------------
# DSM rasterisation
# ----------------------------------------------------------------------------

def rasterize_dsm(points: np.ndarray, extent: tuple[float, float, float, float],
                  gsd: float, percentile: float = 97.0):
    """Point cloud -> height raster using a high percentile (top surface)."""
    x0, y0, x1, y1 = extent
    W = max(2, int(round((x1 - x0) / gsd)))
    H = max(2, int(round((y1 - y0) / gsd)))
    cols = ((points[:, 0] - x0) / (x1 - x0) * W).astype(np.int64)
    rows = ((y1 - points[:, 1]) / (y1 - y0) * H).astype(np.int64)
    ok = (cols >= 0) & (cols < W) & (rows >= 0) & (rows < H)
    cols, rows = cols[ok], rows[ok]
    z = points[ok, 2]
    # sort by cell and height so a percentile is a simple index lookup
    order = np.lexsort((z, rows, cols))
    cols, rows, z = cols[order], rows[order], z[order]
    key = rows * W + cols
    uniq, start = np.unique(key, return_index=True)
    end = np.r_[start[1:], len(key)]
    counts = end - start
    take = start + np.maximum((counts * (percentile / 100.0)).astype(np.int64) - 1, 0)
    zs = np.zeros((H, W), np.float32)
    zs.ravel()[uniq] = z[take]
    mask = np.zeros((H, W), bool)
    mask.ravel()[uniq] = True
    return zs, mask, (x0, y0, x1, y1)


def fill_nan_nearest(a: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Fill gaps with the nearest valid value (fast, exact Voronoi fill)."""
    if mask.all():
        return a
    ind = distance_transform_edt(~mask, return_distances=False, return_indices=True)
    return a[tuple(ind)]


def smooth_fill(a: np.ndarray, mask: np.ndarray, smooth: int = 3) -> np.ndarray:
    out = fill_nan_nearest(a, mask)
    if smooth and smooth > 1:
        out = median_filter(out, size=int(smooth))
    return out.astype(np.float32)


def hillshade(dsm: np.ndarray, gsd: float, azimuth: float = 315.0,
              altitude: float = 45.0) -> np.ndarray:
    dzdx = sobel(dsm, axis=1) / (8.0 * gsd)
    dzdy = sobel(dsm, axis=0) / (8.0 * gsd)
    slope = np.pi / 2.0 - np.arctan(np.sqrt(dzdx ** 2 + dzdy ** 2))
    aspect = np.arctan2(-dzdx, dzdy)
    az = np.deg2rad(360.0 - azimuth + 90.0)
    alt = np.deg2rad(altitude)
    shade = (np.sin(alt) * np.sin(slope) +
             np.cos(alt) * np.cos(slope) * np.cos(az - aspect))
    shade = np.clip(shade * 255.0, 0, 255).astype(np.uint8)
    col = cv2.applyColorMap(shade, cv2.COLORMAP_TURBO)
    return cv2.cvtColor(col, cv2.COLOR_BGR2RGB)


# ----------------------------------------------------------------------------
# Visibility test against the dense depth map
# ----------------------------------------------------------------------------

def generate_orthophoto(
    dense: DenseResult,
    images: dict[int, np.ndarray],
    cfg: OrthoConfig | None = None,
) -> OrthoResult:
    cfg = cfg or OrthoConfig()
    log = cfg.verbose or (lambda s: None)
    tick = cfg.progress or (lambda f: None)
    t0 = time.time()
    pts = np.asarray(dense.points, dtype=np.float64)
    if len(pts) < 50:
        raise RuntimeError("not enough dense points for an orthophoto")
    lo = np.percentile(pts, 1, axis=0)
    hi = np.percentile(pts, 99, axis=0)
    span = max(hi[0] - lo[0], hi[1] - lo[1])
    gsd = cfg.gsd
    if not gsd:
        gsd = max(span / max(cfg.max_pixels, 2), 1e-5)
    vox = float((dense.stats or {}).get("voxel", 0.0) or 0.0)
    dsm_gsd = max(gsd, 2.5 * vox) if vox > 0 else gsd
    W = max(2, int(round((hi[0] - lo[0]) / gsd)))
    H = max(2, int(round((hi[1] - lo[1]) / gsd)))
    x0, y0 = float(lo[0]), float(lo[1])
    x1, y1 = x0 + W * gsd, y0 + H * gsd
    log(f"orthophoto {W}x{H} at GSD {gsd:.4f} m")

    dsm, mask, _ = rasterize_dsm(pts, (x0, y0, x1, y1), dsm_gsd, percentile=90.0)
    coverage = float(mask.mean())
    dsm = smooth_fill(dsm, mask, cfg.smooth_dsm)
    log(f"  DSM coverage {coverage * 100:.1f}%")
    tick(0.12)
    if dsm.shape != (H, W):
        # heights come from the coarse, reliable grid; the colour sheet keeps
        # the requested resolution
        dsm = cv2.resize(dsm, (W, H), interpolation=cv2.INTER_CUBIC)
        # remove the millimetre roughness of the coarse grid so the
        # hillshade shows the terrain, not the interpolation
        dsm = cv2.GaussianBlur(dsm, (0, 0), 2.5)

    # world grid
    xs = x0 + (np.arange(W) + 0.5) * gsd
    ys = y1 - (np.arange(H) + 0.5) * gsd
    GX, GY = np.meshgrid(xs, ys)
    world = np.stack([GX, GY, dsm], axis=-1).reshape(-1, 3)

    # surface normal from the DSM (for incidence weighting)
    dzdx = sobel(dsm, axis=1) / (8.0 * gsd)
    dzdy = sobel(dsm, axis=0) / (8.0 * gsd)
    normal = np.stack([-dzdx, -dzdy, np.ones_like(dsm)], axis=-1)
    normal /= np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-9)

    acc = np.zeros((H * W, 3), np.float64)
    wsum = np.zeros(H * W, np.float64)
    best_score = np.full(H * W, -1.0, np.float32)
    best_rgb = np.zeros((H * W, 3), np.uint8)

    world32 = np.ascontiguousarray(world.reshape(H, W, 3), np.float32)
    normal32 = np.ascontiguousarray(normal, np.float32)
    use_gpu = False
    try:
        from . import gpu as gpu_mod
        use_gpu = bool(gpu_mod.load())
    except Exception:  # noqa: BLE001 - the cpu path below always works
        use_gpu = False

    n_views = max(len(dense.views), 1)
    for n_view, view in enumerate(dense.views):
        tick(0.12 + 0.76 * n_view / n_views)
        wcam = dense.work_cams[view]
        depth = dense.depths[view]
        if depth is None or not np.any(depth > 0):
            continue
        img = dense.work_images[view]
        Hw, Ww = depth.shape
        # splat the depth map a little so the visibility test also covers the
        # small holes that the left-right check leaves behind
        depth = cv2.dilate(depth, np.ones((5, 5), np.float32))
        if use_gpu:
            try:
                w_g, col_g = gpu_mod.ortho_view(
                    world32, normal32, img, depth, wcam.R, wcam.t,
                    (wcam.model.f, wcam.model.cx, wcam.model.cy, wcam.model.k1),
                    wcam.center, cfg.feather_px)
                w = w_g.reshape(-1)
                if np.any(w > 0):
                    col = col_g.reshape(-1, 3)
                    acc += col.astype(np.float64) * w[:, None]
                    wsum += w
                    better = w > best_score
                    best_score = np.where(better, w, best_score)
                    best_rgb[better] = col[better]
                    log(f"  contributed view {view}: {int(np.sum(w > 0))} pixels")
                continue
            except Exception as exc:  # noqa: BLE001 - fall back to the cpu path
                log(f"  gpu ortho failed ({exc}); using the cpu path")
                use_gpu = False
        uv, zc, ok = wcam.project_depth(world)
        ok &= (uv[:, 0] > 1) & (uv[:, 0] < Ww - 2) & (uv[:, 1] > 1) & (uv[:, 1] < Hw - 2)
        # z-buffer visibility test against the dense depth of this view
        du = np.clip(np.round(uv[:, 0]).astype(np.int32), 0, Ww - 1)
        dv = np.clip(np.round(uv[:, 1]).astype(np.int32), 0, Hw - 1)
        q = depth[dv, du]
        z_obs = np.where(q > 0, 1.0 / np.maximum(q, 1e-9), 0.0)
        rel = np.abs(zc - z_obs) / np.maximum(z_obs, 1e-9)
        ok &= (q > 0) & (rel < 0.08)
        # incidence angle
        C = wcam.center
        v = world - C[None, :]
        dist = np.linalg.norm(v, axis=1)
        v /= np.maximum(dist, 1e-9)[:, None]
        cosang = np.abs(np.sum(normal.reshape(-1, 3) * v, axis=1))
        ok &= cosang > 0.25
        # border feathering
        border = np.minimum.reduce([uv[:, 0], uv[:, 1], Ww - 1 - uv[:, 0], Hw - 1 - uv[:, 1]])
        feather = np.clip(border / max(cfg.feather_px, 1.0), 0.0, 1.0)
        w = (cosang ** 2) * feather / np.maximum(dist, 1e-6)
        w = np.where(ok, w, 0.0)
        if not np.any(w > 0):
            continue
        # bilinear colour sample
        map_x = uv[:, 0].astype(np.float32).reshape(H, W)
        map_y = uv[:, 1].astype(np.float32).reshape(H, W)
        col = cv2.remap(img, map_x, map_y, cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_CONSTANT, borderValue=0).reshape(-1, 3)
        acc += col.astype(np.float64) * w[:, None]
        wsum += w
        score = w  # best-view alternative
        better = score > best_score
        best_score = np.where(better, score, best_score)
        best_rgb[better] = col[better]
        log(f"  contributed view {view}: {int(np.sum(w > 0))} pixels")

    covered = wsum > 0
    out = np.zeros((H * W, 3), np.uint8)
    if cfg.blend_mode == "best":
        out[covered] = best_rgb[covered]
    else:
        out[covered] = np.clip(acc[covered] / wsum[covered, None], 0, 255).astype(np.uint8)
    rgb = out.reshape(H, W, 3)
    cov2 = covered.reshape(H, W)
    # fill small internal gaps by inpainting so the sheet reads as one image
    alpha = np.where(cov2, 255, 0).astype(np.uint8)
    if cfg.fill_holes and cov2.any() and not cov2.all():
        k = np.ones((31, 31), np.uint8)
        inside = cv2.morphologyEx(cov2.astype(np.uint8), cv2.MORPH_CLOSE, k).astype(bool)
        holes = (inside & ~cov2).astype(np.uint8)
        if holes.any():
            filled = cv2.inpaint(rgb, holes, 4, cv2.INPAINT_TELEA)
            rgb = np.where(holes[..., None] > 0, filled, rgb)
            alpha = np.where(inside, 255, alpha).astype(np.uint8)
    rgb[alpha == 0] = 0
    # normalised confidence: sum of weights, scaled to 0..255
    conf = np.zeros(H * W, np.float32)
    if covered.any():
        wmax = np.percentile(wsum[covered], 98)
        conf[covered] = np.clip(wsum[covered] / max(wmax, 1e-9) * 255, 0, 255)
    conf = conf.reshape(H, W).astype(np.uint8)

    tick(0.94)
    hs = hillshade(dsm, gsd)
    stats = {
        "width": W, "height": H, "gsd": float(gsd),
        "coverage": float(covered.mean()),
        "dsm_coverage": coverage,
        "gpu": bool(use_gpu),
        "seconds": round(time.time() - t0, 2),
    }
    log(f"orthophoto done: coverage {stats['coverage'] * 100:.1f}% in {stats['seconds']}s")
    tick(1.0)
    return OrthoResult(rgb=rgb, alpha=alpha, confidence=conf, dsm=dsm, hillshade=hs,
                       origin_x=x0, origin_y=y0, gsd=gsd, width=W, height=H,
                       stats=stats)


def save_ortho(out_dir, ortho: OrthoResult, log=None) -> dict:
    from pathlib import Path
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    io_utils.write_image(out / "orthophoto.png", ortho.rgb)
    io_utils.write_image(out / "orthophoto_confidence.png", np.dstack([
        ortho.confidence, ortho.confidence, ortho.confidence]))
    io_utils.write_image(out / "hillshade.png", ortho.hillshade)
    dsm_vis = ortho.dsm.copy()
    lo, hi = np.percentile(dsm_vis, [2, 98])
    dsm_vis = np.clip((dsm_vis - lo) / max(hi - lo, 1e-9) * 255, 0, 255).astype(np.uint8)
    io_utils.write_image(out / "dsm.png", cv2.applyColorMap(dsm_vis, cv2.COLORMAP_TURBO)[:, :, ::-1])
    io_utils.write_geotiff(out / "dsm.tif", ortho.dsm, ortho.origin_x, ortho.origin_y, ortho.gsd)
    io_utils.write_world_file(out / "orthophoto.pgw", ortho.origin_x, ortho.origin_y,
                              ortho.gsd, ortho.width, ortho.height)
    io_utils.write_world_file(out / "dsm.tfw", ortho.origin_x, ortho.origin_y,
                              ortho.gsd, ortho.width, ortho.height)
    if log:
        log(f"  saved orthophoto.png, dsm.tif, hillshade.png")
    return {"ortho": "orthophoto.png", "dsm": "dsm.tif", "hillshade": "hillshade.png",
            "gsd": ortho.gsd, "size": [ortho.width, ortho.height],
            "origin": [ortho.origin_x, ortho.origin_y]}
