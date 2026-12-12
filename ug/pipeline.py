"""End-to-end reconstruction pipeline and quality presets."""

from __future__ import annotations

import os
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from . import gpu, hints as hints_mod, io_utils, stereo as stereo_mod
from .dfm import DFMConfig, depth_from_motion
from .metrics import evaluate
from .mvs import MVSConfig, dense_reconstruct
from .ortho import OrthoConfig, generate_orthophoto, save_ortho
from .sfm import SfMConfig, reconstruct, save_sfm


# ----------------------------------------------------------------------------
# Presets
# ----------------------------------------------------------------------------

PRESETS = {
    "fast": dict(
        sfm=dict(n_features=4000, min_pair_inliers=18),
        mvs=dict(max_width=800, coarse_scale=0.3, coarse_planes=56,
                 refine_offsets=2, refine_passes=1, mesh_stride=4, n_neighbors=3,
                 mid_scale=0.0, slant_refine=False, min_confidence=0.0,
                 lr_neighbors=3),
        ortho=dict(max_pixels=1200),
    ),
    "balanced": dict(
        sfm=dict(n_features=6000),
        mvs=dict(max_width=1100, coarse_scale=0.25, coarse_planes=72,
                 refine_offsets=3, refine_passes=2, mesh_stride=3, n_neighbors=3,
                 mid_scale=0.5, mid_planes=48, slant_refine=False,
                 min_confidence=0.0, lr_neighbors=4),
        ortho=dict(max_pixels=1600),
    ),
    "high": dict(
        sfm=dict(n_features=8000),
        mvs=dict(max_width=1400, coarse_scale=0.25, coarse_planes=88,
                 refine_offsets=3, refine_passes=2, mesh_stride=3, n_neighbors=3,
                 mid_scale=0.5, mid_planes=48, slant_refine=False,
                 min_confidence=0.0, lr_neighbors=4),
        ortho=dict(max_pixels=2000),
    ),
    "ultra": dict(
        sfm=dict(n_features=12000),
        mvs=dict(max_width=1800, coarse_scale=0.22, coarse_planes=112,
                 refine_offsets=4, refine_passes=3, mesh_stride=2, n_neighbors=3,
                 mid_scale=0.4, mid_planes=56, slant_refine=True,
                 min_confidence=0.0, lr_neighbors=5),
        ortho=dict(max_pixels=2800),
    ),
}


# Where each stage sits on the overall 0..1 bar.  The ranges are sized by
# how long a stage usually takes, so the bar moves at a steady rate.
STAGE_RANGES = {
    "load": (0.00, 0.02),
    "sfm": (0.02, 0.36),
    "dense": (0.36, 0.78),
    "ortho": (0.78, 0.88),
    "dfm": (0.88, 0.92),
    "evaluate": (0.92, 0.98),
    "report": (0.98, 1.00),
}


def stage_fraction(stage: str, sub: float) -> float:
    """Overall fraction for a point inside one stage."""
    lo, hi = STAGE_RANGES.get(stage, (0.0, 1.0))
    return lo + (hi - lo) * max(0.0, min(1.0, float(sub)))


def stage_map(overall: float) -> dict:
    """Per-stage 0..1 fractions for one overall fraction."""
    out = {}
    for name, (lo, hi) in STAGE_RANGES.items():
        if overall >= hi:
            out[name] = 1.0
        elif overall <= lo:
            out[name] = 0.0
        else:
            out[name] = (overall - lo) / (hi - lo)
    return out


@dataclass
class PipelineConfig:
    quality: str = "high"
    focal_px: float | None = None
    max_images: int | None = None
    self_calibrate: bool = True
    run_dense: bool = True
    run_ortho: bool = True
    run_dfm: bool = True
    evaluate: bool = True
    align_up: bool = True
    threads: int = 0          # 0 = all cores (capped at 16)
    gpu: str = "auto"          # auto | on | off
    marker_size: float = 0.0  # ArUco square side in metres (0 = off)
    marker_dict: str = "DICT_4X4_50"
    stereo_distance: float = 0.0  # stereo camera distance in metres (0 = off)
    hints_path: str | None = None  # default: hints.json next to the images
    keep_working: bool = False


@dataclass
class Progress:
    callback: Callable[[str, str, float], None] | None = None
    log_path: Path | None = None

    def __call__(self, stage: str, message: str, fraction: float = 0.0) -> None:
        line = f"[{stage}] {message}"
        # the bar ticks many times with the same text: write each line once
        if self.log_path is not None and line != self._last:
            self._last = line
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(line + "\n")
        if self.callback is not None:
            self.callback(stage, message, fraction)

    _last: str | None = None


def _scene_mask(points: np.ndarray, centers: np.ndarray):
    """Keep points near the camera rig; a few infinite points are harmless
    in the adjustment but harmful in viewers and bounding boxes."""
    if len(points) == 0:
        return np.zeros(0, bool)
    c = np.median(centers, axis=0)
    d = np.linalg.norm(np.asarray(points, np.float64) - c[None, :], axis=1)
    lim = max(float(np.percentile(d, 99)) * 5.0, 1e-6)
    return d < lim


def _load_images(images_dir, max_images=None, max_width=2000, on_image=None):
    files = io_utils.list_images(images_dir)
    if not files:
        raise FileNotFoundError(f"no images in {images_dir}")
    if max_images:
        files = files[:int(max_images)]
    images, names = [], []
    size = None
    for n_done, p in enumerate(files, start=1):
        if on_image is not None:
            on_image(n_done, len(files))
        img = io_utils.read_image(p)
        if img.shape[1] > max_width:
            s = max_width / img.shape[1]
            img = cv2.resize(img, (int(round(img.shape[1] * s)), int(round(img.shape[0] * s))),
                             interpolation=cv2.INTER_AREA)
        if size is None:
            size = img.shape[:2]
        elif img.shape[:2] != size:
            raise ValueError(f"image sizes differ: {p.name} is {img.shape[1]}x{img.shape[0]}, "
                             f"expected {size[1]}x{size[0]}")
        images.append(img)
        names.append(str(p))
    return images, names


def run(images_dir, out_dir, cfg: PipelineConfig | None = None,
        progress_cb: Callable | None = None) -> dict:
    """Run the complete reconstruction and write all products to ``out_dir``."""
    cfg = cfg or PipelineConfig()
    if cfg.marker_size > 0:
        from .aruco import DICTS
        if cfg.marker_dict not in DICTS:
            raise ValueError(f"unknown ArUco dictionary {cfg.marker_dict!r}; "
                             f"use one of {', '.join(DICTS)}")
        if cfg.marker_size > 100:
            raise ValueError("the ArUco marker size must be 100 m or less")
    stereo_mod.check_distance(cfg.stereo_distance)
    if cfg.stereo_distance > 0:
        # fail on bad names before the images are read
        files = io_utils.list_images(images_dir)
        if cfg.max_images:
            files = files[:int(cfg.max_images)]
        stereo_mod.require_pairs([p.name for p in files])
    if cfg.threads < 1:
        cfg.threads = min(16, os.cpu_count() or 8)
    gpu.configure(cfg.gpu)      # the command line wins over UG_GPU
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "sparse").mkdir(exist_ok=True)
    (out / "dense").mkdir(exist_ok=True)
    (out / "ortho").mkdir(exist_ok=True)
    log_path = out / "log.txt"
    log_path.write_text("", encoding="utf-8")
    # one run per folder at a time, across processes
    lock = out / ".running"
    try:
        fd = os.open(str(lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, str(os.getpid()).encode())
        os.close(fd)
    except FileExistsError:
        pass
    progress = Progress(progress_cb, log_path)
    progress._last = None
    preset = PRESETS.get(cfg.quality, PRESETS["high"])
    t_all = time.time()

    progress("load", "reading images", stage_fraction("load", 0.0))
    images, paths = _load_images(
        images_dir, cfg.max_images,
        on_image=lambda k, n: progress("load", f"reading image {k}/{n}",
                                      stage_fraction("load", 0.92 * k / max(n, 1))))
    names = [Path(p).name for p in paths]
    progress("load", f"{len(images)} images, {images[0].shape[1]}x{images[0].shape[0]}",
             stage_fraction("load", 0.96))
    hints_file = Path(cfg.hints_path) if cfg.hints_path else None
    if hints_file is None:
        primary = hints_mod.path_for(images_dir)
        if primary.is_file():
            hints_file = primary
        else:
            fallback = Path(images_dir) / "hints.json"
            if fallback != primary and fallback.is_file():
                hints_file = fallback
    hints = []
    if hints_file is not None and hints_file.is_file():
        try:
            hints = hints_mod.load(hints_file)
            if hints:
                s = hints_mod.summary(hints)
                progress("load", f"{s['objects']} object hint(s), {s['regions']} boxes",
                         stage_fraction("load", 0.97))
        except Exception as exc:  # a broken hint file must not stop the run
            progress("load", f"object hints ignored: {type(exc).__name__}: {exc}",
                     stage_fraction("load", 0.97))
    if cfg.gpu != "off":
        progress("load", gpu.status_line(), stage_fraction("load", 1.0))

    # ---------------- SfM ----------------
    sfm_msg = {"text": "structure from motion"}
    sfm_frac = {"v": 0.0}

    def sfm_log(msg: str) -> None:
        sfm_msg["text"] = msg
        progress("sfm", msg, stage_fraction("sfm", sfm_frac["v"]))

    def sfm_tick(f: float) -> None:
        sfm_frac["v"] = f
        progress("sfm", sfm_msg["text"], stage_fraction("sfm", f))

    sfm_cfg = SfMConfig(threads=cfg.threads, f_init=cfg.focal_px,
                        self_calibrate=cfg.self_calibrate, gpu=cfg.gpu,
                        marker_size=cfg.marker_size, marker_dict=cfg.marker_dict,
                        stereo_distance=cfg.stereo_distance,
                        verbose=sfm_log, progress=sfm_tick)
    t0 = time.time()
    sfm = reconstruct(images, paths, sfm_cfg, feature_cache_dir=out / ".cache",
                      hints=hints or None)
    sfm_seconds = time.time() - t0
    progress("sfm", f"reconstruction finished in {sfm_seconds:.1f}s",
             stage_fraction("sfm", 0.98))

    # the model has an arbitrary frame; rotate it so the camera ring is
    # horizontal, which makes the DSM and the orthophoto upright
    up_used = None
    if cfg.align_up and len(sfm.cameras) >= 5:
        from .geo import estimate_up, rotation_between
        cen = np.array([c.center for c in sfm.cameras.values()])
        vd = np.array([c.view_dir for c in sfm.cameras.values()])
        up = estimate_up(cen, vd)
        if up is not None:
            R_align = rotation_between(up, np.array([0.0, 0.0, 1.0]))
            for cam in sfm.cameras.values():
                # world points become X' = R_align X, so R' = R R_align^T
                cam.R = cam.R @ R_align.T
            sfm.points = np.asarray(sfm.points) @ R_align.T
            up_used = up.tolist()
            progress("sfm", "model aligned to the camera plane (z up)",
                     stage_fraction("sfm", 0.99))

    # sparse products (drop the few points that landed at infinity)
    keep = _scene_mask(sfm.points, np.array([c.center for c in sfm.cameras.values()]))
    io_utils.write_ply(out / "sparse" / "points.ply", sfm.points[keep],
                       colors=sfm.point_colors[keep],
                       comments=["Ultragrametry sparse reconstruction"])
    save_sfm(out / "sparse" / "sfm.json", sfm, names)
    cams_json = [{"index": i, "name": names[i],
                  "center": sfm.cameras[i].center.tolist(),
                  "R": sfm.cameras[i].R.tolist(),
                  "t": sfm.cameras[i].t.tolist(),
                  "f": sfm.cameras[i].model.f,
                  "width": sfm.cameras[i].model.width,
                  "height": sfm.cameras[i].model.height}
                 for i in sorted(sfm.cameras)]
    io_utils.write_json(out / "sparse" / "cameras.json", cams_json)
    progress("sfm", f"{sfm.stats['registered']} cameras, {sfm.stats['points']} points",
             stage_fraction("sfm", 1.0))

    # ---------------- dense MVS ----------------
    dense = None
    dense_stats = {}
    ortho = None
    ortho_stats = {}
    dfm_stats = {}
    if cfg.run_dense:
        dense_msg = {"text": "multi-view stereo (hierarchical plane sweep)"}
        dense_frac = {"v": 0.0}

        def dense_log(msg: str) -> None:
            dense_msg["text"] = msg
            progress("dense", msg, stage_fraction("dense", dense_frac["v"]))

        def dense_tick(f: float) -> None:
            dense_frac["v"] = f
            progress("dense", dense_msg["text"], stage_fraction("dense", f))

        progress("dense", dense_msg["text"], stage_fraction("dense", 0.0))
        mvs_kw = dict(preset["mvs"])
        # more views in flight only contend for one GPU
        mvs_kw["threads"] = min(int(cfg.threads), 8)
        mvs_kw["gpu"] = cfg.gpu
        mvs_cfg = MVSConfig(**mvs_kw, verbose=dense_log, progress=dense_tick)
        try:
            dense = dense_reconstruct({i: images[i] for i in sfm.cameras},
                                      sfm.cameras, sfm.model,
                                      sparse_points=sfm.points, visible=sfm.visible,
                                      cfg=mvs_cfg)
            dense_stats = dense.stats
            io_utils.write_ply(out / "dense" / "cloud.ply", dense.points,
                               colors=dense.colors, normals=dense.normals,
                               comments=["Ultragrametry dense cloud (MVS)"])
            if dense.vertices is not None and dense.faces is not None:
                io_utils.write_ply(out / "dense" / "mesh.ply", dense.vertices,
                                   colors=dense.vertex_colors, faces=dense.faces,
                                   comments=["Ultragrametry mesh"])
                io_utils.write_obj(out / "dense" / "mesh.obj", dense.vertices,
                                   colors=dense.vertex_colors, faces=dense.faces)
            progress("dense", f"{dense_stats.get('points', 0)} points",
                     stage_fraction("dense", 1.0))
        except Exception as exc:  # keep sparse results if dense fails
            progress("dense", f"dense reconstruction failed: {exc}",
                     stage_fraction("dense", 1.0))
            dense_stats = {"failed": True, "error": f"{type(exc).__name__}: {exc}"}
            (out / "dense" / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")

    # ---------------- orthophoto ----------------
    if cfg.run_ortho and dense is not None:
        ortho_msg = {"text": "orthorectification"}
        ortho_frac = {"v": 0.0}

        def ortho_log(msg: str) -> None:
            ortho_msg["text"] = msg
            progress("ortho", msg, stage_fraction("ortho", ortho_frac["v"]))

        def ortho_tick(f: float) -> None:
            ortho_frac["v"] = f
            progress("ortho", ortho_msg["text"], stage_fraction("ortho", f))

        progress("ortho", ortho_msg["text"], stage_fraction("ortho", 0.0))
        ocfg = OrthoConfig(**preset["ortho"], verbose=ortho_log, progress=ortho_tick)
        try:
            ortho = generate_orthophoto(dense, images, ocfg)
            ortho_stats = save_ortho(
                out / "ortho", ortho,
                log=lambda s: progress("ortho", s, stage_fraction("ortho", 0.99)))
            ortho_stats.update(ortho.stats)
        except Exception as exc:
            progress("ortho", f"orthophoto failed: {exc}", stage_fraction("ortho", 1.0))
            ortho_stats = {"failed": True, "error": f"{type(exc).__name__}: {exc}"}
            (out / "ortho" / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")

    # ---------------- depth from motion ----------------
    if cfg.run_dfm and dense is not None and len(sfm.cameras) >= 2:
        progress("dfm", "depth from dense optical flow", stage_fraction("dfm", 0.05))
        try:
            views = sorted(sfm.cameras)
            a = views[0]
            # dense flow needs overlap more than baseline: try the closest
            # neighbours in direction and keep the pair that actually flows
            cands = []
            for b in views[1:]:
                ang = np.degrees(np.arccos(np.clip(
                    float(sfm.cameras[a].view_dir @ sfm.cameras[b].view_dir), -1, 1)))
                if ang >= 5.0:
                    cands.append((ang, b))
            cands.sort()
            best = None
            for ang, b in cands[:3]:
                res = depth_from_motion(images[a], images[b], sfm.cameras[a], sfm.cameras[b],
                                        DFMConfig(work_width=960,
                                                  verbose=lambda s: progress(
                                                      "dfm", s, stage_fraction("dfm", 0.5))))
                vf = float(res["stats"].get("valid_fraction", 0.0))
                if best is None or vf > best[0]:
                    best = (vf, b, ang, res)
            if best:
                _vf, b, ang, res = best
                d = res["depth"]
                vis = cv2.applyColorMap(
                    np.clip(d / max(d.max(), 1e-6) * 255, 0, 255).astype(np.uint8),
                    cv2.COLORMAP_TURBO)[:, :, ::-1]
                io_utils.write_image(out / "dense" / "dfm_depth.png", vis)
                io_utils.write_ply(out / "dense" / "dfm_cloud.ply",
                                   res["cloud"]["points"], colors=res["cloud"]["colors"],
                                   comments=["depth from motion"])
                dfm_stats = res["stats"]
                dfm_stats["pair"] = [int(a), int(b)]
                dfm_stats["angle_deg"] = float(ang)
        except Exception as exc:
            progress("dfm", f"depth-from-motion failed: {exc}", stage_fraction("dfm", 1.0))
        progress("dfm", "depth from motion done", stage_fraction("dfm", 1.0))

    # ---------------- accuracy ----------------
    accuracy = {}
    gt_dir = Path(images_dir).parent / "gt"
    if cfg.evaluate and gt_dir.exists():
        progress("evaluate", "accuracy assessment against ground truth",
                 stage_fraction("evaluate", 0.05))
        try:
            accuracy = evaluate(sfm, dense, ortho, gt_dir,
                                verbose=lambda s: progress(
                                    "evaluate", s, stage_fraction("evaluate", 0.5)))
        except Exception as exc:
            progress("evaluate", f"evaluation failed: {exc}", stage_fraction("evaluate", 1.0))
        progress("evaluate", "accuracy check done", stage_fraction("evaluate", 1.0))

    # ---------------- report ----------------
    report = {
        "dataset": str(Path(images_dir).resolve()),
        "images": len(images),
        "image_size": [int(images[0].shape[1]), int(images[0].shape[0])],
        "quality": cfg.quality,
        "seconds": round(time.time() - t_all, 2),
        "sfm": sfm.stats,
        "up_aligned": up_used is not None,
        "gpu": gpu.info(),
        "dense": dense_stats,
        "orthophoto": ortho_stats,
        "depth_from_motion": dfm_stats,
        "accuracy": accuracy,
        "outputs": {
            "sparse_cloud": "sparse/points.ply",
            "sparse_model": "sparse/sfm.json",
            "cameras": "sparse/cameras.json",
            "dense_cloud": "dense/cloud.ply" if dense is not None else None,
            "mesh": "dense/mesh.ply" if dense is not None and dense.faces is not None else None,
            "orthophoto": "ortho/orthophoto.png" if ortho is not None else None,
            "dsm": "ortho/dsm.tif" if ortho is not None else None,
            "hillshade": "ortho/hillshade.png" if ortho is not None else None,
        },
    }
    if sfm.stats.get("hints"):
        report["hints"] = sfm.stats["hints"]
    progress("report", "writing the report", stage_fraction("report", 0.5))
    io_utils.write_json(out / "report.json", report)
    try:
        lock.unlink()
    except OSError:
        pass
    progress("done", f"finished in {report['seconds']:.0f}s", 1.0)
    return report
