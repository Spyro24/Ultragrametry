"""Incremental Structure from Motion with self-calibrating bundle adjustment.

The reconstruction keeps *explicit point observations*.  Besides the
feature tracks, every verified image pair is used to extend points into
newly registered views (the classical "track extension" used by production
photogrammetry systems).  This keeps the reconstruction connected even when
feature tracks are short, which is common in wide-baseline image sets.

Steps
-----
1. SIFT/rootSIFT features and pairwise matching verified with USAC-MAGSAC
   on both the fundamental and the essential matrix, plus a guided second
   matching pass inside the epipolar band.
2. Feature tracks with a consistency test, used to seed 3-D points.
3. Two-view initialisation from a central pair in the largest strong group
   (pose from E, cheirality and parallax checks).
4. Incremental EPnP-RANSAC registration, then point extension through all
   verified pairs to the solved views.
5. Triangulation of new tracks, robust sparse bundle adjustment after each
   registration, persistent outlier rejection.
6. Final self-calibrating adjustment (focal length + radial distortion).
"""

from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Callable

import cv2
import numpy as np

from . import features as feat_mod
from . import hints as hints_mod
from . import matching as match_mod
from . import stereo as stereo_mod
from .ba import BAConfig, BAResult, bundle_adjust
from .camera import Camera, CameraModel, focal_guess, principal_point
from .geo import rodrigues
from .io_utils import exif_focal_px


# ----------------------------------------------------------------------------
# Configuration / result
# ----------------------------------------------------------------------------

@dataclass
class SfMConfig:
    n_features: int = 8000
    ratio: float = 0.82
    ransac_px: float = 2.5
    min_pair_inliers: int = 20
    min_track_len: int = 2
    min_parallax_deg: float = 0.6
    min_register_inliers: int = 6
    scale_fallback: bool = True  # pose a weak view from the model's scale
    max_reproj_px: float = 6.0
    final_reproj_px: float = 3.0
    f_init: float | None = None
    k1_init: float = 0.0
    self_calibrate: bool = True
    min_cams_for_selfcal: int = 5
    ba_max_iters: int = 12      # incremental adjustment (final one uses 50)
    ba_stride: int = 0           # 0 = auto: 1 for small sets, 4 for large
    pair_min_images: int = 64    # above this, match candidate pairs only
    pair_window: int = 4         # near frames in file order
    pair_top_k: int = 10         # most similar views by global descriptor
    threads: int = 8
    gpu: str = "auto"
    marker_size: float = 0.0       # ArUco square side in metres (0 = off)
    marker_dict: str = "DICT_4X4_50"
    stereo_distance: float = 0.0   # stereo camera distance in metres (0 = off)
    use_cache: bool = True
    verbose: Callable[[str], None] | None = None
    progress: Callable[[float], None] | None = None   # 0..1 of the SfM stage


@dataclass
class SfMResult:
    cameras: dict[int, Camera]
    points: np.ndarray
    point_colors: np.ndarray
    visible: dict[int, np.ndarray]          # image -> point indices
    observations: dict[int, dict[int, np.ndarray]]  # point -> {image: xy}
    tracks: match_mod.Tracks | None
    model: CameraModel
    stats: dict = field(default_factory=dict)
    pairs: list = field(default_factory=list)


# ----------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------

def _default_model(images, paths, cfg, log):
    """Return the shared camera model and whether its focal length is known."""
    h, w = images[0].shape[:2]
    cx, cy = principal_point(w, h)
    f = None
    known = False
    if cfg.f_init:
        f = float(cfg.f_init)
        known = True
        log(f"initial focal length {f:.1f}px (from options)")
    else:
        if paths:
            f = exif_focal_px(paths[0], w)
        if f:
            known = True
            log(f"initial focal length {f:.1f}px (from EXIF)")
        else:
            f = focal_guess(w, h)
            log(f"initial focal length {f:.1f}px (guess; use --focal for better results)")
    return CameraModel(f=f, cx=cx, cy=cy, k1=cfg.k1_init, width=w, height=h), known


def triangulate_linear(Ps: np.ndarray, xs: np.ndarray, iters: int = 3):
    """Multi-view triangulation (DLT followed by Gauss-Newton refinement)."""
    m = len(Ps)
    A = np.zeros((2 * m, 4))
    for i in range(m):
        P = Ps[i]
        x, y = xs[i]
        A[2 * i] = x * P[2] - P[0]
        A[2 * i + 1] = y * P[2] - P[1]
    try:
        _, _, Vt = np.linalg.svd(A, full_matrices=False)
    except np.linalg.LinAlgError:
        return None
    Xh = Vt[-1]
    if abs(Xh[3]) < 1e-14:
        return None
    X = Xh[:3] / Xh[3]
    for _ in range(iters):
        JtJ = np.zeros((3, 3))
        Jtr = np.zeros(3)
        for i in range(m):
            P = Ps[i]
            p = P @ np.append(X, 1.0)
            if p[2] <= 1e-12:
                return None
            u, v = p[0] / p[2], p[1] / p[2]
            r = np.array([u - xs[i, 0], v - xs[i, 1]])
            du = (P[0, :3] - u * P[2, :3]) / p[2]
            dv = (P[1, :3] - v * P[2, :3]) / p[2]
            J = np.stack([du, dv])
            JtJ += J.T @ J
            Jtr += J.T @ r
        try:
            dX = np.linalg.solve(JtJ + 1e-10 * np.eye(3), -Jtr)
        except np.linalg.LinAlgError:
            break
        X = X + dX
        if np.linalg.norm(dX) < 1e-9 * (1 + np.linalg.norm(X)):
            break
    return X


def _triangulate_observations(cams: list[Camera], xy: np.ndarray, model: CameraModel):
    """Triangulate a point seen in the given cameras; returns X, rms, parallax."""
    Ps = np.array([np.hstack([c.R, c.t.reshape(3, 1)]) for c in cams])
    xs = np.array([model.normalize(x[None, :])[0] for x in xy])
    X = triangulate_linear(Ps, xs)
    if X is None or not np.all(np.isfinite(X)):
        return None, 1e9, 0.0
    errs = []
    for c, x in zip(cams, xy):
        uv, z, valid = c.project_depth(X[None, :])
        if not valid[0] or z[0] <= 1e-9:
            return None, 1e9, 0.0
        errs.append(float(np.linalg.norm(uv[0] - x)))
    centers = np.array([c.center for c in cams])
    v = centers - X[None, :]
    v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)
    ang = [np.degrees(np.arccos(np.clip(float(v[a] @ v[b]), -1, 1)))
           for a in range(len(cams)) for b in range(a + 1, len(cams))]
    return X, float(np.sqrt(np.mean(np.square(errs)))), float(np.median(ang)) if ang else 0.0


def _triangulate_two_batch(cam_a: Camera, cam_b: Camera, xy_a: np.ndarray,
                           xy_b: np.ndarray, model: CameraModel):
    """Vectorised two-view triangulation for many points at once.

    Same maths as ``_triangulate_observations`` for a pair: DLT followed by
    three Gauss-Newton steps, then the pixel rms and the parallax per point.
    Returns ``X (N,3), err (N,), angle_deg (N,)``; bad points get inf/nan.
    """
    a = model.normalize(np.asarray(xy_a, np.float64))
    b = model.normalize(np.asarray(xy_b, np.float64))
    n = len(a)
    Pa = np.hstack([cam_a.R, cam_a.t.reshape(3, 1)])
    Pb = np.hstack([cam_b.R, cam_b.t.reshape(3, 1)])
    A = np.empty((n, 4, 4), np.float64)
    A[:, 0] = a[:, 0:1] * Pa[2] - Pa[0]
    A[:, 1] = a[:, 1:2] * Pa[2] - Pa[1]
    A[:, 2] = b[:, 0:1] * Pb[2] - Pb[0]
    A[:, 3] = b[:, 1:2] * Pb[2] - Pb[1]
    try:
        _, vec = np.linalg.eigh(np.einsum("nki,nkj->nij", A, A))
    except np.linalg.LinAlgError:
        return np.full((n, 3), np.nan), np.full(n, np.inf), np.zeros(n)
    Xh = vec[:, :, 0]
    w = Xh[:, 3]
    ok = np.abs(w) > 1e-14
    X = np.zeros((n, 3))
    X[ok] = Xh[ok, :3] / w[ok, None]
    for _ in range(3):
        if not ok.any():
            break
        JtJ = np.zeros((n, 3, 3))
        Jtr = np.zeros((n, 3))
        front = np.ones(n, bool)
        for P, xs in ((Pa, a), (Pb, b)):
            ph = np.concatenate([X, np.ones((n, 1))], axis=1)
            p = ph @ P.T
            z = p[:, 2]
            front &= z > 1e-12
            zz = np.where(z > 1e-12, z, 1.0)
            u, v = p[:, 0] / zz, p[:, 1] / zz
            r = np.stack([u - xs[:, 0], v - xs[:, 1]], axis=1)
            du = (P[0:1, :3] - u[:, None] * P[2:3, :3]) / zz[:, None]
            dv = (P[1:2, :3] - v[:, None] * P[2:3, :3]) / zz[:, None]
            J = np.stack([du, dv], axis=1)
            JtJ += np.einsum("nki,nkj->nij", J, J)
            Jtr += np.einsum("nki,nk->ni", J, r)
        ok &= front
        try:
            dX = np.linalg.solve(JtJ + 1e-10 * np.eye(3), -Jtr)
        except np.linalg.LinAlgError:
            break
        X += dX
    X[~ok] = np.nan
    uva, za, va = cam_a.project_depth(X)
    uvb, zb, vb = cam_b.project_depth(X)
    good = (va & vb) & (za > 0) & (zb > 0) & np.isfinite(X).all(axis=1)
    ea = np.linalg.norm(uva - np.asarray(xy_a, np.float64), axis=1)
    eb = np.linalg.norm(uvb - np.asarray(xy_b, np.float64), axis=1)
    err = np.sqrt(0.5 * (ea * ea + eb * eb))
    err[~good] = np.inf
    va_c = cam_a.center - X
    vb_c = cam_b.center - X
    va_c /= np.maximum(np.linalg.norm(va_c, axis=1, keepdims=True), 1e-9)
    vb_c /= np.maximum(np.linalg.norm(vb_c, axis=1, keepdims=True), 1e-9)
    ang = np.degrees(np.arccos(np.clip(np.sum(va_c * vb_c, axis=1), -1.0, 1.0)))
    ang[~good] = 0.0
    return X, err, ang


def _pnp(model: CameraModel, points3d: np.ndarray, xy: np.ndarray,
         ransac_px: float = 3.0, name: str = ""):
    norm = model.normalize(xy)
    try:
        ok, rvec, tvec, inliers = cv2.solvePnPRansac(
            points3d.astype(np.float64), norm.astype(np.float64), np.eye(3), None,
            flags=cv2.SOLVEPNP_EPNP, iterationsCount=5000,
            reprojectionError=ransac_px / max(model.f, 1.0), confidence=0.9999)
    except cv2.error:
        return None, None
    if not ok or inliers is None or len(inliers) < 6:
        return None, None
    idx = inliers.ravel()
    try:
        rvec, tvec = cv2.solvePnPRefineLM(
            points3d[idx].astype(np.float64), norm[idx].astype(np.float64), np.eye(3), None,
            rvec, tvec, criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, 60, 1e-9))
    except cv2.error:
        pass
    cam = Camera(R=rodrigues(np.asarray(rvec).ravel()), t=np.asarray(tvec).ravel(),
                 model=model.copy(), name=name)
    uv, valid = cam.project(points3d[idx])
    err = np.linalg.norm(uv - xy[idx], axis=1)
    good = valid & (err < ransac_px)
    if good.sum() < 6:
        return None, None
    return cam, idx[good]


def _build_arrays(obs, cameras):
    """Flatten point observations into BA arrays."""
    cam_idx, pt_idx, uv = [], [], []
    chosen = {}
    for p, d in obs.items():
        for im, xy in d.items():
            if im not in cameras:
                continue
            cam_idx.append(im)
            pt_idx.append(p)
            uv.append(xy)
    return (np.array(cam_idx, np.int64), np.array(pt_idx, np.int64),
            np.array(uv, np.float64).reshape(-1, 2))


def _project_errors(cameras, points, cam_idx, pt_idx, uv):
    """Pixel reprojection error per observation, one projection per camera."""
    out = np.full(len(uv), np.inf)
    if len(uv) == 0:
        return out
    for im in np.unique(cam_idx):
        sel = cam_idx == im
        uv_p, valid = cameras[int(im)].project(points[pt_idx[sel]])
        e = np.linalg.norm(uv_p - uv[sel], axis=1)
        out[sel] = np.where(valid, e, np.inf)
    return out


def _reproj_errors(cameras, points, obs_arrays):
    cam_idx, pt_idx, uv = obs_arrays
    if len(uv) == 0:
        return np.zeros(0)
    out = _project_errors(cameras, points, cam_idx, pt_idx, uv)
    return out[np.isfinite(out)]


def _run_ba(cameras, points, obs_arrays, model, ba_cfg):
    cam_idx, pt_idx, uv = obs_arrays
    if len(uv) < 20 or len(cameras) < 2 or len(points) == 0:
        return cameras, points, model
    keys = sorted(cameras.keys())
    remap = {i: k for k, i in enumerate(keys)}
    cam_list = [cameras[i] for i in keys]
    c_new = np.array([remap[int(c)] for c in cam_idx])
    fixed = [remap[i] for i in ba_cfg.fix_cameras if i in remap] or [0]
    bcfg = BAConfig(**{**ba_cfg.__dict__, "fix_cameras": frozenset(fixed)})
    res: BAResult = bundle_adjust(cam_list, points, c_new, pt_idx, uv, model, bcfg)
    return {keys[k]: res.cameras[k] for k in range(len(cam_list))}, res.points, res.model


# ----------------------------------------------------------------------------
# Main reconstruction
# ----------------------------------------------------------------------------

def _largest_component(n: int, pairs) -> set[int]:
    """The biggest group of images that strong pairs connect."""
    parent = list(range(n))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for p in pairs:
        union(p.i, p.j)
    groups: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        groups[find(i)].append(i)
    return set(max(groups.values(), key=len)) if groups else set(range(n))


def reconstruct(images: list[np.ndarray], paths: list[str], cfg: SfMConfig | None = None,
                feature_cache_dir=None, hints: list[dict] | None = None) -> SfMResult:
    cfg = cfg or SfMConfig()
    log = cfg.verbose or (lambda s: None)
    tick = cfg.progress or (lambda f: None)
    t_start = time.time()
    n_img = len(images)
    if n_img < 2:
        raise ValueError("SfM needs at least two images")
    if cfg.marker_size > 0:
        from .aruco import DICTS, split_token
        if cfg.marker_dict not in DICTS:
            raise ValueError(f"unknown ArUco dictionary {cfg.marker_dict!r}; "
                             f"use one of {', '.join(DICTS)}")
    stereo_mod.check_distance(cfg.stereo_distance)
    tick(0.0)
    names = [str(p).split("/")[-1] for p in paths] if paths else [f"img{i}" for i in range(n_img)]
    stereo_pairs = None
    if cfg.stereo_distance > 0:
        stereo_pairs = stereo_mod.require_pairs(names)
        log(f"  stereo: {len(stereo_pairs)} L/R pair(s), camera distance "
            f"{cfg.stereo_distance:g} m")
    model, f_known = _default_model(images, paths, cfg, log)
    prior_f = 0.002 if f_known else 0.10
    tick(0.02)

    # ---------------- features ----------------
    log(f"[1/6] extracting SIFT features from {n_img} images ...")
    t0 = time.time()
    feats = None
    cache = None
    if feature_cache_dir is not None and cfg.use_cache:
        from pathlib import Path
        cache = Path(feature_cache_dir) / "features.npz"
        if cache.exists():
            try:
                feats = feat_mod.load_features(cache, names)
                log(f"  loaded cached features for {len(feats)} images")
            except Exception:
                feats = None
    feat_done = [0]

    def feat_log(msg):
        log(msg)
        if msg.startswith("features "):
            feat_done[0] += 1
            tick(0.03 + 0.10 * feat_done[0] / max(n_img, 1))

    if feats is None:
        feats = feat_mod.extract_all(images, names, n_features=cfg.n_features,
                                     verbose=feat_log, threads=cfg.threads)
        if cache is not None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            feat_mod.save_features(cache, feats)
    log(f"  {sum(len(f) for f in feats)} keypoints in {time.time() - t0:.1f}s")
    tick(0.14)

    # ---------------- user object hints (optional) ----------------
    hint_objects: list[dict] = []
    hint_stats: dict = {}
    if hints:
        sizes = [(im.shape[1], im.shape[0]) for im in images]
        hint_objects = hints_mod.prepare(hints, names, sizes, log=log)
        hint_stats = hints_mod.summary(hints)
        hint_stats["objects_used"] = len(hint_objects)
        hint_stats["objects_skipped"] = max(
            0, int(hint_stats.get("objects", 0)) - len(hint_objects))
        if hint_objects:
            marked = sum(len(o["boxes"]) for o in hint_objects)
            log(f"  object hints: {len(hint_objects)} objects, {marked} marked images")
        else:
            hint_stats.update({"features_added": 0, "region_matches": 0,
                               "new_matches": 0, "pairs_added": 0,
                               "pairs_extended": 0, "objects_matched": 0,
                               "objects_used": 0})
            log("  object hints: no object is marked in two loaded images; skipped")

    # ---------------- ArUco markers (optional) ----------------
    token_maps = None
    if cfg.marker_size > 0:
        try:
            from . import aruco as aruco_mod
            dets = aruco_mod.detect_markers(images, cfg.marker_dict, log, cfg.threads)
            if any(dets):
                token_maps = aruco_mod.add_to_features(feats, dets)
                tick(0.15)
        except Exception as exc:  # noqa: BLE001 - markers must never stop a run
            log(f"  ArUco skipped: {type(exc).__name__}: {exc}")
            token_maps = None

    # ---------------- matching ----------------
    full_pairs = n_img * (n_img - 1) // 2
    pair_list = None
    if n_img > cfg.pair_min_images:
        pair_list = match_mod.select_pairs(feats, window=cfg.pair_window,
                                           top_k=cfg.pair_top_k)
        log(f"[2/6] matching {len(pair_list)} of {full_pairs} image pairs "
            f"(nearby frames + similar views) ...")
    else:
        log(f"[2/6] matching {full_pairs} image pairs ...")
    t0 = time.time()
    # uint8 keeps the grey copies small; _patch_ncc converts the little
    # patches it reads, so a 200-image set does not need gigabytes here
    grays = [cv2.cvtColor(im, cv2.COLOR_RGB2GRAY) for im in images]
    mcfg = match_mod.MatchConfig(ratio=cfg.ratio, ransac_px=cfg.ransac_px,
                                 min_inliers=cfg.min_pair_inliers,
                                 min_angle_deg=cfg.min_parallax_deg,
                                 guided=True, threads=cfg.threads, gpu=cfg.gpu,
                                 progress=lambda f: tick(0.14 + 0.26 * f))
    pairs = match_mod.match_pairs(feats, model, mcfg, pairs=pair_list,
                                  verbose=log, gray_images=grays)
    if token_maps is not None:
        pairs = match_mod.add_marker_pairs(pairs, feats, token_maps, model,
                                           min_angle_deg=cfg.min_parallax_deg,
                                           verbose=log)
    if hint_objects:
        # grow the crop features only after normal matching, so the hint
        # cannot change the base pairs; it only adds or extends them below
        feats, n_hint = hints_mod.grow_features(feats, images, hint_objects, log=log)
        hint_stats["features_added"] = int(n_hint)
        pairs, hint_extra = hints_mod.enhance_pairs(pairs, feats, model,
                                                    hint_objects, cfg, log=log)
        hint_stats.update(hint_extra)
    if not pairs:
        raise RuntimeError("no image pair verified - are the images overlapping?")
    strong_pairs = [p for p in pairs if not getattr(p, "weak", False)]
    weak_pairs = [p for p in pairs if getattr(p, "weak", False)]
    if not strong_pairs:
        # a set with only borderline pairs still gets a model
        strong_pairs, weak_pairs = list(pairs), []
    log(f"  {len(pairs)} verified pairs in {time.time() - t0:.1f}s "
        f"({len(strong_pairs)} strong, {len(weak_pairs)} weak)")
    tick(0.42)

    # ---------------- tracks ----------------
    log("[3/6] building feature tracks ...")
    tick(0.44)
    tracks = match_mod.build_tracks(feats, strong_pairs, min_len=cfg.min_track_len,
                                    verbose=log)
    tick(0.50)
    if len(tracks) < 20:
        raise RuntimeError("too few feature tracks")

    # ---------------- initial pair ----------------
    log("[4/6] two-view initialisation ...")
    # Prefer a pair whose two views sit inside the graph, not a leaf pair
    # that has many points but no neighbours to grow into.
    degrees = {i: 0 for i in range(n_img)}
    for p in strong_pairs:
        degrees[p.i] += 1
        degrees[p.j] += 1
    largest = _largest_component(n_img, strong_pairs)
    strong_reach = set(largest)
    # When strong pairs leave many images out, the borderline links inside
    # the main group are still useful to build enough points for the rest.
    use_weak_inside = len(largest) < 0.8 * n_img

    def seed_order(min_angle: float):
        """Strong, central pairs with real parallax, best first.

        A pair with little parallax has a depth that a small pixel error can
        stretch by a large factor.  The whole model inherits that scale, so
        the seed needs both a wide angle and many points; a pair that merely
        has many neighbours is not enough.
        """
        sel = [p for p in strong_pairs
               if p.angle_deg >= min_angle and p.R is not None and p.t is not None
               and (len(largest) < 3 or (p.i in largest and p.j in largest))]
        return sorted(sel,
                      key=lambda p: (-(p.n_inliers * min(1.0, p.angle_deg / 4.0)),
                                     -min(degrees[p.i], degrees[p.j])))
    cameras: dict[int, Camera] = {}
    points = np.zeros((0, 3))
    obs: dict[int, dict[int, np.ndarray]] = {}
    feat_point: dict[tuple[int, int], int] = {}
    registered: set[int] = set()
    cur_model = model.copy()
    track_point: dict[int, int] = {}
    init_ok = False
    seed_pool: list = []
    seed_keys: set[tuple[int, int]] = set()
    # two degrees first; one degree is the floor of a usable depth, and a
    # smaller pair is only a last resort for sets that have nothing better
    for floor in (2.0, 1.0, 0.0):
        for p in seed_order(floor):
            key = (min(p.i, p.j), max(p.i, p.j))
            if key not in seed_keys:
                seed_keys.add(key)
                seed_pool.append(p)
    seed_pool = seed_pool[:12]
    for pm in seed_pool:
        ci = Camera(R=np.eye(3), t=np.zeros(3), model=model.copy(), name=names[pm.i])
        cj = Camera(R=pm.R, t=pm.t, model=model.copy(), name=names[pm.j])
        idx = match_mod.track_view_pairs(tracks, pm.i, pm.j)
        created = 0
        pts, objs = [], []
        for tt, ii, jj in idx:
            imgs_t, fs, xy = tracks.track(tt)
            X, err, ang = _triangulate_observations([ci, cj], xy, model)
            if X is None or err >= cfg.max_reproj_px or ang < cfg.min_parallax_deg:
                continue
            pts.append(X)
            objs.append((tt, imgs_t, fs, xy))
            created += 1
        if created < 20:
            continue
        cameras = {pm.i: ci, pm.j: cj}
        registered = {pm.i, pm.j}
        points = np.array(pts)
        obs, feat_point, track_point = {}, {}, {}
        for p, (tt, imgs_t, fs, xy) in enumerate(objs):
            d = {}
            for im, f, x in zip(imgs_t, fs, xy):
                im, f = int(im), int(f)
                d[im] = x
                feat_point[(im, f)] = p
            obs[p] = d
            track_point[tt] = p
        log(f"  initial pair {pm.i}-{pm.j}: {created} points "
            f"(parallax {pm.angle_deg:.1f} deg)")
        init_ok = True
        break
    if not init_ok:
        raise RuntimeError("two-view initialisation failed")

    ba_cfg = BAConfig(max_iters=20, robust_delta=4.0, fix_cameras=frozenset(),
                      fix_model=True, verbose=None)
    cameras, points, cur_model = _run_ba(cameras, points, _build_arrays(obs, cameras),
                                         cur_model, ba_cfg)
    log(f"  initial adjustment: {len(points)} points")
    # Fixed anchor for weak views: the seed's own object depth and centroid.
    seed_center = (np.asarray(points, float).mean(axis=0)
                   if len(points) >= 3 else None)
    seed_base = (float(np.median(np.linalg.norm(
        np.asarray(points, float) - cameras[pm.i].center[None, :], axis=1)))
        if seed_center is not None else 0.0)
    tick(0.56)

    # ---------------- incremental registration ----------------
    log("[5/6] incremental registration ...")
    t_inc = time.time()
    pairs_by_img: dict[int, list] = defaultdict(list)
    for pm in pairs:
        pairs_by_img[pm.i].append((pm.j, pm.idx_i, pm.idx_j))
        pairs_by_img[pm.j].append((pm.i, pm.idx_j, pm.idx_i))
    attempted: set[int] = set()
    bad: set[tuple[int, int]] = set()      # (point, image) rejected observations
    pair_by_key = {(min(p.i, p.j), max(p.i, p.j)): p for p in pairs}

    def register_by_pair(im: int):
        """Pose a new view from a verified pair with a solved view.

        The relative orientation of a verified pair is already known from
        the essential matrix; only the length of the baseline is missing.
        A 1-D search over that length against the few existing 3-D points
        fixes the pose even when EPnP has too little support.  The result is
        refined on all 2-D/3-D correspondences of the pair.
        """
        import scipy.optimize as opt
        for j, idx_i, idx_j in pairs_by_img.get(im, ()):
            if j not in registered:
                continue
            pm = pair_by_key.get((min(im, j), max(im, j)))
            if (pm is None or pm.R is None or pm.t is None
                    or getattr(pm, "weak", False)):
                continue
            if pm.i == j and pm.j == im:
                R_rel, t_rel = pm.R, pm.t
            elif pm.i == im and pm.j == j:
                R_rel, t_rel = pm.R.T, -pm.R.T @ pm.t
            else:
                continue
            p3p, p2p = [], []
            for a, b in zip(idx_i.tolist(), idx_j.tolist()):
                p = feat_point.get((j, b))
                if p is None or (p, im) in bad:
                    continue
                p3p.append(points[p])
                p2p.append(feats[im].xy[a])
            if len(p3p) < 2:
                if cfg.verbose:
                    log(f"    pair {im}-{j}: only {len(p3p)} known points")
                continue
            P3 = np.array(p3p)
            P2 = np.array(p2p)
            Rj, tj = cameras[j].R, cameras[j].t
            R_i = R_rel @ Rj
            def t_of(s):
                return R_rel @ tj + float(s) * t_rel
            Cj = cameras[j].center
            base = float(np.median(np.linalg.norm(P3 - Cj[None, :], axis=1)))
            scales = base * np.logspace(-2.0, 1.4, 70)
            best = None
            for s in scales:
                cam = Camera(R=R_i, t=t_of(s), model=cur_model)
                uv, valid = cam.project(P3)
                if not np.all(valid):
                    continue
                err = float(np.mean(np.sum((uv - P2) ** 2, axis=1)))
                if best is None or err < best[0]:
                    best = (err, float(s))
            if best is None:
                continue
            s0 = best[1]
            def cost(s):
                cam = Camera(R=R_i, t=t_of(s), model=cur_model)
                uv, valid = cam.project(P3)
                if not np.all(valid):
                    return 1e18
                return float(np.mean(np.sum((uv - P2) ** 2, axis=1)))
            try:
                res = opt.minimize_scalar(cost, bounds=(s0 * 0.25, s0 * 4.0),
                                          method="bounded", options={"xatol": 1e-6})
                s = float(res.x)
            except Exception:
                s = s0
            cam = Camera(R=R_i, t=t_of(s), model=cur_model, name=names[im])
            if len(P3) >= 6:
                try:
                    rvec = cv2.Rodrigues(R_i)[0]
                    rvec, tvec = cv2.solvePnPRefineLM(
                        P3, cur_model.normalize(P2), np.eye(3), None, rvec,
                        t_of(s).reshape(3, 1),
                        criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, 40, 1e-9))
                    cam = Camera(R=rodrigues(np.asarray(rvec).ravel()),
                                 t=np.asarray(tvec).ravel(), model=cur_model, name=names[im])
                except cv2.error:
                    pass
            uv, valid = cam.project(P3)
            err = np.linalg.norm(uv - P2, axis=1)
            inl = valid & (err < 3.5)
            if cfg.verbose:
                log(f"    pair {im}-{j}: {len(P3)} pts, s={s:.3f}, "
                    f"inliers {int(inl.sum())}, median err {np.median(err):.2f}px")
            if int(inl.sum()) < max(4, int(0.5 * len(P3))):
                continue
            return cam, inl, int(len(P3))
        return None

    def register_by_scale(im: int):
        """Pose an image from a weak pair and the model's own scale.

        A weak pair can know the rotation and the translation direction but
        have too few known 3-D points for ``register_by_pair``.  Search the
        one unknown scale and keep the value that puts the most existing
        3-D points onto features of this image.  When the user marked an
        object, only the marked features and the points inside the same
        region take part, so the cluttered background cannot pull the pose.
        PnP then refines the pose.
        """
        from scipy.spatial import cKDTree

        xy = feats[im].xy
        if len(xy) < 8 or len(points) < 8:
            return None

        def boxes_of(im_idx: int):
            return [(o["boxes"][im_idx], o["name"]) for o in hint_objects
                    if im_idx in o["boxes"]]

        def in_boxes(pt, boxes) -> bool:
            x, y = float(pt[0]), float(pt[1])
            return any(x0 <= x < x1 and y0 <= y < y1
                       for (x0, y0, x1, y1), _n in boxes)

        boxes_im = boxes_of(im)
        if boxes_im:
            idx_use = np.nonzero(np.array([in_boxes(p, boxes_im) for p in xy]))[0]
            if len(idx_use) < 8:
                idx_use = np.arange(len(xy))
        else:
            idx_use = np.arange(len(xy))
        tree = cKDTree(np.asarray(xy[idx_use], np.float64))

        cand = []
        for j, _ai, _aj in pairs_by_img.get(im, ()):
            p = pair_by_key.get((min(im, j), max(im, j)))
            if p is None:
                continue
            cand.append((0 if p.hint else 1, -p.n_inliers, -p.angle_deg, j))
        cand.sort(key=lambda t: t[:3])
        for _hint, _n, _ang, j in cand[:8]:
            if j not in registered:
                continue
            pm = pair_by_key.get((min(im, j), max(im, j)))
            if pm is None or pm.R is None or pm.t is None:
                continue
            if pm.i == j and pm.j == im:
                R_rel, t_rel = pm.R, pm.t
            elif pm.i == im and pm.j == j:
                R_rel, t_rel = pm.R.T, -pm.R.T @ pm.t
            else:
                continue
            R_i = R_rel @ cameras[j].R
            tj = cameras[j].t
            Cj = cameras[j].center
            C = np.asarray(points, np.float64)
            boxes_j = boxes_of(j)
            if boxes_j:
                keep = [p for p, d in obs.items()
                        if j in d and in_boxes(d[j], boxes_j)]
                if len(keep) >= 8:
                    C = np.asarray(points[keep], np.float64)
            base = float(np.median(np.linalg.norm(C - Cj[None, :], axis=1)))
            if not np.isfinite(base) or base <= 0:
                continue

            def score(s: float):
                cam = Camera(R=R_i, t=R_rel @ tj + float(s) * t_rel,
                             model=cur_model)
                uv, valid = cam.project(C)
                if not valid.any():
                    return 0, np.zeros(0, bool), np.zeros(0, np.int64), np.zeros(0)
                dist, near = tree.query(uv[valid], k=1)
                return int((dist < 3.0).sum()), valid, near, dist

            best_n, best_s = 0, base
            for s in base * np.logspace(-1.5, 1.0, 70):
                n, _v, _n, _d = score(float(s))
                if n > best_n:
                    best_n, best_s = n, float(s)
            if best_n < 8:
                continue
            for s in best_s * np.linspace(0.9, 1.1, 21):
                n, _v, _n, _d = score(float(s))
                if n > best_n:
                    best_n, best_s = n, float(s)
            n, valid, near, dist = score(best_s)
            if n < 8:
                continue
            ok = dist < 3.0
            p3 = C[valid][ok]
            p2 = xy[idx_use[near[ok]]]
            cam_try, inl = _pnp(cur_model, p3, p2, ransac_px=3.0, name=names[im])
            if cam_try is None:
                continue
            inl_idx = np.asarray(inl if inl is not None else [], np.int64).ravel()
            # A wrong scale still fits a handful of object features and then
            # drags the whole model with it.  A pose that inherits the model
            # scale must find the same object at the same depth and use
            # points from more than one small spot of the image.
            if seed_center is not None and seed_base > 0 and len(cameras) >= 2:
                n_inl = int(len(inl_idx))
                if n_inl < 10:
                    if log:
                        log(f"    scale fallback {im}-{j}: rejected, {n_inl} inliers")
                    continue
                seen = p3[inl_idx]
                depth = float(np.median(np.linalg.norm(
                    seen - cam_try.center[None, :], axis=1)))
                if not (0.35 * seed_base <= depth <= 2.8 * seed_base):
                    if log:
                        log(f"    scale fallback {im}-{j}: rejected, object depth "
                            f"{depth / seed_base:.1f}x the seed")
                    continue
                u2 = p2[inl_idx]
                if (np.ptp(u2[:, 0]) < 0.15 * cur_model.width or
                        np.ptp(u2[:, 1]) < 0.15 * cur_model.height):
                    if log:
                        log(f"    scale fallback {im}-{j}: rejected, points in one spot")
                    continue
                # A wide shot may sit a few seed depths away; a drifting
                # scale lands much farther.
                if np.linalg.norm(cam_try.center - seed_center) > 3.0 * seed_base:
                    if log:
                        log(f"    scale fallback {im}-{j}: rejected, outside model")
                    continue
            if log:
                log(f"    scale fallback {im}-{j}: {int(ok.sum())} candidates, "
                    f"{len(inl_idx)} PnP inliers")
            return cam_try, inl, int(ok.sum())
        return None

    def extend_points() -> int:
        """Propagate 3-D points across verified pairs to all solved views."""
        added = 0
        for pm in pairs:
            if pm.i not in registered or pm.j not in registered:
                continue
            if (getattr(pm, "weak", False) and not getattr(pm, "hint", False)
                    and not use_weak_inside
                    and pm.i in strong_reach and pm.j in strong_reach):
                continue
            for a, b in zip(pm.idx_i.tolist(), pm.idx_j.tolist()):
                p = feat_point.get((pm.i, a))
                if p is None:
                    continue
                key = (pm.j, b)
                if key in feat_point:
                    continue
                if (p, pm.j) in bad:
                    continue
                obs[p][pm.j] = feats[pm.j].xy[b]
                feat_point[key] = p
                added += 1
            for a, b in zip(pm.idx_i.tolist(), pm.idx_j.tolist()):
                p = feat_point.get((pm.j, b))
                if p is None:
                    continue
                key = (pm.i, a)
                if key in feat_point:
                    continue
                if (p, pm.i) in bad:
                    continue
                obs[p][pm.i] = feats[pm.i].xy[a]
                feat_point[key] = p
                added += 1
        return added

    def triangulate_tracks() -> int:
        """Create points for tracks that now see at least two solved views."""
        nonlocal points
        created = 0
        new_points = []
        by_pair: dict[tuple[int, int], list] = {}

        def add_point(t, keep, imgs_t, fs, xy, X):
            nonlocal created
            p = len(points) + len(new_points)
            new_points.append(X)
            obs[p] = {}
            for k in keep:
                im, f, x = int(imgs_t[k]), int(fs[k]), xy[k]
                obs[p][im] = x
                feat_point[(im, f)] = p
            track_point[t] = p
            created += 1

        for t in range(len(tracks)):
            if t in track_point:
                continue
            imgs_t, fs, xy = tracks.track(t)
            keep = [k for k, v in enumerate(imgs_t) if int(v) in registered]
            if len(keep) < 2:
                continue
            # skip observations that already belong to another point
            keep = [k for k in keep if (int(imgs_t[k]), int(fs[k])) not in feat_point]
            if len(keep) < 2:
                continue
            if len(keep) == 2:
                key = (int(imgs_t[keep[0]]), int(imgs_t[keep[1]]))
                by_pair.setdefault(key, []).append((t, keep, imgs_t, fs, xy))
                continue
            cams = [cameras[int(imgs_t[k])] for k in keep]
            X, err, ang = _triangulate_observations(cams, xy[keep], cur_model)
            if X is None or err > cfg.max_reproj_px or ang < cfg.min_parallax_deg:
                continue
            add_point(t, keep, imgs_t, fs, xy, X)

        # two-view tracks are the common case: triangulate each view pair at once
        for (ia, ib), items in by_pair.items():
            xa = np.array([it[4][it[1][0]] for it in items], np.float64)
            xb = np.array([it[4][it[1][1]] for it in items], np.float64)
            Xb, errb, angb = _triangulate_two_batch(cameras[ia], cameras[ib],
                                                    xa, xb, cur_model)
            for j, (t, keep, imgs_t, fs, xy) in enumerate(items):
                if errb[j] > cfg.max_reproj_px or angb[j] < cfg.min_parallax_deg:
                    continue
                add_point(t, keep, imgs_t, fs, xy, Xb[j])
        if new_points:
            points = np.vstack([points, np.asarray(new_points, np.float64)])
        return created

    def triangulate_pairs(only: int | None = None) -> int:
        """Triangulate every verified match of pairs whose views are solved.

        This keeps the reconstruction connected: each solved pair yields
        hundreds of 3-D points, so the next view always finds enough 2D-3D
        correspondences for EPnP, even when feature tracks are short.
        """
        nonlocal points
        created = 0
        new_points = []
        base = len(points)
        for pm in pairs:
            if only is not None and pm.i != only and pm.j != only:
                continue
            if pm.i not in registered or pm.j not in registered:
                continue
            weak = bool(getattr(pm, "weak", False))
            if (weak and not getattr(pm, "hint", False)
                    and not use_weak_inside
                    and pm.i in strong_reach and pm.j in strong_reach):
                # a group that strong pairs already connect does not need
                # ordinary borderline matches; they would add noisy points
                continue
            max_err = min(cfg.max_reproj_px, 3.0) if weak else cfg.max_reproj_px
            min_ang = max(cfg.min_parallax_deg, 1.0) if weak else cfg.min_parallax_deg
            ai = np.asarray(pm.idx_i, np.int64)
            bj = np.asarray(pm.idx_j, np.int64)
            keep = np.fromiter(
                ((pm.i, int(a)) not in feat_point and (pm.j, int(b)) not in feat_point
                 for a, b in zip(ai, bj)), dtype=bool, count=len(ai))
            if not keep.any():
                continue
            ai_k, bj_k = ai[keep], bj[keep]
            xa = feats[pm.i].xy[ai_k]
            xb = feats[pm.j].xy[bj_k]
            X, err, ang = _triangulate_two_batch(cameras[pm.i], cameras[pm.j],
                                                 xa, xb, cur_model)
            sel = np.nonzero((err <= max_err) & (ang >= min_ang))[0]
            for k in sel.tolist():
                p = base + len(new_points)
                new_points.append(X[k])
                obs[p] = {pm.i: xa[k], pm.j: xb[k]}
                feat_point[(pm.i, int(ai_k[k]))] = p
                feat_point[(pm.j, int(bj_k[k]))] = p
                created += 1
        if new_points:
            points = np.vstack([points, np.asarray(new_points, np.float64)])
        return created

    def correspondences(im: int):
        p3, p2, seen = [], [], set()
        for j, idx_i, idx_j in pairs_by_img.get(im, ()):
            if j not in registered:
                continue
            for a, b in zip(idx_i.tolist(), idx_j.tolist()):
                if a in seen:
                    continue
                p = feat_point.get((j, b))
                if p is None or (p, im) in bad:
                    continue
                seen.add(a)
                p3.append(points[p])
                p2.append(feats[im].xy[a])
        return p3, p2

    # densify the initial pair from every verified match
    n0 = triangulate_pairs()
    log(f"  initial pair densified: +{n0} points")

    while len(registered) < n_img:
        cands = []
        for im in range(n_img):
            if im in registered or im in attempted:
                continue
            p3, p2 = correspondences(im)
            if len(p3) >= cfg.min_register_inliers:
                cands.append((len(p3), im, p3, p2))
        cands.sort(reverse=True, key=lambda c: c[0])
        im = None
        cam_new = inl = None
        n_corr = 0
        for n_c, ci, p3, p2 in cands[:4]:
            if n_c < 8:
                continue
            cam_try, inl_try = _pnp(cur_model, np.array(p3), np.array(p2),
                                    ransac_px=max(cfg.ransac_px, 3.0),
                                    name=names[ci])
            if cam_try is not None:
                im, cam_new, inl, n_corr = ci, cam_try, inl_try, n_c
                break
        if cam_new is None:
            # pair-geometry initialisation: works with only a few known points
            for ci in range(n_img):
                if ci in registered or ci in attempted:
                    continue
                got = register_by_pair(ci)
                how = "pair geometry"
                if got is None and cfg.scale_fallback:
                    got = register_by_scale(ci)
                    how = "model scale"
                if got is not None:
                    cam_new, inl, n_pair = got
                    im, n_corr = ci, n_pair
                    log(f"  registering image {im} from {how} "
                        f"({n_pair} correspondences)")
                    break
        if cam_new is None:
            break
        if im is not None and n_corr >= 8:
            log(f"  registering image {im} ({n_corr} 2D-3D correspondences)")
        cameras[im] = cam_new
        registered.add(im)
        added = extend_points()
        new_pts = triangulate_tracks()
        new_pts += triangulate_pairs(im)
        added += extend_points()
        log(f"    + {added} observations, + {new_pts} points, "
            f"{len(points)} points total")
        stride = cfg.ba_stride if cfg.ba_stride > 0 else (1 if n_img <= cfg.pair_min_images else 4)
        if len(registered) >= 3 and (len(registered) % stride == 0 or len(registered) == n_img):
            use_selfcal = cfg.self_calibrate and len(registered) >= cfg.min_cams_for_selfcal
            # the incremental adjustment only has to steady the model; the final
            # adjustment does the precise work, so a looser stop saves most of
            # its 25 iterations without moving the result
            ba = BAConfig(max_iters=cfg.ba_max_iters, robust_delta=4.0,
                          fix_cameras=frozenset(), fix_model=not use_selfcal,
                          prior_f_rel=prior_f, prior_k1=0.03, verbose=None,
                          tolerance=1e-5)
            arrays = _build_arrays(obs, cameras)
            cameras, points, cur_model = _run_ba(cameras, points, arrays, cur_model, ba)
            cameras, points, cur_model, obs, feat_point, track_point, bad = _cleanup(
                cameras, points, cur_model, obs, feat_point, track_point, bad,
                cfg.max_reproj_px)
            # new points may now let previously failed images register
            attempted.discard(im)
        tick(0.56 + 0.30 * len(registered) / max(n_img, 1))
    log(f"  registration done in {time.time() - t_inc:.1f}s, "
        f"{len(registered)}/{n_img} cameras, {len(points)} points")
    missing = sorted(set(range(n_img)) - registered)
    if missing:
        log(f"  not registered: {len(missing)} image(s) {missing[:12]}"
            + (" ..." if len(missing) > 12 else ""))

    # ---------------- final adjustment ----------------
    log("[6/6] final self-calibrating bundle adjustment ...")
    tick(0.88)
    for it in range(3):
        tick(0.88 + 0.03 * it)
        arrays = _build_arrays(obs, cameras)
        if len(arrays[0]) < 30:
            break
        use_selfcal = cfg.self_calibrate and len(registered) >= cfg.min_cams_for_selfcal
        ba = BAConfig(max_iters=50, robust_delta=3.0, fix_cameras=frozenset(),
                      fix_model=not use_selfcal, prior_f_rel=prior_f, prior_k1=0.03)
        cameras, points, cur_model = _run_ba(cameras, points, arrays, cur_model, ba)
        cameras, points, cur_model, obs, feat_point, track_point, bad = _cleanup(
            cameras, points, cur_model, obs, feat_point, track_point, bad,
            cfg.final_reproj_px)
        errs = _reproj_errors(cameras, points, _build_arrays(obs, cameras))
        rms = float(np.sqrt(np.mean(errs ** 2))) if len(errs) else 0.0
        log(f"  round {it + 1}: {len(points)} points, rms {rms:.2f}px, "
            f"f={cur_model.f:.1f}, k1={cur_model.k1:+.4f}")

    # A handful of points at the wrong depth can be far outside the camera
    # rig.  They still reproject well, so the adjustment keeps them, but
    # they stretch every later bounding box.  Cut the far tail here, after
    # the model is final.
    n_before = len(points)
    cameras, points, obs, feat_point, track_point, bad = _drop_far_points(
        cameras, points, obs, feat_point, track_point, bad)
    if len(points) != n_before:
        log(f"  far points: dropped {n_before - len(points)} of {n_before}, "
            f"{len(points)} stay in the model")

    # ---------------- metric scale ----------------
    # Markers and stereo pairs both measure a known length.  Apply one of
    # them once; a second factor would multiply the first.
    metric_scale = None

    def apply_scale(s: float) -> None:
        nonlocal points, cameras, metric_scale
        points = points * s
        for i in list(cameras):
            c = cameras[i]
            cameras[i] = Camera(R=c.R, t=np.asarray(c.t, np.float64) * s,
                                model=c.model, name=c.name)
        metric_scale = s

    # ---------------- marker scale ----------------
    marker_stats = None
    if cfg.marker_size > 0:
        marker_stats = {
            "requested": True,
            "images": 0, "markers": 0, "corners": 0,
            "scale": None, "scale_samples": 0,
            "size_m": float(cfg.marker_size),
            "dictionary": cfg.marker_dict,
        }
        if token_maps is not None:
            ratios = _marker_scale(token_maps, feat_point, points, cfg.marker_size)
            scale = None
            if len(ratios) >= 4:
                # ratios are model units per metre, so metres need the inverse
                arr = np.asarray(ratios, np.float64)
                med = float(np.median(arr))
                spread = float(np.median(np.abs(arr - med)) / max(med, 1e-12))
                if spread > 0.10:
                    log(f"  ArUco scale rejected: the {len(ratios)} measured sides "
                        f"differ by {spread * 100:.0f}%; the model stays unscaled")
                else:
                    s = 1.0 / med
                    if np.isfinite(s) and 1e-3 < s < 1e3:
                        apply_scale(s)
                        scale = s
                        log(f"  ArUco scale: {s:.4f} from {len(ratios)} marker sides "
                            f"(spread {spread * 100:.1f}%); the model is now metric")
                    else:
                        log(f"  ArUco scale {s:.3g} is out of range; "
                            f"the model stays unscaled")
            elif ratios:
                log("  ArUco: not enough complete markers to fix the scale")
            marker_stats.update(
                images=int(sum(1 for m in token_maps if m)),
                markers=int(len({split_token(tok)[0] for m in token_maps for tok in m})),
                corners=int(sum(len(m) for m in token_maps)),
                scale=round(float(scale), 6) if scale is not None else None,
                scale_samples=int(len(ratios)),
            )

    # ---------------- stereo scale ----------------
    stereo_stats = None
    if stereo_pairs is not None:
        dists = stereo_mod.baselines(stereo_pairs, cameras)
        stereo_stats = {
            "requested": True,
            "pairs": len(stereo_pairs),
            "pairs_registered": len(dists),
            "distance_m": float(cfg.stereo_distance),
            "baselines_model": [round(float(d), 6) for d in dists[:20]],
            "scale": None,
            "spread": None,
        }
        if not dists:
            log("  stereo: no L/R pair has both cameras solved; "
                "the model stays unscaled")
        else:
            arr = np.asarray(dists, np.float64)
            med = float(np.median(arr))
            spread = float(np.median(np.abs(arr - med)) / max(med, 1e-12))
            stereo_stats["spread"] = round(spread, 4)
            stereo_stats["baseline_median"] = round(med, 6)
            if metric_scale is not None:
                ratio = med / cfg.stereo_distance
                stereo_stats["agreement"] = round(ratio, 4)
                log(f"  stereo: the scale is already fixed; the camera distance "
                    f"reads {ratio:.3f}x the entered {cfg.stereo_distance:g} m")
            elif spread > 0.10:
                log(f"  stereo scale rejected: the {len(dists)} reconstructed "
                    f"baseline(s) differ by {spread * 100:.0f}%; "
                    f"the model stays unscaled")
            else:
                s = cfg.stereo_distance / med
                if np.isfinite(s) and 1e-3 < s < 1e3:
                    apply_scale(s)
                    stereo_stats["scale"] = round(float(s), 6)
                    log(f"  stereo scale: {s:.4f} from {len(dists)} pair(s) "
                        f"(spread {spread * 100:.1f}%); the model is now metric")
                else:
                    log(f"  stereo scale {s:.3g} is out of range; "
                        f"the model stays unscaled")

    # ---------------- statistics ----------------
    arrays = _build_arrays(obs, cameras)
    errs = _reproj_errors(cameras, points, arrays)
    rms = float(np.sqrt(np.mean(errs ** 2))) if len(errs) else 0.0
    med = float(np.median(errs)) if len(errs) else 0.0
    colors = np.zeros((len(points), 3), np.uint8)
    for p, d in obs.items():
        if not d:
            continue
        im = int(next(iter(d)))
        x, y = d[im]
        img = images[im]
        xi, yi = int(round(x)), int(round(y))
        if 0 <= yi < img.shape[0] and 0 <= xi < img.shape[1]:
            colors[p] = img[yi, xi]
    visible: dict[int, list] = defaultdict(list)
    for p, d in obs.items():
        for im in d:
            visible[im].append(p)
    visible = {im: np.array(v, np.int64) for im, v in visible.items()}
    lens = tracks.lengths()
    stats = {
        "images": n_img,
        "registered": len(registered),
        "pairs": len(pairs),
        "weak_pairs": len(weak_pairs),
        "tracks": len(tracks),
        "observations": int(len(arrays[0])),
        "points": int(len(points)),
        "reproj_rms_px": round(rms, 3),
        "reproj_median_px": round(med, 3),
        "inlier_ratio": round(float(np.mean(errs < 3.0)), 3) if len(errs) else 0.0,
        "focal_px": round(float(cur_model.f), 2),
        "k1": round(float(cur_model.k1), 6),
        "mean_track_length": round(float(lens.mean()) if len(lens) else 0.0, 3),
        "mean_observations_per_point": round(len(arrays[0]) / max(len(points), 1), 2),
        "seconds": round(time.time() - t_start, 2),
    }
    if marker_stats is not None:
        stats["markers"] = marker_stats
    if stereo_stats is not None:
        stats["stereo"] = stereo_stats
    if hint_stats:
        stats["hints"] = hint_stats
    log(f"SfM finished: {stats}")
    tick(1.0)

    # canonical frame: first registered image at the origin
    cams_out: dict[int, Camera] = {}
    ref_idx = min(registered) if registered else None
    if ref_idx is not None:
        R0, C0 = cameras[ref_idx].R, cameras[ref_idx].center
        for i, c in cameras.items():
            R_new = c.R @ R0.T
            C_new = R0 @ (c.center - C0)
            cams_out[i] = Camera(R=R_new, t=-R_new @ C_new, model=c.model.copy(), name=c.name)
        points = (points - C0) @ R0.T
    else:
        cams_out = cameras

    return SfMResult(cameras=cams_out, points=points, point_colors=colors,
                     visible=visible, observations=obs, tracks=tracks, model=cur_model,
                     stats=stats, pairs=pairs)


def _marker_scale(token_maps, feat_point, points, size):
    """Reconstructed / physical side length of every complete marker square.

    ``token_maps`` holds token -> keypoint; ``feat_point`` maps a keypoint to
    its 3-D point, so a corner is found whichever path triangulated it.
    """
    token_point: dict[int, int] = {}
    for im, m in enumerate(token_maps):
        for tok, kp in m.items():
            p = feat_point.get((im, int(kp)))
            if p is not None and p < len(points):
                token_point.setdefault(tok, p)
    from .aruco import split_token

    corners: dict[int, dict[int, np.ndarray]] = {}
    for tok, p in token_point.items():
        mid, corner = split_token(tok)
        corners.setdefault(mid, {})[corner] = points[p]
    ratios = []
    for cs in corners.values():
        if len(cs) < 4:
            continue
        ps = np.array([cs[k] for k in range(4)], np.float64)
        for k in range(4):
            d = float(np.linalg.norm(ps[k] - ps[(k + 1) % 4]))
            if d > 0:
                ratios.append(d / size)
    return ratios


def _drop_far_points(cameras, points, obs, feat_point, track_point, bad):
    """Drop points that sit far outside every camera.

    A point that two low-parallax views triangulate can land at ten or a
    hundred times the object depth while still reprojecting with a small
    error.  Such a point is useless for the surface and poisons the dense
    stage: the plane sweep and the DSM take their extents from the sparse
    points.  Keep points within a robust distance of the camera cloud; the
    limit follows the biggest gap in the distance histogram, so a normal
    scene loses nothing.
    """
    if len(points) == 0 or not cameras:
        return cameras, points, obs, feat_point, track_point, bad
    centers = np.array([c.center for c in cameras.values()], np.float64)
    P = np.asarray(points, np.float64)
    d = np.min(np.linalg.norm(P[:, None, :] - centers[None, :, :], axis=2), axis=1)
    dpos = np.sort(d[d > 0])
    if len(dpos) < 20:
        return cameras, points, obs, feat_point, track_point, bad
    med = float(np.median(dpos))
    limit = 8.0 * med
    lo = max(int(0.5 * len(dpos)), 1)
    if len(dpos) > lo + 2:
        ratios = dpos[lo + 1:] / np.maximum(dpos[lo:-1], 1e-12)
        k = int(np.argmax(ratios))
        if ratios[k] > 3.0:
            gap = float(dpos[lo + k])
            if gap > 1.5 * med:
                limit = min(limit, gap)
    keep = d <= limit
    if keep.all():
        return cameras, points, obs, feat_point, track_point, bad
    index = {}
    new_points = []
    for p in range(len(points)):
        if keep[p]:
            index[p] = len(new_points)
            new_points.append(points[p])
    new_obs = {index[p]: obs[p] for p in range(len(points)) if p in index}
    new_feat = {k: index[v] for k, v in feat_point.items()
                if v in index and k[0] in new_obs[index[v]]}
    new_track = {t: index[p] for t, p in track_point.items() if p in index}
    new_bad = {(index[p], im) for (p, im) in bad if p in index}
    return (cameras, np.array(new_points, np.float64), new_obs, new_feat,
            new_track, new_bad)


def _cleanup(cameras, points, model, obs, feat_point, track_point, bad, max_err_px):
    """Reject persistently bad observations and points seen in < 2 views."""
    arrays = _build_arrays(obs, cameras)
    cam_idx, pt_idx, uv = arrays
    if len(uv) == 0:
        return cameras, points, model, obs, feat_point, track_point, bad
    errs_all = _project_errors(cameras, points, cam_idx, pt_idx, uv)
    bad_now = errs_all > max_err_px
    if not bad_now.any():
        return cameras, points, model, obs, feat_point, track_point, bad
    for k in np.nonzero(bad_now)[0]:
        p, im = int(pt_idx[k]), int(cam_idx[k])
        bad.add((p, im))
        obs[p].pop(im, None)
    # drop points with fewer than two views
    keep = {p: len(d) >= 2 for p, d in obs.items()}
    if all(keep.values()):
        return cameras, points, model, obs, feat_point, track_point, bad
    index = {}
    new_points = []
    for p in range(len(points)):
        if keep.get(p, False):
            index[p] = len(new_points)
            new_points.append(points[p])
    new_obs = {index[p]: d for p, d in obs.items() if p in index}
    # rebuild the feature -> point and track -> point mappings
    new_feat_point = {k: index[v] for k, v in feat_point.items()
                      if v in index and k[0] in new_obs[index[v]]}
    new_track_point = {t: index[p] for t, p in track_point.items() if p in index}
    new_bad = {(index[p], im) for (p, im) in bad if p in index}
    return cameras, np.array(new_points).reshape(-1, 3), model, new_obs, new_feat_point, \
        new_track_point, new_bad


# ----------------------------------------------------------------------------
# Serialisation
# ----------------------------------------------------------------------------

def save_sfm(path, result: SfMResult, image_names: list[str]) -> None:
    from .io_utils import write_json

    cams = []
    for i in sorted(result.cameras.keys()):
        c = result.cameras[i]
        cams.append({"index": i,
                     "name": image_names[i] if i < len(image_names) else str(i),
                     **c.as_dict()})
    write_json(path, {
        "model": {"f": result.model.f, "cx": result.model.cx, "cy": result.model.cy,
                  "k1": result.model.k1, "width": result.model.width,
                  "height": result.model.height},
        "cameras": cams,
        "stats": result.stats,
        "points": result.points.tolist(),
        "point_colors": result.point_colors.tolist(),
        "visible": {str(k): v.tolist() for k, v in result.visible.items()},
    })


def load_sfm(path):
    from .io_utils import read_json

    d = read_json(path)
    cams = {int(c["index"]): Camera.from_dict(c) for c in d["cameras"]}
    m = d["model"]
    model = CameraModel(f=m["f"], cx=m["cx"], cy=m["cy"], k1=m["k1"],
                        width=m["width"], height=m["height"])
    pts = np.array(d.get("points", []), dtype=np.float64).reshape(-1, 3)
    cols = np.array(d.get("point_colors", []), dtype=np.uint8).reshape(-1, 3)
    vis = {int(k): np.array(v, np.int64) for k, v in d.get("visible", {}).items()}
    return cams, pts, cols, model, d.get("stats", {}), vis
