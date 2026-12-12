"""Synthetic photogrammetric test field with exact ground truth.

The generator ray-casts a textured village scene (ground, buildings, trees)
from a ring of cameras.  Because the scene is analytic, every image comes
with an exact depth map, camera pose and a true orthophoto.  This lets the
pipeline be validated end-to-end: pose error, depth error, cloud accuracy
and orthophoto similarity are all measurable.

The renderer uses the very same camera model as the reconstruction code
(pinhole + radial distortion), so the ground truth is consistent.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import io_utils
from .camera import Camera, CameraModel, look_at


# ----------------------------------------------------------------------------
# Value noise (vectorised, deterministic)
# ----------------------------------------------------------------------------

def _hash3(ix, iy, iz, seed: int) -> np.ndarray:
    h = (
        ix.astype(np.int64) * 374761393
        + iy.astype(np.int64) * 668265263
        + iz.astype(np.int64) * 2147483647
        + np.int64(seed) * 1013904223
    ) & 0xFFFFFFFF
    h = (h ^ (h >> 13)) * 1274126177 & 0xFFFFFFFF
    h = h ^ (h >> 16)
    return (h & 0xFFFFFF).astype(np.float64) / float(0xFFFFFF)


def value_noise(P: np.ndarray, freq: float, seed: int) -> np.ndarray:
    """Smooth 3-D value noise in [0,1]."""
    q = np.asarray(P, dtype=np.float64) * freq
    i = np.floor(q)
    w = q - i
    w = w * w * (3.0 - 2.0 * w)
    ix = i[:, 0].astype(np.int64)
    iy = i[:, 1].astype(np.int64)
    iz = i[:, 2].astype(np.int64)
    out = 0.0
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                h = _hash3(ix + dx, iy + dy, iz + dz, seed)
                wx = w[:, 0] if dx else 1.0 - w[:, 0]
                wy = w[:, 1] if dy else 1.0 - w[:, 1]
                wz = w[:, 2] if dz else 1.0 - w[:, 2]
                out = out + h * wx * wy * wz
    return out


def fbm(P: np.ndarray, base_freq: float, octaves: int, seed: int) -> np.ndarray:
    total = np.zeros(len(P))
    amp = 0.5
    norm = 0.0
    f = base_freq
    for o in range(octaves):
        total += amp * value_noise(P, f, seed + 131 * o)
        norm += amp
        amp *= 0.5
        f *= 2.07
    return total / norm


# ----------------------------------------------------------------------------
# Scene primitives
# ----------------------------------------------------------------------------

@dataclass
class Box:
    lo: np.ndarray
    hi: np.ndarray
    color: np.ndarray
    kind: str = "building"     # building | trunk | roofbox
    seed: int = 0


@dataclass
class Sphere:
    center: np.ndarray
    radius: float
    color: np.ndarray
    seed: int = 0


@dataclass
class Scene:
    boxes: list = field(default_factory=list)
    spheres: list = field(default_factory=list)
    ground_extent: float = 30.0
    sun: np.ndarray = field(default_factory=lambda: np.array([0.42, -0.38, 0.82]))

    # -- geometry ----------------------------------------------------------
    def _box_arrays(self):
        if not self.boxes:
            return None
        return (
            np.array([b.lo for b in self.boxes], dtype=np.float64),
            np.array([b.hi for b in self.boxes], dtype=np.float64),
        )

    def trace(self, origin: np.ndarray, dirs: np.ndarray):
        """Cast rays. Returns (t, P, N, obj_id, face)."""
        O = np.asarray(origin, dtype=np.float64)
        D = np.asarray(dirs, dtype=np.float64).reshape(-1, 3)
        n = len(D)
        if O.ndim == 1:
            O = np.broadcast_to(O, D.shape).astype(np.float64)
        else:
            O = O.reshape(-1, 3)
        best_t = np.full(n, np.inf)
        obj = np.full(n, -1, dtype=np.int64)
        face = np.full(n, -1, dtype=np.int64)
        P = np.zeros((n, 3))
        N = np.zeros((n, 3))

        # ground plane z=0
        dz = D[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.where(np.abs(dz) > 1e-11, -O[:, 2] / dz, np.inf)
        ok = (t > 1e-6) & np.isfinite(t) & (np.abs(O[:, 0] + t * D[:, 0]) < self.ground_extent) \
            & (np.abs(O[:, 1] + t * D[:, 1]) < self.ground_extent)
        best_t[ok] = t[ok]
        obj[ok] = -1
        face[ok] = 4
        was_hit = ok

        # boxes
        ba = self._box_arrays()
        if ba is not None:
            lo, hi = ba
            with np.errstate(divide="ignore", invalid="ignore"):
                inv = 1.0 / D
                t1 = (lo[None, :, :] - O[:, None, :]) * inv[:, None, :]
                t2 = (hi[None, :, :] - O[:, None, :]) * inv[:, None, :]
                tlo = np.minimum(t1, t2)
                thi = np.maximum(t1, t2)
                tmin = tlo.max(axis=2)
                tmax = thi.min(axis=2)
                axis = tlo.argmax(axis=2)
            hit = (tmax >= np.maximum(tmin, 0.0)) & (tmin > 1e-6)
            t = np.where(hit, tmin, np.inf)
            k = t.argmin(axis=1)
            tk = t[np.arange(n), k]
            better = np.isfinite(tk) & (tk < best_t)
            if better.any():
                bb = np.nonzero(better)[0]
                kb = k[bb]
                ax = axis[bb, kb]
                best_t[bb] = tk[bb]
                obj[bb] = kb
                face[bb] = 2 * ax + (D[bb, ax] > 0).astype(np.int64)
                was_hit = was_hit | better

        # spheres
        for si, sp in enumerate(self.spheres):
            oc = O - sp.center[None, :]
            b = np.sum(D * oc, axis=1)
            c = np.sum(oc * oc, axis=1) - sp.radius ** 2
            disc = b * b - c
            ok = disc > 0
            if not ok.any():
                continue
            sq = np.sqrt(np.where(ok, disc, 0.0))
            t = -b - sq
            t2 = -b + sq
            t = np.where(t > 1e-6, t, t2)
            good = ok & (t > 1e-6) & (t < best_t)
            if good.any():
                idx = np.nonzero(good)[0]
                best_t[idx] = t[idx]
                obj[idx] = 1_000_000 + si
                face[idx] = -2
                was_hit = was_hit | good

        miss = ~was_hit | ~np.isfinite(best_t)
        obj[miss] = -2  # sky
        best_t[miss] = 1.0
        P = O + best_t[:, None] * D
        # normals
        box_idx = (obj >= 0) & (obj < 1_000_000)
        if box_idx.any():
            idx = np.nonzero(box_idx)[0]
            f = face[idx]
            ax = f // 2
            sgn = np.where(f % 2 == 1, 1.0, -1.0)
            N[idx] = 0.0
            N[idx, ax] = sgn
        sph_idx = obj >= 1_000_000
        if sph_idx.any():
            idx = np.nonzero(sph_idx)[0]
            si = obj[idx] - 1_000_000
            centers = np.array([s.center for s in self.spheres])
            N[idx] = (P[idx] - centers[si]) / np.array([s.radius for s in self.spheres])[si][:, None]
        ground_idx = obj == -1
        N[ground_idx] = np.array([0.0, 0.0, 1.0])
        N[miss] = np.array([0.0, 0.0, 1.0])
        return best_t, P, N, obj, face, miss

    # -- appearance --------------------------------------------------------
    def albedo(self, P, N, obj, face, rays=None):
        n = len(P)
        col = np.zeros((n, 3))
        # ---- sky (smooth gradient, deliberately free of features)
        sky = obj == -2
        if sky.any():
            d = np.asarray(rays, dtype=np.float64)[sky]
            dz = np.clip(d[:, 2], 0.0, 1.0)
            horizon = np.array([0.78, 0.82, 0.84])
            zenith = np.array([0.31, 0.47, 0.72])
            t = dz[:, None] ** 0.55
            col[sky] = horizon[None, :] * (1 - t) + zenith[None, :] * t
        # ---- ground
        g = obj == -1
        if g.any():
            p = P[g]
            nz = fbm(p, 0.10, 3, 11)
            fine = fbm(p, 0.55, 3, 23)
            stones = np.clip((value_noise(p, 0.9, 43) - 0.62) * 3.0, 0.0, 1.0)
            grass_a = np.array([0.17, 0.28, 0.11])
            grass_b = np.array([0.36, 0.35, 0.18])
            base = grass_a[None, :] * (1 - nz[:, None]) + grass_b[None, :] * nz[:, None]
            base = base * (0.82 + 0.38 * fine[:, None])
            base = base * (1 - 0.30 * stones[:, None]) + 0.34 * stones[:, None]
            # a gravel path across the site
            path = np.minimum(np.abs(p[:, 0] - 2.5 * np.sin(p[:, 1] * 0.18)), 1.0)
            on_path = (path < 0.55).astype(np.float64) * 0.65
            gravel = np.array([0.44, 0.42, 0.38]) * (0.8 + 0.4 * fine[:, None])
            base = base * (1 - on_path[:, None]) + gravel * on_path[:, None]
            col[g] = base

        # ---- boxes
        bi = (obj >= 0) & (obj < 1_000_000)
        if bi.any():
            idx = np.nonzero(bi)[0]
            p = P[idx]
            f = face[idx]
            o = obj[idx]
            for oi in np.unique(o):
                sel = o == oi
                box = self.boxes[int(oi)]
                pp = p[sel]
                ff = f[sel]
                shade = 0.80 + 0.34 * fbm(pp, 0.85, 3, 7 + box.seed)
                base = box.color[None, :] * shade[:, None]
                fine = value_noise(pp, 3.2, 17 + box.seed)
                base = base * (0.88 + 0.24 * fine[:, None])
                if box.kind == "trunk":
                    streak = 0.7 + 0.6 * value_noise(pp * np.array([6.0, 6.0, 0.7]), 1.0, 5)
                    base = base * streak[:, None]
                elif box.kind == "building":
                    top = ff == 4
                    # roof
                    if top.any():
                        rn = fbm(pp[top], 0.8, 3, 71 + box.seed)
                        rfine = value_noise(pp[top], 4.0, 73 + box.seed)
                        roof = np.array([0.30, 0.29, 0.27])[None, :] * (0.75 + 0.5 * rn[:, None])
                        roof = roof * (0.85 + 0.3 * rfine[:, None])
                        base[top] = roof
                    walls = ~top
                    if walls.any():
                        wp = pp[walls]
                        wf = ff[walls]
                        # horizontal coordinate along the face
                        u = np.where((wf // 2 == 0), wp[:, 1], wp[:, 0])
                        v = wp[:, 2]
                        h = box.hi[2]
                        # window grid
                        win_w, win_h = 1.55, 1.75
                        gap_w, gap_h = 0.75, 0.95
                        uu = (u + 1000.0) / (win_w + gap_w)
                        vv = (v - 0.7) / (win_h + gap_h)
                        fu = uu - np.floor(uu)
                        fv = vv - np.floor(vv)
                        in_win = (fu > 0.22) & (fu < 0.90) & (fv > 0.18) & (fv < 0.92) & (v > 0.9) & (v < h - 0.5)
                        # random per-window brightness so windows are not identical
                        cell = np.stack([np.floor(uu) * 0.913, np.floor(vv) * 1.71,
                                         wf.astype(np.float64) * 3.1], axis=1)
                        tint = value_noise(cell, 1.0, 91 + box.seed)
                        glass = (np.array([0.10, 0.15, 0.21])[None, :]
                                 * (0.6 + 0.9 * tint[:, None]))
                        # reflection band
                        band = np.exp(-((fv - 0.35) ** 2) / 0.02) * 0.25
                        glass = glass + band[:, None] * np.array([0.5, 0.6, 0.7])[None, :]
                        frame = np.array([0.80, 0.79, 0.74])[None, :]
                        wall = base[walls]
                        wcol = np.where(in_win[:, None], glass, wall)
                        # white window frames
                        near = (fu > 0.16) & (fu < 0.96) & (fv > 0.11) & (fv < 0.99)
                        wcol = np.where((near & ~in_win)[:, None], frame, wcol)
                        # ground floor plinth
                        plinth = v < 0.35
                        wcol = np.where((plinth & ~in_win)[:, None], np.array([0.35, 0.33, 0.30]), wcol)
                        base[walls] = wcol
                col[idx[sel]] = base

        # ---- spheres (foliage)
        sp = obj >= 1_000_000
        if sp.any():
            idx = np.nonzero(sp)[0]
            p = P[idx]
            si = obj[idx] - 1_000_000
            base = np.array([[0.14, 0.30, 0.09], [0.18, 0.36, 0.11], [0.22, 0.33, 0.08]])[si % 3]
            nz = fbm(p, 1.8, 3, 55 + int(si[0]) * 7)
            holes = (value_noise(p, 5.0, 61) < 0.34).astype(np.float64)
            base = base * (0.60 + 0.85 * nz[:, None])
            base = base * (1.0 - 0.55 * holes[:, None])
            col[idx] = base

        # unique, view-independent surface detail: this is what makes real
        # surfaces matchable (stone, gravel, stains, leaf litter, ...)
        detail = (value_noise(P, 6.5, 991) - 0.5) * 0.14 + \
                 (value_noise(P, 2.2, 997) - 0.5) * 0.12 + \
                 (value_noise(P, 17.0, 1009) - 0.5) * 0.05
        col = col * (1.0 + detail[:, None])
        return np.clip(col, 0.0, 1.0)

    def shade(self, N, albedo, P=None, specular=0.0):
        L = self.sun / np.linalg.norm(self.sun)
        diff = np.clip(N @ L, 0.0, 1.0)
        sky = 0.5 + 0.5 * N[:, 2]
        light = 0.30 + 0.24 * sky + 0.62 * diff
        out = albedo * light[:, None]
        if specular:
            H = (L + np.array([0.0, 0.0, 1.0]))
            H = H / np.linalg.norm(H)
            s = np.clip(N @ H, 0.0, 1.0) ** 24
            out = out + specular * s[:, None]
        return out


# ----------------------------------------------------------------------------
# Scene construction
# ----------------------------------------------------------------------------

def make_village(seed: int = 7) -> Scene:
    rng = np.random.default_rng(seed)
    scene = Scene(ground_extent=26.0)
    palette = np.array([
        [0.80, 0.72, 0.58],
        [0.74, 0.56, 0.45],
        [0.66, 0.68, 0.72],
        [0.82, 0.79, 0.66],
        [0.70, 0.60, 0.52],
        [0.60, 0.64, 0.60],
    ])
    centers = np.array([
        [0.0, 0.0], [7.5, 2.0], [-6.5, 5.5], [-3.0, -7.0], [8.0, -6.5],
        [2.5, 8.5], [-9.0, -3.0], [12.5, 6.0],
    ], dtype=np.float64)
    for i, (cx, cy) in enumerate(centers):
        w = 2.6 + rng.uniform(0.8, 2.6)
        d = 2.6 + rng.uniform(0.8, 2.6)
        h = 3.4 + rng.uniform(0.0, 4.6) if i < 6 else 2.6 + rng.uniform(0.0, 1.6)
        ang = rng.uniform(0, math.pi)
        if i == 0:
            w, d, h = 7.0, 5.0, 5.4
            ang = 0.0
        c, s = math.cos(ang), math.sin(ang)
        half = np.array([w * 0.5, d * 0.5])
        corners = np.array([[sx * half[0], sy * half[1]] for sx in (-1, 1) for sy in (-1, 1)])
        rot = np.array([[c, -s], [s, c]])
        corners = corners @ rot.T
        lo = np.array([cx + corners[:, 0].min(), cy + corners[:, 1].min(), 0.0])
        hi = np.array([cx + corners[:, 0].max(), cy + corners[:, 1].max(), h])
        scene.boxes.append(Box(lo=lo, hi=hi, color=palette[i % len(palette)], kind="building", seed=i))
        # a small roof structure for texture
        if i < 5:
            scene.boxes.append(Box(
                lo=np.array([cx - 0.5, cy - 0.4, h]),
                hi=np.array([cx + 0.6, cy + 0.5, h + 0.9]),
                color=np.array([0.55, 0.54, 0.50]), kind="roofbox", seed=i + 40))

    # trees
    tree_pos = np.array([
        [-3.5, 3.5], [4.5, 4.0], [-1.5, -4.0], [5.0, -3.0], [-5.0, -1.5],
        [10.0, 0.5], [-8.0, 7.0], [1.0, -9.0], [-11.0, 2.0], [5.5, 9.5],
        [10.5, -2.0], [-2.0, 9.0],
    ], dtype=np.float64)
    for i, (x, y) in enumerate(tree_pos):
        r = 1.1 + rng.uniform(0.0, 0.7)
        z = 1.4 + rng.uniform(0.2, 0.9)
        scene.spheres.append(Sphere(center=np.array([x, y, z + r * 0.55]), radius=r,
                                    color=np.array([0.2, 0.35, 0.1]), seed=i))
        scene.boxes.append(Box(
            lo=np.array([x - 0.16, y - 0.16, 0.0]),
            hi=np.array([x + 0.16, y + 0.16, z + 0.5]),
            color=np.array([0.30, 0.22, 0.14]), kind="trunk", seed=i + 60))

    # a few street lamps / posts give thin vertical structure for matching
    for i, (x, y) in enumerate([[-4.0, 1.0], [3.0, 3.0], [-2.0, -2.5], [8.0, -4.0]]):
        scene.boxes.append(Box(
            lo=np.array([x - 0.09, y - 0.09, 0.0]),
            hi=np.array([x + 0.09, y + 0.09, 2.6]),
            color=np.array([0.5, 0.5, 0.5]), kind="trunk", seed=90 + i))
    return scene


def camera_ring(scene: Scene, n_views: int = 16, width: int = 768, height: int = 576,
                seed: int = 3, radius: float = 24.0):
    """Evenly spaced views around the scene, looking slightly down at it."""
    rng = np.random.default_rng(seed)
    f = 35.0 / 36.0 * float(width)
    model = CameraModel(f=f, cx=(width - 1) * 0.5, cy=(height - 1) * 0.5,
                        k1=-0.022, width=width, height=height)
    cams = []
    for i in range(n_views):
        ang = 2.0 * math.pi * i / n_views + rng.uniform(-0.04, 0.04)
        r = radius + rng.uniform(-1.5, 1.5)
        z = 8.5 + 4.2 * math.sin(0.7 * i + 0.4) + rng.uniform(-0.6, 0.6)
        C = np.array([r * math.cos(ang), r * math.sin(ang), z])
        target = np.array([0.0, 0.0, 2.0]) + rng.uniform(-2.5, 2.5, size=3) * np.array([1, 1, 0.25])
        cam = look_at(C, target, model=model, name=f"view_{i:02d}")
        cams.append(cam)
    return cams


# ----------------------------------------------------------------------------
# Rendering
# ----------------------------------------------------------------------------

def render_view(scene: Scene, cam: Camera, width: int, height: int,
                illum_seed: int = 0, noise: float = 1.5, jpeg_like: bool = True,
                supersample: float = 1.5):
    """Render one image with supersampling.

    Returns (rgb uint8 HxWx3, Z-depth float32 HxW, normals, sky mask).
    """
    ss = max(float(supersample), 1.0)
    Wr, Hr = int(round(width * ss)), int(round(height * ss))
    ms = cam.model
    model_s = CameraModel(f=ms.f * ss, cx=(ms.cx + 0.5) * ss - 0.5,
                          cy=(ms.cy + 0.5) * ss - 0.5, k1=ms.k1, width=Wr, height=Hr)
    dirs_cam = model_s.ray_grid(Wr, Hr).reshape(-1, 3)
    dirs_world = dirs_cam @ cam.R
    t, P, N, obj, face, miss = scene.trace(cam.center, dirs_world)
    albedo = scene.albedo(P, N, obj, face, rays=dirs_world)
    rgb = scene.shade(N, albedo)
    rgb[miss] = albedo[miss]
    # sensor response
    rgb = np.clip(rgb, 0.0, 1.0) ** (1.0 / 2.2)
    if jpeg_like:
        uv = np.stack(np.meshgrid(np.arange(Wr), np.arange(Hr)), axis=-1).reshape(-1, 2)
        nx = (uv[:, 0] - model_s.cx) / (0.5 * Wr)
        ny = (uv[:, 1] - model_s.cy) / (0.5 * Hr)
        rr = np.sqrt(nx * nx + ny * ny)
        vign = 1.0 - 0.16 * np.clip(rr / 1.2, 0, 1.4) ** 4
        rgb = rgb * vign[:, None]
        rgb = np.clip(rgb * (0.975 + 0.04 * value_noise(P, 1.2, 300 + illum_seed)[:, None]), 0, 1)
    rgb = rgb.reshape(Hr, Wr, 3)
    import cv2
    rgb8 = (rgb * 255.0).astype(np.float32)
    if ss > 1.0:
        rgb8 = cv2.resize(rgb8, (width, height), interpolation=cv2.INTER_AREA)
    # optical low-pass, then sensor noise
    rgb8 = cv2.GaussianBlur(rgb8, (0, 0), 0.75)
    if noise > 0:
        rng = np.random.default_rng(1000 + illum_seed)
        rgb8 = rgb8 + rng.normal(0.0, noise, rgb8.shape).astype(np.float32)
    rgb8 = np.clip(rgb8, 0, 255).astype(np.uint8)
    depth = (t * (dirs_world @ cam.view_dir)).astype(np.float32)
    depth[miss] = 0.0
    depth = depth.reshape(Hr, Wr)
    if ss > 1.0:
        depth = cv2.resize(depth, (width, height), interpolation=cv2.INTER_AREA)
    Nw = N.reshape(Hr, Wr, 3)
    Nc = Nw @ cam.R.T
    if ss > 1.0:
        Nc = cv2.resize(Nc, (width, height), interpolation=cv2.INTER_AREA)
    sky = cv2.resize(miss.reshape(Hr, Wr).astype(np.uint8), (width, height),
                     interpolation=cv2.INTER_NEAREST) > 0
    return rgb8, depth.astype(np.float32), Nc, sky


def render_ortho(scene: Scene, extent: float, gsd: float):
    """Nadir render used as ground-truth orthophoto and DSM."""
    n = int(round(2 * extent / gsd))
    xs = -extent + (np.arange(n) + 0.5) * (2 * extent / n)
    ys = extent - (np.arange(n) + 0.5) * (2 * extent / n)
    X, Y = np.meshgrid(xs, ys)
    # every ray starts above its own pixel: a true parallel (orthographic) view
    O = np.stack([X.ravel(), Y.ravel(), np.full(X.size, 40.0)], axis=1)
    D = np.zeros_like(O)
    D[:, 2] = -1.0
    t, P, N, obj, face, miss = scene.trace(O, D)
    albedo = scene.albedo(P, N, obj, face, rays=D)
    rgb = scene.shade(N, albedo)
    rgb = np.clip(rgb, 0, 1) ** (1.0 / 2.2)
    img = (np.clip(rgb, 0, 1) * 255.0).astype(np.uint8).reshape(n, n, 3)
    height = np.where(miss, -9999.0, 40.0 - t).reshape(n, n).astype(np.float32)
    return img, height


# ----------------------------------------------------------------------------
# Dataset writer
# ----------------------------------------------------------------------------

def generate_dataset(out_dir: str | Path, n_views: int = 16, width: int = 768,
                     height: int = 576, seed: int = 7, extent: float = 12.0,
                     gsd: float = 0.02, ortho: bool = True, verbose=print) -> dict:
    """Create a complete synthetic dataset with ground truth.

    Layout::

        out_dir/images/view_XX.jpg
        out_dir/gt/cameras.json
        out_dir/gt/depth/view_XX.npy        (Z depth, float32)
        out_dir/gt/ortho.png / dsm.npy
        out_dir/gt/extent.json
    """
    out_dir = Path(out_dir)
    img_dir = out_dir / "images"
    gt_dir = out_dir / "gt"
    img_dir.mkdir(parents=True, exist_ok=True)
    gt_dir.mkdir(parents=True, exist_ok=True)
    (gt_dir / "depth").mkdir(exist_ok=True)

    scene = make_village(seed)
    cams = camera_ring(scene, n_views=n_views, width=width, height=height, seed=seed + 11)
    gt_cams = []
    for i, cam in enumerate(cams):
        rgb, depth, Nc, miss = render_view(scene, cam, width, height, illum_seed=i)
        name = f"view_{i:02d}"
        io_utils.write_jpeg_with_exif(img_dir / f"{name}.jpg", rgb, focal_mm=35.0)
        np.save(gt_dir / "depth" / f"{name}.npy", depth.astype(np.float32))
        gt_cams.append({
            "name": name,
            "R": cam.R.tolist(),
            "t": cam.t.tolist(),
            "center": cam.center.tolist(),
            "f": cam.model.f,
            "cx": cam.model.cx,
            "cy": cam.model.cy,
            "k1": cam.model.k1,
            "width": width,
            "height": height,
        })
        if verbose:
            verbose(f"  rendered {name} ({i + 1}/{len(cams)})")
    io_utils.write_json(gt_dir / "cameras.json", gt_cams)
    io_utils.write_json(gt_dir / "scene.json", {
        "boxes": [{"lo": b.lo.tolist(), "hi": b.hi.tolist(), "kind": b.kind} for b in scene.boxes],
        "spheres": [{"c": s.center.tolist(), "r": s.radius} for s in scene.spheres],
        "extent": extent,
        "gsd": gsd,
    })

    if ortho:
        img, dsm = render_ortho(scene, extent, gsd)
        io_utils.write_image(gt_dir / "ortho.png", img)
        np.save(gt_dir / "dsm.npy", dsm)
        io_utils.write_json(gt_dir / "extent.json", {"extent": extent, "gsd": gsd})
        io_utils.write_world_file(gt_dir / "ortho.pgw", -extent, -extent, gsd,
                                  img.shape[1], img.shape[0])
        if verbose:
            verbose(f"  rendered ground-truth orthophoto {img.shape[1]}x{img.shape[0]}")
    return {"images": str(img_dir), "gt": str(gt_dir), "n_views": n_views}
