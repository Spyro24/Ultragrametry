"""Mesh build-up, clean-up and export for finished reconstructions.

Two kinds of mesh are supported:

``wall``
    The open surface of the dense cloud.  The cloud is merged into evenly
    spaced points, each point looks at its nearest neighbours, and the
    neighbours are joined in angular order round the point normal.  The
    surface follows the measured points instead of the per-view depth grids.

``solid``
    A closed volume built from the dense point cloud.  The cloud goes into a
    voxel grid, the grid is sealed, the inside is filled and the surface is
    taken as the zero level of a distance field (surface nets).  The result is
    watertight by construction: every grid edge that crosses the surface gives
    exactly one quad, so every edge of the mesh is shared by two triangles.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from scipy import ndimage, sparse
from scipy.spatial import cKDTree

from . import io_utils

# Cells along the longest axis of the model, and the voxel budget per level.
DETAILS = {"draft": 140, "standard": 210, "fine": 300}
BUDGETS = {"draft": 8_000_000, "standard": 22_000_000, "fine": 46_000_000}

# Points kept for the nearest-neighbour surface, and how many neighbours each
# point looks at.
POINT_TARGETS = {"draft": 120_000, "standard": 260_000, "fine": 480_000}
KNN = 8
# A gap wider than this between two neighbours is a hole, not a triangle.
MAX_GAP = 2.0
# Longest triangle edge, in units of the farthest neighbour of the point.
REACH = 2.0
# A triangle must face the same way as the normals of its three points.
TILT = 0.2
# Another point this close to the triangle plane, and this near the middle of
# the triangle, means the triangle skips a point: it is a fold, not a surface.
SLAB = 0.8

_TYPES = {"float": "<f4", "float32": "<f4", "double": "<f8", "float64": "<f8",
          "uchar": "u1", "uint8": "u1", "char": "i1", "int8": "i1",
          "uint": "<u4", "uint32": "<u4", "int": "<i4", "int32": "<i4",
          "short": "<i2", "int16": "<i2", "ushort": "<u2", "uint16": "<u2"}


# ---------------------------------------------------------------------------
# PLY reading
# ---------------------------------------------------------------------------

def read_ply(path) -> dict:
    """Read a PLY file with vertices, colours, normals and triangles."""
    data = Path(path).read_bytes()
    end = data.find(b"end_header")
    if end < 0:
        raise IOError(f"not a PLY file: {path}")
    head = data[:end].decode("ascii", "replace").splitlines()
    body = data[data.find(b"\n", end) + 1:]
    fmt = "ascii"
    elements: list[dict] = []
    for line in head:
        t = line.split()
        if not t:
            continue
        if t[0] == "format":
            fmt = t[1]
        elif t[0] == "element":
            elements.append({"name": t[1], "count": int(t[2]), "props": []})
        elif t[0] == "property" and elements:
            elements[-1]["props"].append(t[1:])

    out = {"vertices": np.zeros((0, 3)), "colors": None, "normals": None,
           "faces": None}
    if fmt == "ascii":
        rows = body.decode("ascii", "replace").splitlines()
        pos = 0
        for el in elements:
            n = el["count"]
            chunk = rows[pos:pos + n]
            pos += n
            if el["name"] == "vertex":
                names = [p[-1] for p in el["props"]]
                arr = np.array([[float(v) for v in r.split()[:len(names)]]
                                for r in chunk if r.strip()], dtype=np.float64)
                if not len(arr):
                    break
                col = {k: i for i, k in enumerate(names)}
                out["vertices"] = arr[:, [col["x"], col["y"], col["z"]]]
                if {"red", "green", "blue"} <= set(names):
                    out["colors"] = arr[:, [col["red"], col["green"], col["blue"]]]
            elif el["name"] == "face":
                faces = []
                for r in chunk:
                    v = r.split()
                    if len(v) >= 4:
                        faces.append([int(v[1]), int(v[2]), int(v[3])])
                out["faces"] = np.array(faces, dtype=np.int64).reshape(-1, 3)
        return out

    off = 0
    for el in elements:
        props = el["props"]
        n = el["count"]
        has_list = any(p[0] == "list" for p in props)
        if not has_list:
            dt = np.dtype([(p[-1], np.dtype(_TYPES[p[0]])) for p in props])
            rec = np.frombuffer(body, count=n, dtype=dt, offset=off)
            off += dt.itemsize * n
            if el["name"] == "vertex":
                names = rec.dtype.names or ()
                out["vertices"] = np.stack([rec["x"], rec["y"], rec["z"]],
                                           axis=1).astype(np.float64)
                if {"red", "green", "blue"} <= set(names):
                    out["colors"] = np.stack([rec["red"], rec["green"], rec["blue"]],
                                             axis=1).astype(np.uint8)
                if {"nx", "ny", "nz"} <= set(names):
                    out["normals"] = np.stack([rec["nx"], rec["ny"], rec["nz"]],
                                              axis=1).astype(np.float32)
            continue

        # list properties: the faces of our own writer are three indices
        lp = [p for p in props if p[0] == "list"][0]
        idx_t = np.dtype(_TYPES[lp[2]])
        cnt_t = np.dtype(_TYPES[lp[1]])
        fixed = np.dtype([("k", cnt_t), ("a", idx_t), ("b", idx_t), ("c", idx_t)])
        if len(props) == 1 and len(body) - off == fixed.itemsize * n:
            rec = np.frombuffer(body, count=n, dtype=fixed, offset=off)
            off += fixed.itemsize * n
            out["faces"] = np.stack([rec["a"], rec["b"], rec["c"]],
                                    axis=1).astype(np.int64)
            continue
        # mixed layout: walk the records one by one
        faces = []
        pos = off
        for _ in range(n):
            vals = []
            for p in props:
                if p[0] == "list":
                    d = np.dtype(_TYPES[p[1]])
                    k = int(np.frombuffer(body, count=1, dtype=d, offset=pos)[0])
                    pos += d.itemsize
                    d = np.dtype(_TYPES[p[2]])
                    vals.append(list(np.frombuffer(body, count=k, dtype=d, offset=pos)))
                    pos += d.itemsize * k
                elif el["name"] == "face":
                    pos += np.dtype(_TYPES[p[0]]).itemsize
            if len(vals) == 1 and len(vals[0]) >= 3:
                faces.append(vals[0][:3])
        off = pos
        out["faces"] = np.array(faces, dtype=np.int64).reshape(-1, 3)
    return out


def _read_cloud(path):
    """Cloud points, colours and unit normals (normals may be None)."""
    data = read_ply(path)
    pts = np.asarray(data["vertices"], dtype=np.float64).reshape(-1, 3)
    cols = data["colors"]
    if cols is None or len(cols) != len(pts):
        cols = np.full((len(pts), 3), 190, np.uint8)
    nrm = data["normals"]
    if nrm is None or len(nrm) != len(pts):
        nrm = None
    else:
        nrm = np.asarray(nrm, dtype=np.float64).reshape(-1, 3)
        nrm = nrm / np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-9)
    return pts, np.asarray(cols, dtype=np.uint8), nrm


# ---------------------------------------------------------------------------
# Mesh clean-up
# ---------------------------------------------------------------------------

def _weld(verts, faces, colors, voxel):
    """Merge vertices that fall into the same small cell of a voxel grid."""
    key = np.floor((verts - verts.min(axis=0)) / max(voxel, 1e-9)).astype(np.int64)
    uniq, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    n = len(uniq)
    add = np.zeros((n, 3))
    cnt = np.zeros(n)
    np.add.at(add, inv, verts)
    np.add.at(cnt, inv, 1)
    v = add / np.maximum(cnt, 1)[:, None]
    if colors is None:
        c = None
    else:
        cadd = np.zeros((n, 3))
        np.add.at(cadd, inv, np.asarray(colors, np.float64))
        c = np.clip(cadd / np.maximum(cnt, 1)[:, None], 0, 255).astype(np.uint8)
    f = inv[faces]
    good = (f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])
    f = f[good]
    if len(f):
        srt = np.sort(f, axis=1)
        _, first = np.unique(srt, axis=0, return_index=True)
        f = f[np.sort(first)]
    return v, f.astype(np.int64), c


def _compact(verts, faces, colors):
    """Drop vertices no triangle uses."""
    used = np.zeros(len(verts), bool)
    used[faces.ravel()] = True
    if used.all():
        return verts, faces, colors
    remap = np.cumsum(used) - 1
    return (verts[used], remap[faces],
            colors[used] if colors is not None else None)


def _components(faces, nverts):
    e = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    g = sparse.coo_matrix((np.ones(len(e), np.int8), (e[:, 0], e[:, 1])),
                          shape=(nverts, nverts)).tocsr()
    n, lab = sparse.csgraph.connected_components(g, directed=False)
    return n, lab


def _drop_small_pieces(verts, faces, colors, min_share: float = 0.001):
    """Remove specks and keep every piece that carries real surface.

    The dense mesh comes out of MVS as one patch per view, so it is made of
    thousands of pieces that touch but do not share vertices.  Keeping only
    the biggest piece would throw away more than half of the model.  A piece
    is kept when it holds at least ``min_share`` of the triangles.
    """
    n, lab = _components(faces, len(verts))
    if n <= 1:
        return verts, faces, colors, 0, 1
    tri = np.bincount(lab[faces[:, 0]], minlength=n)
    keep = tri >= max(1.0, float(min_share) * len(faces))
    if not keep.any():
        keep[int(np.argmax(tri))] = True
    faces = faces[keep[lab[faces[:, 0]]]]
    verts, faces, colors = _compact(verts, faces, colors)
    kept = int(keep.sum())
    return verts, faces, colors, n - kept, kept


def _laplacian(verts, faces, passes: int, weight: float = 0.5):
    if passes <= 0 or not len(faces):
        return verts
    n = len(verts)
    e = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    g = sparse.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
    g = (g + g.T).tocsr()
    deg = np.asarray(g.sum(axis=1)).ravel()
    deg[deg == 0] = 1
    v = verts.copy()
    for _ in range(int(passes)):
        v = v + weight * ((g @ v) / deg[:, None] - v)
    return v


def _edge_stats(faces):
    """Open edges (used once) and edges used by more than two triangles."""
    if not len(faces):
        return 0, 0
    e = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    e = np.sort(e, axis=1)
    _, counts = np.unique(e, axis=0, return_counts=True)
    return int((counts == 1).sum()), int((counts > 2).sum())


def _volume(verts, faces):
    tri = verts[faces]
    return float(np.einsum("ij,ij->i", tri[:, 0],
                           np.cross(tri[:, 1], tri[:, 2])).sum() / 6.0)


def _vertex_normals(verts, faces):
    tri = verts[faces]
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    out = np.zeros_like(verts)
    for k in range(3):
        np.add.at(out, faces[:, k], fn)
    ln = np.linalg.norm(out, axis=1, keepdims=True)
    return (out / np.maximum(ln, 1e-12)).astype(np.float32)


# ---------------------------------------------------------------------------
# Solid mesh: voxel volume and surface nets
# ---------------------------------------------------------------------------

# 12 edges of a cell, as (corner a, corner b).  The corner bit order is
# x + 2 y + 4 z.
_EDGES = (
    (0, 1), (2, 3), (4, 5), (6, 7),   # along x
    (0, 2), (1, 3), (4, 6), (5, 7),   # along y
    (0, 4), (1, 5), (2, 6), (3, 7),   # along z
)


def _surface_nets(field: np.ndarray, origin: np.ndarray, voxel: float):
    """Closed triangle mesh on the zero level of a scalar field.

    One vertex per cell the surface passes through; one quad per grid edge
    that changes sign.  Every quad edge is shared, so the mesh has no holes.
    """
    inside = field < 0.0
    cx, cy, cz = (s - 1 for s in field.shape)
    cnt = inside[:-1, :-1, :-1].astype(np.uint8)
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                if dx or dy or dz:
                    cnt += inside[dx:dx + cx, dy:dy + cy, dz:dz + cz]
    active = (cnt > 0) & (cnt < 8)
    total = int(active.sum())
    if not total:
        return None, None

    ai, aj, ak = np.nonzero(active)
    corners = np.stack([field[ai + (k & 1), aj + ((k >> 1) & 1), ak + ((k >> 2) & 1)]
                        for k in range(8)], axis=1).astype(np.float64)

    local = np.zeros((total, 3))
    count = np.zeros(total)
    for axis in (0, 1, 2):
        for a, b in _EDGES[axis * 4:(axis + 1) * 4]:
            va, vb = corners[:, a], corners[:, b]
            cross = (va < 0.0) != (vb < 0.0)
            denom = np.where(va != vb, va - vb, 1.0)
            t = np.where(cross, np.clip(va / denom, 0.0, 1.0), 0.0)
            fixed = (a & 1, (a >> 1) & 1, (a >> 2) & 1)
            for c in range(3):
                local[:, c] += t if c == axis else np.where(cross, fixed[c], 0.0)
            count += cross
    local /= np.maximum(count, 1.0)[:, None]

    verts = origin + (np.stack([ai, aj, ak], axis=1) + local) * voxel
    vid = np.full(active.shape, -1, np.int64)
    vid[active] = np.arange(total)

    quads = []
    for axis in (0, 1, 2):
        if axis == 0:
            sign_lo = field[:-1, 1:-1, 1:-1]
            sign_hi = field[1:, 1:-1, 1:-1]
            v0, v1 = vid[:, :-1, :-1], vid[:, 1:, :-1]
            v2, v3 = vid[:, 1:, 1:], vid[:, :-1, 1:]
        elif axis == 1:
            sign_lo = field[1:-1, :-1, 1:-1]
            sign_hi = field[1:-1, 1:, 1:-1]
            v0, v1 = vid[:-1, :, :-1], vid[:-1, :, 1:]
            v2, v3 = vid[1:, :, 1:], vid[1:, :, :-1]
        else:
            sign_lo = field[1:-1, 1:-1, :-1]
            sign_hi = field[1:-1, 1:-1, 1:]
            v0, v1 = vid[:-1, :-1, :], vid[1:, :-1, :]
            v2, v3 = vid[1:, 1:, :], vid[:-1, 1:, :]
        # only edges that cross the surface carry a quad, and the winding
        # depends on which end is inside
        cross = ((sign_lo < 0.0) != (sign_hi < 0.0)).ravel()
        quad = np.stack([v0.ravel(), v1.ravel(), v2.ravel(), v3.ravel()], axis=1)[cross]
        flip = (sign_lo.ravel() > 0.0)[cross]
        quad[flip] = quad[flip][:, ::-1]
        quads.append(quad)
    quad = np.concatenate(quads, axis=0)
    quad = quad[(quad >= 0).all(axis=1)]
    if not len(quad):
        return None, None
    a, b, c, d = quad[:, 0], quad[:, 1], quad[:, 2], quad[:, 3]
    tri = np.concatenate([np.stack([a, b, c], axis=1),
                          np.stack([a, c, d], axis=1)], axis=0)
    tri = tri[(tri[:, 0] != tri[:, 1]) & (tri[:, 1] != tri[:, 2]) &
              (tri[:, 0] != tri[:, 2])]
    return verts, tri.astype(np.int64)


def _solid_from_cloud(points, colors, detail, say):
    cells = DETAILS.get(detail, DETAILS["standard"])
    budget = BUDGETS.get(detail, BUDGETS["standard"])
    # A few stray points would stretch the volume and make it coarse.
    lo = np.percentile(points, 0.5, axis=0)
    hi = np.percentile(points, 99.5, axis=0)
    inside = ((points >= lo) & (points <= hi)).all(axis=1)
    if inside.sum() > 0.9 * len(points):
        points = points[inside]
        colors = np.asarray(colors)[inside]
        lo = points.min(axis=0)
    span = np.maximum(points.max(axis=0) - lo, 1e-9)
    voxel = float(span.max()) / cells
    dims = np.ceil(span / voxel).astype(np.int64) + 4
    for _ in range(24):
        if float(np.prod(dims)) <= budget:
            break
        voxel *= 1.15
        dims = np.ceil(span / voxel).astype(np.int64) + 4
    origin = lo - 2.0 * voxel

    idx = np.floor((points - origin) / voxel).astype(np.int64)
    idx = np.clip(idx, 0, dims - 1)
    flat = (idx[:, 0] * dims[1] + idx[:, 1]) * dims[2] + idx[:, 2]
    uniq, inv = np.unique(flat, return_inverse=True)
    inv = inv.reshape(-1)
    occ = np.zeros(int(np.prod(dims)), bool)
    occ[uniq] = True
    occ = occ.reshape(tuple(dims))
    sums = np.zeros((len(uniq), 3))
    np.add.at(sums, inv, np.asarray(colors, np.float64))
    vox_color = np.clip(sums / np.bincount(inv)[:, None], 0, 255).astype(np.uint8)
    vx = np.stack(np.unravel_index(uniq, tuple(dims)), axis=1)
    say("mesh", f"voxel grid {dims[0]}×{dims[1]}×{dims[2]}", 0.22)

    # Grow the skin until it holds water, then fill the inside.  A cloud of a
    # closed object fills right away; an open scene stays a thick closed
    # shell, which is still a solid volume without holes.
    say("mesh", "closing the surface", 0.3)
    box = np.ones((3, 3, 3), bool)
    skin = ndimage.binary_dilation(occ, box, iterations=1)
    solid = ndimage.binary_fill_holes(skin)
    filled = float(solid.sum()) / max(float(skin.sum()), 1.0)
    if filled <= 1.05:
        # the skin leaks at one voxel: try a thicker one that holds water
        for grow in (2, 3):
            trial_skin = ndimage.binary_dilation(occ, box, iterations=grow)
            trial = ndimage.binary_fill_holes(trial_skin)
            trial_fill = float(trial.sum()) / max(float(trial_skin.sum()), 1.0)
            del trial_skin
            if trial_fill > 1.05:
                solid, filled = trial, trial_fill
                break
            del trial
    if filled > 1.05:
        # pull the skin back after the fill so the size stays true
        solid = ndimage.binary_erosion(solid, box, iterations=1)
        say("mesh", "the volume is closed and filled", 0.4)
    else:
        say("mesh", "the surface is open, using a thin closed shell", 0.4)
    del occ, skin
    solid = np.pad(solid, 2, constant_values=False)
    origin = origin - 2.0 * voxel

    say("mesh", "surface from the density field", 0.5)
    # A blurred volume gives a smooth zero level and a regular gradient.
    field = (np.float32(0.5) -
             ndimage.gaussian_filter(solid.astype(np.float32), 1.0)).astype(np.float32)
    # No value may sit exactly on zero and the border must stay outside,
    # otherwise a grid edge can cross the surface on one side only.
    field[field == 0.0] = np.float32(-1e-6)
    field[[0, -1], :, :] = 1.0
    field[:, [0, -1], :] = 1.0
    field[:, :, [0, -1]] = 1.0
    verts, faces = _surface_nets(field, origin, voxel)
    del field, solid
    if verts is None or faces is None or not len(faces):
        raise RuntimeError("the solid mesh came out empty")

    tree = cKDTree(origin + (vx + 0.5) * voxel)
    _, near = tree.query(verts)
    vcols = vox_color[near]
    return verts, faces, vcols, float(filled)


# ---------------------------------------------------------------------------
# Wall mesh: triangles between nearest neighbours
# ---------------------------------------------------------------------------

def _downsample(points, colors, normals, target: int, say):
    """Average the cloud in cells, with the cells as small as the budget allows.

    One point per cell keeps the spacing even, which is what the neighbour
    search below needs.  A smaller cell size keeps more of the detail.
    """
    lo = points.min(axis=0)
    span = float(np.max(points.max(axis=0) - lo)) or 1.0
    voxel = span * float(np.sqrt(6.0 / max(target, 1)))
    inv = cnt = None
    for _ in range(12):
        key = np.floor((points - lo) / max(voxel, 1e-9)).astype(np.int64)
        flat = key[:, 0] * 1_000_003 + key[:, 1] * 1009 + key[:, 2]
        _, inv, cnt = np.unique(flat, return_inverse=True, return_counts=True)
        if 0.75 * target <= len(cnt) <= target:
            break
        voxel *= float(np.clip(np.sqrt(len(cnt) / target), 0.5, 2.0))
    n = len(cnt)
    p = np.zeros((n, 3))
    c = np.zeros((n, 3))
    m = np.zeros((n, 3))
    np.add.at(p, inv, points)
    np.add.at(c, inv, np.asarray(colors, np.float64))
    np.add.at(m, inv, np.asarray(normals, np.float64))
    p /= cnt[:, None]
    c /= cnt[:, None]
    m /= np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-9)
    say("mesh", f"{n} points, {voxel:.4f} apart", 0.2)
    return p, np.clip(c, 0, 255).astype(np.uint8), m


def _plane_normals(points, idx, ref):
    """Unit normals from the best plane through each point and its neighbours."""
    nb = points[idx]
    nb = nb - nb.mean(axis=1, keepdims=True)
    cov = np.einsum("nki,nkj->nij", nb, nb)
    _, vecs = np.linalg.eigh(cov)
    nrm = vecs[:, :, 0]
    if ref is None:
        ref = points - points.mean(axis=0)
    flip = np.einsum("ij,ij->i", nrm, ref) < 0.0
    nrm[flip] *= -1.0
    return nrm


def _min_angle(tri, points):
    """How fat a triangle is: the cosine of its widest angle (smaller is better)."""
    p = points[tri]
    l = np.stack([np.linalg.norm(p[:, 1] - p[:, 0], axis=1),
                  np.linalg.norm(p[:, 2] - p[:, 1], axis=1),
                  np.linalg.norm(p[:, 0] - p[:, 2], axis=1)], axis=1)
    l2 = l * l
    cos = np.stack([l2[:, 1] + l2[:, 2] - l2[:, 0],
                    l2[:, 2] + l2[:, 0] - l2[:, 1],
                    l2[:, 0] + l2[:, 1] - l2[:, 2]], axis=1) / \
        (2.0 * np.maximum(l[:, [1, 2, 0]] * l[:, [2, 0, 1]], 1e-18))
    return cos.max(axis=1)


def _one_side(tri, points, rounds: int = 6):
    """Keep at most two triangles on any edge, so the surface does not fold.

    At an edge with more than two triangles, only the two fattest stay.
    """
    tri = tri.copy()
    n = len(points)
    for _ in range(rounds):
        e = np.stack([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]], axis=1)
        key = np.sort(e, axis=2)
        flat = key[:, :, 0] * n + key[:, :, 1]
        _, inv, cnt = np.unique(flat.ravel(), return_inverse=True, return_counts=True)
        if not (cnt[inv] > 2).any():
            break
        quality = -_min_angle(tri, points)
        tid = np.repeat(np.arange(len(tri)), 3)
        sel = cnt[inv] > 2
        tid, eid = tid[sel], inv[sel]
        qual = np.repeat(quality, 3)[sel]
        order = np.lexsort((-qual, eid))
        tid, eid = tid[order], eid[order]
        start = np.searchsorted(eid, np.arange(len(cnt)))
        rank = np.arange(len(tid)) - start[eid]
        drop = np.zeros(len(tri), bool)
        drop[tid[rank >= 2]] = True
        tri = tri[~drop]
    return tri


def _knn_surface(points, normals, dist, idx, tree):
    """Triangles between each point and the next two neighbours in the ring.

    The neighbours of a point are put in angular order around its normal, so
    walking the ring gives the triangles that sit in the tangent plane.  Three
    tests keep the surface clean: no triangle across a hole, no triangle whose
    circle holds another point, and no edge with more than two triangles.
    """
    n, k = idx.shape
    helper = np.zeros_like(normals)
    helper[np.arange(n), np.abs(normals).argmin(axis=1)] = 1.0
    u = np.cross(helper, normals)
    u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-12)
    v = np.cross(normals, u)
    d = points[idx] - points[:, None, :]
    ang = np.arctan2(np.einsum("nki,ni->nk", d, v),
                     np.einsum("nki,ni->nk", d, u))
    del d
    order = np.argsort(ang, axis=1)
    nb = np.take_along_axis(idx, order, axis=1)
    ang = np.take_along_axis(ang, order, axis=1)
    a = nb
    b = np.roll(nb, -1, axis=1)
    gap = np.mod(np.roll(ang, -1, axis=1) - ang, 2.0 * np.pi)
    reach = REACH * dist[:, 0][:, None]
    edge = np.linalg.norm(points[a] - points[b], axis=-1)
    ok = (gap < MAX_GAP) & (edge <= reach) & (a != b)
    owner = np.broadcast_to(np.arange(n, dtype=np.int64)[:, None], nb.shape)
    tri = np.stack([owner[ok], a[ok], b[ok]], axis=1)
    if not len(tri):
        return None, None

    # each triangle is seen from its three corners: keep one copy
    srt = np.sort(tri, axis=1)
    _, first = np.unique(srt, axis=0, return_index=True)
    tri = tri[np.sort(first)]

    p = points[tri]
    fn = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    area = np.linalg.norm(fn, axis=1)
    facing = np.einsum("ij,ij->i", fn, normals[tri].mean(axis=1))
    cosang = facing / np.maximum(area, 1e-12)
    keep = (area > 0.0) & (np.abs(cosang) >= TILT)
    tri, cosang = tri[keep], cosang[keep]
    if not len(tri):
        return None, None

    # a triangle whose circle holds another point skips that point: it covers
    # ground that a better triangle already covers, so it comes out
    tri = _empty_circle(tri, points, tree)
    tri = _one_side(tri, points)
    if not len(tri):
        return None, None

    # wind every triangle the same way as the normals of its three points
    p = points[tri]
    fn = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    cosang = np.einsum("ij,ij->i", fn, normals[tri].mean(axis=1)) / \
        np.maximum(np.linalg.norm(fn, axis=1), 1e-12)
    flip = cosang < 0.0
    tri[flip] = tri[flip][:, ::-1]
    return points, tri


def _empty_circle(tri, points, tree):
    """Drop triangles that pass over a nearer point (a fold in the surface)."""
    p = points[tri]
    e1, e2 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    fn = np.cross(e1, e2)
    area = np.linalg.norm(fn, axis=1)
    aa = np.einsum("ij,ij->i", e1, e1)
    bb = np.einsum("ij,ij->i", e2, e2)
    ab = np.einsum("ij,ij->i", e1, e2)
    den = 2.0 * (aa * bb - ab * ab)
    good = den > 1e-20
    tri, p, fn, area = tri[good], p[good], fn[good], area[good]
    e1, e2, aa, bb, ab, den = (e1[good], e2[good], aa[good], bb[good], ab[good],
                              den[good])
    if not len(tri):
        return tri
    al = (bb * (aa - ab)) / den
    be = (aa * (bb - ab)) / den
    centre = p[:, 0] + al[:, None] * e1 + be[:, None] * e2
    radius = np.linalg.norm(centre - p[:, 0], axis=1)
    normal = fn / np.maximum(area, 1e-12)[:, None]
    qd, qi = tree.query(centre, k=5, workers=-1)
    bad = np.zeros(len(tri), bool)
    for j in range(qi.shape[1]):
        idxq = qi[:, j]
        corner = (idxq == tri[:, 0]) | (idxq == tri[:, 1]) | (idxq == tri[:, 2])
        hit = (~corner) & (qd[:, j] < radius)
        # a point far above or below the triangle does not count
        off = np.abs(np.einsum("ij,ij->i", points[idxq] - centre, normal))
        bad |= hit & (off < SLAB * radius)
    return tri[~bad]


def _wall_from_cloud(points, colors, cnormals, detail: str, say):
    """Open surface with one vertex per point and triangles to its neighbours."""
    target = POINT_TARGETS.get(detail, POINT_TARGETS["standard"])
    say("mesh", f"merging {len(points)} points", 0.12)
    pts, cols, ref = _downsample(points, colors, cnormals, target, say)
    say("mesh", "normals from the neighbours", 0.35)
    tree = cKDTree(pts)
    dist, idx = tree.query(pts, k=KNN + 1, workers=-1)
    normals = _plane_normals(pts, idx, ref)
    say("mesh", "triangles between the nearest neighbours", 0.55)
    verts, faces = _knn_surface(pts, normals, dist[:, 1:], idx[:, 1:], tree)
    if verts is None or not len(faces):
        raise RuntimeError("the nearest neighbour surface came out empty")
    return verts, faces, cols


# ---------------------------------------------------------------------------
# Export writers
# ---------------------------------------------------------------------------

def _write_stl(path, verts, faces) -> None:
    tri = verts[faces].astype(np.float32)
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    n = n / np.maximum(ln, 1e-12)
    rec = np.zeros(len(faces), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)),
                                      ("a", "<u2")])
    rec["n"], rec["v"] = n, tri
    with open(path, "wb") as f:
        f.write(b"Ultragrametry mesh".ljust(80, b" "))
        f.write(np.int32(len(faces)).tobytes())
        f.write(rec.tobytes())


def _write_preview(path, verts, faces, normals, colors) -> None:
    nv, nt = len(verts), len(faces)
    with open(path, "wb") as f:
        f.write(np.array([nv, nt], "<i4").tobytes())
        f.write(np.ascontiguousarray(verts, "<f4").tobytes())
        f.write(np.ascontiguousarray(normals, "<f4").tobytes())
        f.write(np.ascontiguousarray(faces, "<u4").tobytes())
        f.write(np.ascontiguousarray(colors, "u1").tobytes())


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def build(run_dir, mode: str = "solid", detail: str = "standard", smooth: int = 2,
          keep_largest: bool = True, progress=None) -> dict:
    """Build, clean and save one mesh for a result folder.  Returns stats."""
    t0 = time.time()
    run_dir = Path(run_dir)
    out = run_dir / "export"
    out.mkdir(parents=True, exist_ok=True)
    say = progress or (lambda stage, message, fraction=0.0: None)
    if mode not in ("solid", "wall"):
        raise ValueError("mesh type must be 'solid' or 'wall'")
    detail = detail if detail in DETAILS else "standard"
    smooth = max(0, min(8, int(smooth)))

    say("mesh", "reading the reconstruction", 0.05)
    filled = 0.0
    from_cloud = False
    if mode == "solid":
        cloud = run_dir / "dense" / "cloud.ply"
        if not cloud.is_file():
            raise RuntimeError("this result has no dense cloud, run with dense MVS on")
        points, colors, _ = _read_cloud(cloud)
        if len(points) < 500:
            raise RuntimeError("the dense cloud is too small for a solid mesh")
        say("mesh", f"voxelising {len(points)} points", 0.14)
        verts, faces, vcols, filled = _solid_from_cloud(points, colors, detail, say)
    else:
        # the nearest neighbour surface needs the dense cloud, the same points
        # that the depth maps gave; the per-view mesh is only a fallback
        cloud = run_dir / "dense" / "cloud.ply"
        if cloud.is_file():
            points, colors, cnormals = _read_cloud(cloud)
            if len(points) >= 500:
                verts, faces, vcols = _wall_from_cloud(points, colors, cnormals,
                                                       detail, say)
                from_cloud = True
        if not from_cloud:
            ply = run_dir / "dense" / "mesh.ply"
            if not ply.is_file():
                raise RuntimeError("this result has no dense mesh, run with dense MVS on")
            data = read_ply(ply)
            verts = np.asarray(data["vertices"], np.float64).reshape(-1, 3)
            faces = data["faces"]
            vcols = data["colors"]
            if faces is None or not len(faces):
                raise RuntimeError("the dense mesh has no triangles")
            if vcols is None or len(vcols) != len(verts):
                vcols = np.full((len(verts), 3), 190, np.uint8)

    span = float(np.max(verts.max(axis=0) - verts.min(axis=0))) or 1.0
    if mode == "wall" and not from_cloud:
        say("mesh", "welding vertices", 0.62)
        # the MVS mesh is already welded on a grid of span/1200; weld again
        # only for near-identical vertices, a coarser grid would fold thin
        # parts together and add non-manifold edges
        verts, faces, vcols = _weld(verts, faces, vcols, span / 2400.0)
    else:
        # the solid surface comes out welded already; welding again would
        # merge vertices across thin parts and break the closed surface
        faces = faces[(faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) &
                      (faces[:, 0] != faces[:, 2])]
    say("mesh", "removing small pieces", 0.7)
    dropped = pieces = 0
    if keep_largest:
        verts, faces, vcols, dropped, pieces = _drop_small_pieces(verts, faces, vcols)
    else:
        pieces = _components(faces, len(verts))[0]
    if smooth > 0 and len(faces):
        say("mesh", "smoothing", 0.76)
        verts = _laplacian(verts, faces, smooth)
    verts, faces, vcols = _compact(verts, faces, vcols)

    if not len(faces):
        raise RuntimeError("no triangles are left after clean-up")
    open_edges, nonmanifold = _edge_stats(faces)
    watertight = open_edges == 0
    volume = _volume(verts, faces)
    if open_edges == 0 and volume < 0.0:
        faces = faces[:, ::-1].copy()
        volume = -volume
    normals = _vertex_normals(verts, faces)

    say("mesh", "writing files", 0.88)
    base = f"{mode}-mesh"
    io_utils.write_ply(out / f"{base}.ply", verts, vcols, normals, faces,
                       comments=["Ultragrametry " + mode + " mesh"])
    io_utils.write_obj(out / f"{base}.obj", verts, vcols, faces)
    _write_stl(out / f"{base}.stl", verts, faces)
    _write_preview(out / "preview.bin", verts, faces, normals, vcols)

    files = []
    for suffix, label in ((".stl", "STL (3-D print)"), (".ply", "PLY (colour)"),
                          (".obj", "OBJ (colour)")):
        p = out / f"{base}{suffix}"
        files.append({"label": label, "path": f"export/{p.name}",
                      "bytes": p.stat().st_size})
    lo = verts.min(axis=0)
    hi = verts.max(axis=0)
    stats = {
        "mode": mode,
        "detail": detail,
        "smoothing": smooth,
        "keep_largest": bool(keep_largest),
        "vertices": int(len(verts)),
        "triangles": int(len(faces)),
        "watertight": bool(watertight),
        "open_edges": int(open_edges),
        "nonmanifold_edges": int(nonmanifold),
        "pieces": int(pieces),
        "pieces_removed": int(dropped),
        "solid_fill": round(float(filled), 3),
        "volume": round(volume, 6),
        "size": [round(float(hi[k] - lo[k]), 6) for k in range(3)],
        "seconds": round(time.time() - t0, 1),
        "built": time.strftime("%Y-%m-%d %H:%M:%S"),
        "files": files,
        "preview": "export/preview.bin",
    }
    io_utils.write_json(out / "mesh.json", stats)
    say("mesh", "mesh ready", 1.0)
    return stats
