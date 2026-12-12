"""Multi-view geometry primitives: rotations, triangulation, similarity fit."""

from __future__ import annotations

import math

import numpy as np


# ----------------------------------------------------------------------------
# SO(3)
# ----------------------------------------------------------------------------

def skew(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64).reshape(3)
    return np.array(
        [[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]],
        dtype=np.float64,
    )


def rodrigues(w: np.ndarray) -> np.ndarray:
    """Rotation matrix from a rotation vector (axis * angle)."""
    w = np.asarray(w, dtype=np.float64).reshape(3)
    theta = float(np.linalg.norm(w))
    K = skew(w)
    if theta < 1e-12:
        return np.eye(3) + K
    K /= theta
    return np.eye(3) + math.sin(theta) * K + (1.0 - math.cos(theta)) * (K @ K)


def rotation_angle(R: np.ndarray) -> float:
    """Geodesic angle of a rotation matrix in radians."""
    R = np.asarray(R, dtype=np.float64)
    c = (np.trace(R) - 1.0) * 0.5
    return float(math.acos(max(-1.0, min(1.0, c))))


def rotation_angle_deg(R: np.ndarray) -> float:
    return math.degrees(rotation_angle(R))


def orthogonalize(R: np.ndarray) -> np.ndarray:
    """Nearest rotation matrix (SVD projection), guards against drift."""
    U, _, Vt = np.linalg.svd(np.asarray(R, dtype=np.float64))
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
    return U @ D @ Vt


# ----------------------------------------------------------------------------
# Triangulation
# ----------------------------------------------------------------------------

def rotation_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Smallest rotation that turns direction a onto direction b."""
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    a = a / max(np.linalg.norm(a), 1e-12)
    b = b / max(np.linalg.norm(b), 1e-12)
    v = np.cross(a, b)
    c = float(np.dot(a, b))
    s = float(np.linalg.norm(v))
    if s < 1e-12:
        if c > 0:
            return np.eye(3)
        axis = np.cross(a, [1.0, 0.0, 0.0])
        if np.linalg.norm(axis) < 1e-6:
            axis = np.cross(a, [0.0, 1.0, 0.0])
        axis /= np.linalg.norm(axis)
        return rodrigues(axis * np.pi)
    K = skew(v)
    return np.eye(3) + K + K @ K * ((1.0 - c) / (s * s))


def estimate_up(centers: np.ndarray, view_dirs: np.ndarray | None = None):
    """Estimate the world up direction from the plane of the camera centres.

    A ring of camera positions lies in a horizontal plane, so its normal is
    the up vector.  Returns None when the centres are nearly collinear.
    """
    C = np.asarray(centers, np.float64)
    if len(C) < 5:
        return None
    Cc = C - C.mean(axis=0)
    _, sv, Vt = np.linalg.svd(Cc, full_matrices=False)
    if sv[0] < 1e-9 or sv[2] > 0.35 * sv[0]:
        return None
    up = Vt[2] / np.linalg.norm(Vt[2])
    if view_dirs is not None:
        vd = np.mean(np.asarray(view_dirs, np.float64), axis=0)
        if np.dot(up, vd) > 0.0:
            up = -up
    return up


def triangulate_dlt(Ps: np.ndarray, xs: np.ndarray) -> np.ndarray:
    """Linear multi-view triangulation.

    Ps (M,3,4) projection matrices, xs (M,2) image points.
    Returns the homogeneous 3-D point (homogeneous, X/Y/Z/W).
    """
    Ps = np.asarray(Ps, dtype=np.float64).reshape(-1, 3, 4)
    xs = np.asarray(xs, dtype=np.float64).reshape(-1, 2)
    m = Ps.shape[0]
    A = np.zeros((2 * m, 4), dtype=np.float64)
    for i in range(m):
        P = Ps[i]
        x, y = xs[i]
        A[2 * i] = x * P[2] - P[0]
        A[2 * i + 1] = y * P[2] - P[1]
    # smallest singular vector of A
    try:
        _, _, Vt = np.linalg.svd(A, full_matrices=False)
        Xh = Vt[-1]
    except np.linalg.LinAlgError:
        return np.array([0.0, 0.0, 0.0, 0.0])
    return Xh


def triangulate_multi(
    Ps: np.ndarray, xs: np.ndarray, weights: np.ndarray | None = None
) -> np.ndarray:
    """Weighted multi-view triangulation returning a 3-D point (N,3).

    Uses a handful of iteratively reweighted linear solves, which keeps the
    result consistent with the reprojection error measured in pixels.
    """
    Ps = np.asarray(Ps, dtype=np.float64).reshape(-1, 3, 4)
    xs = np.asarray(xs, dtype=np.float64).reshape(-1, 2)
    m = Ps.shape[0]
    if weights is None:
        w = np.ones(m)
    else:
        w = np.asarray(weights, dtype=np.float64).reshape(-1)
        w = np.maximum(w, 1e-6)
    Xh = triangulate_dlt(Ps, xs)
    if abs(Xh[3]) < 1e-12:
        return np.zeros(3)
    X = Xh[:3] / Xh[3]
    for _ in range(4):
        A = np.zeros((2 * m, 4), dtype=np.float64)
        b = np.zeros(2 * m, dtype=np.float64)
        for i in range(m):
            P = Ps[i]
            u, v = xs[i]
            sw = math.sqrt(w[i])
            row_u = (u * P[2] - P[0]) * sw
            row_v = (v * P[2] - P[1]) * sw
            # linearization around X:  P0..2 * X = (p3 * X) * u
            A[2 * i] = row_u
            A[2 * i + 1] = row_v
            A[2 * i] += (row_u[3] - row_u[:3] @ X) * 0.0
            b[2 * i] = 0.0
            b[2 * i + 1] = 0.0
        # Gauss-Newton on the reprojection error (minimise ||P X / w - x||)
        # We solve for the increment using the linearised residual:
        JtJ = np.zeros((3, 3))
        Jtr = np.zeros(3)
        for i in range(m):
            P = Ps[i]
            Xh2 = np.append(X, 1.0)
            p = P @ Xh2
            if abs(p[2]) < 1e-12:
                continue
            u = p[0] / p[2]
            v = p[1] / p[2]
            r = np.array([u - xs[i, 0], v - xs[i, 1]]) * math.sqrt(w[i])
            # d(u,v)/dX
            du = (P[0, :3] - u * P[2, :3]) / p[2]
            dv = (P[1, :3] - v * P[2, :3]) / p[2]
            J = np.stack([du, dv]) * math.sqrt(w[i])
            JtJ += J.T @ J
            Jtr += J.T @ r
        try:
            dX = np.linalg.solve(JtJ + 1e-12 * np.eye(3), -Jtr)
        except np.linalg.LinAlgError:
            break
        X = X + dX
        if np.linalg.norm(dX) < 1e-10 * (1.0 + np.linalg.norm(X)):
            break
    return X


def triangulate_two(
    C1: np.ndarray, d1: np.ndarray, C2: np.ndarray, d2: np.ndarray
) -> tuple[np.ndarray, float, float, float]:
    """Midpoint triangulation of two rays.

    Returns (point, depth1, depth2, angle_rad). Depth is along each unit ray.
    """
    C1 = np.asarray(C1, dtype=np.float64)
    C2 = np.asarray(C2, dtype=np.float64)
    d1 = np.asarray(d1, dtype=np.float64)
    d2 = np.asarray(d2, dtype=np.float64)
    b = np.dot(d1, d2)
    det = 1.0 - b * b
    if abs(det) < 1e-10:
        return 0.5 * (C1 + C2), 0.0, 0.0, 0.0
    w0 = C2 - C1
    a = np.dot(d1, w0)
    c = np.dot(d2, w0)
    s = (a - b * c) / det
    t = (a * b - c) / det
    X = C1 + s * d1
    ang = math.acos(max(-1.0, min(1.0, abs(b))))
    return X, s, t, ang


def triangulation_angles(Ps: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Angle (radians) subtended at X by all camera pairs."""
    Ps = np.asarray(Ps, dtype=np.float64).reshape(-1, 3, 4)
    centers = []
    for P in Ps:
        M = P[:, :3]
        C = -np.linalg.solve(M, P[:, 3])
        centers.append(C)
    centers = np.array(centers)
    rays = centers - np.asarray(X)[None, :]
    n = np.linalg.norm(rays, axis=1, keepdims=True)
    n = np.where(n < 1e-12, 1.0, n)
    rays = rays / n
    g = rays @ rays.T
    np.clip(g, -1.0, 1.0, out=g)
    ang = np.arccos(g)
    iu = np.triu_indices(len(centers), k=1)
    if len(iu[0]) == 0:
        return np.zeros(1)
    return ang[iu]


def ensure_positive_depth(Ps: np.ndarray, X: np.ndarray) -> bool:
    for P in Ps:
        p = P @ np.append(X, 1.0)
        if p[2] <= 1e-9:
            return False
    return True


# ----------------------------------------------------------------------------
# Similarity alignment (Umeyama)
# ----------------------------------------------------------------------------

def umeyama(src: np.ndarray, dst: np.ndarray, with_scale: bool = True):
    """Least-squares similarity transform so that dst ~ s*R@src + t."""
    src = np.asarray(src, dtype=np.float64).reshape(-1, 3)
    dst = np.asarray(dst, dtype=np.float64).reshape(-1, 3)
    n = src.shape[0]
    mu_src = src.mean(axis=0)
    mu_dst = dst.mean(axis=0)
    S = src - mu_src
    D = dst - mu_dst
    cov = (D.T @ S) / n
    U, sigma, Vt = np.linalg.svd(cov)
    E = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        E[2, 2] = -1.0
    R = U @ E @ Vt
    if with_scale:
        var_src = (S * S).sum() / n
        s = float((sigma * np.diag(E)).sum() / max(var_src, 1e-18))
    else:
        s = 1.0
    t = mu_dst - s * R @ mu_src
    return s, R, t


def apply_similarity(points: np.ndarray, s: float, R: np.ndarray, t: np.ndarray):
    return s * (np.asarray(points, dtype=np.float64) @ R.T) + t


def point_cloud_rmse(a: np.ndarray, b: np.ndarray) -> float:
    n = min(len(a), len(b))
    if n == 0:
        return float("nan")
    return float(np.sqrt(np.mean(np.sum((a[:n] - b[:n]) ** 2, axis=1))))


def ray_plane_intersection(C, dirs, plane_point, plane_normal):
    """Intersect rays with a plane. Returns (points, t) with t>0 mask."""
    C = np.asarray(C, dtype=np.float64)
    dirs = np.asarray(dirs, dtype=np.float64).reshape(-1, 3)
    n = np.asarray(plane_normal, dtype=np.float64)
    denom = dirs @ n
    denom = np.where(np.abs(denom) < 1e-12, np.nan, denom)
    t = ((np.asarray(plane_point, dtype=np.float64) - C) @ n) / denom
    return C + t[:, None] * dirs, t
