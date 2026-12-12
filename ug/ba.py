"""Sparse bundle adjustment with a Schur complement (points eliminated).

The optimiser solves the classical photogrammetric adjustment problem

    min sum_ij  rho( || pi(T_i, K, k1, X_j) - x_ij|| )

for camera rotations/translations, one shared focal length and one shared
radial distortion coefficient, and all 3-D points.  Rotation updates are
left-multiplied increments (R <- exp(dw) R), which keeps the Jacobians
simple and well conditioned.

The normal equations are partitioned into camera parameters ``c`` and point
parameters ``p``::

    [ U  W ] [dc]   [-gc]
    [ Wt V ] [dp] = [-gp]

``V`` is block diagonal (3x3 per point), so the reduced camera system is

    (U - W V^-1 Wt) dc = -gc + W V^-1 gp,

which is tiny (<< 1000 parameters) even for tens of thousands of points.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import scipy.sparse as sp

from .camera import Camera, CameraModel
from .geo import rodrigues


def _skew_batch(v: np.ndarray) -> np.ndarray:
    n = v.shape[0]
    S = np.zeros((n, 3, 3), dtype=np.float64)
    S[:, 0, 1] = -v[:, 2]
    S[:, 0, 2] = v[:, 1]
    S[:, 1, 0] = v[:, 2]
    S[:, 1, 2] = -v[:, 0]
    S[:, 2, 0] = -v[:, 1]
    S[:, 2, 1] = v[:, 0]
    return S


def _huber(e: np.ndarray, delta: float) -> np.ndarray:
    return np.where(e <= delta, 0.5 * e * e, delta * (e - 0.5 * delta))


@dataclass
class BAConfig:
    max_iters: int = 30
    robust_delta: float = 3.0          # pixels
    fix_model: bool = False
    prior_f_rel: float = 0.15          # sigma of focal prior, relative
    prior_k1: float = 0.06             # sigma of distortion prior
    fix_cameras: frozenset[int] = field(default_factory=lambda: frozenset({0}))
    verbose: Callable[[str], None] | None = None
    tolerance: float = 1e-9
    trace: bool = False


@dataclass
class BAResult:
    cameras: list
    points: np.ndarray
    model: CameraModel
    reproj_rms: float
    cost0: float
    cost1: float
    iterations: int
    seconds: float
    converged: bool


class BundleAdjuster:
    """Gauss-Newton/LM bundle adjustment over shared intrinsics."""

    def __init__(self, cameras: list[Camera], points: np.ndarray,
                 cam_idx: np.ndarray, pt_idx: np.ndarray, uv: np.ndarray,
                 model: CameraModel, cfg: BAConfig | None = None):
        self.cfg = cfg or BAConfig()
        self.n_cams = len(cameras)
        self.cameras = cameras
        self.model = model.copy()
        self.points = np.asarray(points, dtype=np.float64).copy()
        self.cam_idx = np.asarray(cam_idx, dtype=np.int64)
        self.pt_idx = np.asarray(pt_idx, dtype=np.int64)
        self.uv = np.asarray(uv, dtype=np.float64)

        # keep only points that exist and observations that are finite
        valid = (self.pt_idx >= 0) & (self.pt_idx < len(self.points))
        valid &= np.isfinite(self.uv).all(axis=1)
        self.cam_idx = self.cam_idx[valid]
        self.pt_idx = self.pt_idx[valid]
        self.uv = self.uv[valid]

        self.R = np.array([c.R for c in cameras], dtype=np.float64)
        self.t = np.array([c.t for c in cameras], dtype=np.float64)
        self.Kc = 6 * self.n_cams + 2
        self.fixed = set(self.cfg.fix_cameras)
        self.off = np.full(self.n_cams, -1, dtype=np.int64)
        base = 0
        for i in range(self.n_cams):
            if i in self.fixed:
                continue
            self.off[i] = base
            base += 6
        self.free_cams = np.array([i for i in range(self.n_cams) if self.off[i] >= 0], dtype=np.int64)
        self.f_idx = self.Kc - 2
        self.k_idx = self.Kc - 1
        self.f_prior = float(model.f)

    # ------------------------------------------------------------------
    def _project_all(self, R, t, points, model):
        O = len(self.cam_idx)
        Xw = points[self.pt_idx]
        Rr = R[self.cam_idx]
        Xc = np.einsum("nij,nj->ni", Rr, Xw) + t[self.cam_idx]
        uv, J, dk, df = model.project_jac(Xc)
        return uv, J, dk, df, Xc

    def _residuals(self):
        uv, J, dk, df, Xc = self._project_all(self.R, self.t, self.points, self.model)
        r = uv - self.uv
        e = np.linalg.norm(r, axis=1)
        return r, e, J, dk, df, Xc

    def _normal_blocks(self, r, e, J, dk, df, Xc, delta):
        cfg = self.cfg
        O = len(r)
        w = np.ones(O)
        big = e > delta
        w[big] = delta / np.maximum(e[big], 1e-12)
        sw = np.sqrt(w)
        rw = (r * sw[:, None]).reshape(-1)

        A = Xc - self.t[self.cam_idx]              # R @ Xw
        Jw = J @ (-_skew_batch(A))                 # (O,2,3) wrt d omega
        Jcam = np.concatenate([Jw, J], axis=2) * sw[:, None, None]  # (O,2,6)
        dfw = df * sw[:, None]
        dkw = dk * sw[:, None]
        # point Jacobian: d(u,v)/dX_world = d(u,v)/dX_cam @ R
        Jpt = np.einsum("nij,njk->nik", J, self.R[self.cam_idx]) * sw[:, None, None]

        P = len(self.points)
        Jc = self._sparse_cam(Jcam, dfw, dkw, O)
        Jp = self._sparse_pt(Jpt, O, P)

        U = (Jc.T @ Jc).toarray()
        g_c = Jc.T @ rw
        W = Jc.T @ Jp                              # (Kc, 3P)
        g_p = (Jp.T @ rw).reshape(P, 3)

        V = np.zeros((P, 3, 3))
        for k in range(2):
            vk = Jpt[:, k, :]
            np.add.at(V, self.pt_idx, vk[:, :, None] * vk[:, None, :])

        # robust priors keep self-calibration stable
        sig_f = max(cfg.prior_f_rel * self.model.f, 1e-6)
        rp = (self.model.f - self.f_prior) / sig_f
        U[self.f_idx, self.f_idx] += 1.0 / sig_f ** 2
        g_c[self.f_idx] += rp / sig_f
        rp = self.model.k1 / cfg.prior_k1
        U[self.k_idx, self.k_idx] += 1.0 / cfg.prior_k1 ** 2
        g_c[self.k_idx] += rp / cfg.prior_k1
        return U, g_c, W, V, g_p, rw, e

    def _sparse_cam(self, Jcam, dfw, dkw, O):
        rows = np.stack([2 * np.arange(O), 2 * np.arange(O) + 1], axis=1)
        free = self.off[self.cam_idx] >= 0
        data, ri, ci = [], [], []
        if free.any():
            rb = np.repeat(rows[free][:, :, None], 6, axis=2)
            cb = (self.off[self.cam_idx[free]][:, None, None]
                  + np.zeros((1, 2, 1), dtype=np.int64) + np.arange(6)[None, None, :])
            data.append(Jcam[free].ravel())
            ri.append(rb.ravel())
            ci.append(cb.ravel())
        rf = rows.ravel()
        data.append(dfw.ravel())
        ri.append(rf)
        ci.append(np.full(2 * O, self.f_idx))
        data.append(dkw.ravel())
        ri.append(rf)
        ci.append(np.full(2 * O, self.k_idx))
        if not data:
            return sp.csr_matrix((2 * O, self.Kc))
        return sp.coo_matrix(
            (np.concatenate(data), (np.concatenate(ri), np.concatenate(ci))),
            shape=(2 * O, self.Kc),
        ).tocsr()

    def _sparse_pt(self, Jpt, O, P):
        rows = np.stack([2 * np.arange(O), 2 * np.arange(O) + 1], axis=1)
        rb = np.repeat(rows[:, :, None], 3, axis=2)
        cb = (3 * self.pt_idx[:, None, None]
              + np.zeros((1, 2, 1), dtype=np.int64) + np.arange(3)[None, None, :])
        return sp.coo_matrix((Jpt.ravel(), (rb.ravel(), cb.ravel())),
                             shape=(2 * O, 3 * P)).tocsr()

    # ------------------------------------------------------------------
    def optimize(self) -> BAResult:
        cfg = self.cfg
        t_start = time.time()
        log = cfg.verbose or (lambda s: None)
        self.f_prior = self.model.f

        r, e, J, dk, df, Xc = self._residuals()
        cost = float(_huber(e, cfg.robust_delta).sum())
        cost0 = cost
        lam = 1e-3
        converged = False
        it = 0
        history = []
        for it in range(1, cfg.max_iters + 1):
            if e.size == 0:
                break
            # Build the reduced system
            U, g_c, W, V, g_p, rw, e = self._normal_blocks(
                r, e, J, dk, df, Xc, cfg.robust_delta)
            P = len(self.points)

            # damping on the point blocks (Marquardt scaling)
            diagV = np.diagonal(V, axis1=1, axis2=2)  # (P,3)
            damp = np.zeros((P, 3, 3))
            idx3 = np.arange(3)
            damp[:, idx3, idx3] = np.maximum(diagV, 1e-9)
            Vd = V + lam * damp
            try:
                Vinv = np.linalg.inv(Vd)
            except np.linalg.LinAlgError:
                Vinv = np.linalg.pinv(Vd)

            # column scaling matrix for W: D = block diag(Vinv)
            p3 = 3 * np.arange(P)
            roww = np.repeat(p3[:, None] + idx3[None, :], 3, axis=1)
            colw = np.tile(p3[:, None] + idx3[None, :], (1, 3))
            Dl = sp.coo_matrix((Vinv.reshape(P, 9).ravel(), (roww.ravel(), colw.ravel())),
                               shape=(3 * P, 3 * P)).tocsr()
            Ws = (W @ Dl).tocsr()
            S = U - (Ws @ W.T).toarray()

            gpe = np.einsum("pij,pj->pi", Vinv, g_p)
            rhs = -g_c + W @ gpe.ravel()

            diagU = np.maximum(np.diagonal(U), 1e-9)
            S_d = S + lam * np.diag(diagU)
            S_d[np.diag_indices_from(S_d)] += 1e-9
            try:
                dc = np.linalg.solve(S_d, rhs)
            except np.linalg.LinAlgError:
                dc = np.linalg.lstsq(S_d, rhs, rcond=None)[0]

            Wt_dc = (W.T @ dc).reshape(P, 3)
            dp = -np.einsum("pij,pj->pi", Vinv, g_p + Wt_dc)

            # apply the increment
            R_new = self.R.copy()
            t_new = self.t.copy()
            for i in self.free_cams:
                o = self.off[i]
                R_new[i] = rodrigues(dc[o:o + 3]) @ self.R[i]
                t_new[i] = self.t[i] + dc[o + 3:o + 6]
            f_new = self.model.f + dc[self.f_idx]
            k_new = self.model.k1 + dc[self.k_idx]
            if cfg.fix_model:
                f_new, k_new = self.model.f, self.model.k1
            f_new = float(np.clip(f_new, 0.15 * max(self.model.width, 1),
                                  6.0 * max(self.model.width, 1)))
            k_new = float(np.clip(k_new, -0.6, 0.6))
            X_new = self.points + dp

            # evaluate
            uv2, J2, dk2, df2, Xc2 = self._project_all(R_new, t_new, X_new,
                                                       self.model.copy(f=f_new, k1=k_new))
            r2 = uv2 - self.uv
            e2 = np.linalg.norm(r2, axis=1)
            cost2 = float(_huber(e2, cfg.robust_delta).sum())

            accepted = np.isfinite(cost2) and cost2 < cost
            if accepted:
                self.R, self.t = R_new, t_new
                self.points = X_new
                self.model = self.model.copy(f=f_new, k1=k_new)
                improvement = (cost - cost2) / max(cost, 1e-12)
                cost = cost2
                r, e, J, dk, df, Xc = r2, e2, J2, dk2, df2, Xc2
                lam = max(lam * 0.3, 1e-9)
                history.append(cost)
                if cfg.trace:
                    log(f"  it {it:02d} cost {cost:.3f} lam {lam:.1e} f {f_new:.2f} "
                        f"k1 {k_new:+.5f} rms {float(np.sqrt(np.mean(e2**2))):.3f}")
                if improvement < cfg.tolerance:
                    converged = True
                    break
            else:
                lam = min(lam * 8.0, 1e10)
                if cfg.trace:
                    log(f"  it {it:02d} REJECT cost {cost2:.3f} lam {lam:.1e}")
                if lam >= 1e9:
                    converged = True
                    break

        # final statistics
        uv, _, _, _, _ = self._project_all(self.R, self.t, self.points, self.model)
        rms = float(np.sqrt(np.mean(np.sum((uv - self.uv) ** 2, axis=1)))) if len(uv) else 0.0
        secs = time.time() - t_start
        log(f"BA: {it} iters, rms {rms:.3f}px, f={self.model.f:.2f}, "
            f"k1={self.model.k1:+.5f}, {secs:.2f}s")

        cams = []
        for i, c in enumerate(self.cameras):
            cams.append(Camera(R=self.R[i], t=self.t[i],
                               model=self.model.copy(), name=c.name))
        return BAResult(cameras=cams, points=self.points, model=self.model.copy(),
                        reproj_rms=rms, cost0=cost0, cost1=cost, iterations=it,
                        seconds=secs, converged=converged)


def bundle_adjust(cameras, points, cam_idx, pt_idx, uv, model, cfg=None) -> BAResult:
    """Convenience wrapper around :class:`BundleAdjuster`."""
    ba = BundleAdjuster(cameras, points, cam_idx, pt_idx, uv, model, cfg)
    return ba.optimize()
