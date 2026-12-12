"""Camera models for analytical photogrammetry.

Conventions
-----------
* A camera projects a 3-D point ``X_w`` (world) with

      X_c = R @ X_w + t          (world -> camera rotation R, translation t)
      u   = fx * xd + cx,  v = fy * yd + cy
      xn  = X_c.x / X_c.z,  yn = X_c.y / X_c.z
      r2  = xn**2 + yn**2
      xd  = xn * (1 + k1 r2),  yd = yn * (1 + k1 r2)

  This is the pinhole model with a single radial (Brown-Conrady, k1)
  distortion term, i.e. the classical collinearity equations of
  analytical photogrammetry.
* Camera axes are OpenCV-like: x right, y down, z forward.
* The camera center is ``C = -R.T @ t``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np


# ----------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------

def _as_2d(points: np.ndarray) -> np.ndarray:
    a = np.asarray(points, dtype=np.float64)
    return a.reshape(-1, 2)


def principal_point(width: int, height: int) -> tuple[float, float]:
    """Pixel center of the image (the usual principal point guess)."""
    return (width - 1) * 0.5, (height - 1) * 0.5


def focal_guess(width: int, height: int) -> float:
    """Fallback focal length in pixels when no EXIF is available."""
    return 1.2 * float(max(width, height))


# ----------------------------------------------------------------------------
# Intrinsics
# ----------------------------------------------------------------------------

@dataclass
class CameraModel:
    """Pinhole intrinsics with one radial distortion coefficient."""

    f: float
    cx: float
    cy: float
    k1: float = 0.0
    width: int = 0
    height: int = 0

    # -- basic -------------------------------------------------------------
    def copy(self, **kw) -> "CameraModel":
        return replace(self, **kw)

    @property
    def K(self) -> np.ndarray:
        return np.array(
            [[self.f, 0.0, self.cx], [0.0, self.f, self.cy], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )

    def scaled(self, s: float) -> "CameraModel":
        return CameraModel(
            f=self.f * s,
            cx=(self.cx + 0.5) * s - 0.5,
            cy=(self.cy + 0.5) * s - 0.5,
            k1=self.k1,
            width=int(round(self.width * s)),
            height=int(round(self.height * s)),
        )

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"CameraModel(f={self.f:.2f}, cx={self.cx:.2f}, cy={self.cy:.2f}, "
            f"k1={self.k1:+.5f}, {self.width}x{self.height})"
        )

    # -- distortion --------------------------------------------------------
    def distort(self, xn, yn):
        r2 = xn * xn + yn * yn
        s = 1.0 + self.k1 * r2
        return xn * s, yn * s

    def undistort(self, xd, yd, iters: int = 12):
        """Invert the radial distortion with a fixed-point iteration."""
        xd = np.asarray(xd, dtype=np.float64)
        yd = np.asarray(yd, dtype=np.float64)
        if self.k1 == 0.0:
            return xd.copy(), yd.copy()
        xn, yn = xd.copy(), yd.copy()
        for _ in range(iters):
            r2 = xn * xn + yn * yn
            s = 1.0 + self.k1 * r2
            s = np.where(np.abs(s) < 1e-6, 1e-6, s)
            xn = xd / s
            yn = yd / s
        return xn, yn

    # -- projection --------------------------------------------------------
    def project(self, Xc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Project Nx3 camera points. Returns (uv Nx2, valid N)."""
        Xc = np.asarray(Xc, dtype=np.float64).reshape(-1, 3)
        z = Xc[:, 2]
        valid = z > 1e-9
        zz = np.where(valid, z, 1.0)
        xn = Xc[:, 0] / zz
        yn = Xc[:, 1] / zz
        xd, yd = self.distort(xn, yn)
        uv = np.stack([self.f * xd + self.cx, self.f * yd + self.cy], axis=1)
        return uv, valid

    def project_jac(self, Xc: np.ndarray):
        """Projection Jacobians used by bundle adjustment.

        Returns uv (N,2), duv/dXc (N,2,3), duv/dk1 (N,2), duv/df (N,2).
        Points behind the camera are returned with a zero Jacobian.
        """
        Xc = np.asarray(Xc, dtype=np.float64).reshape(-1, 3)
        x, y, z = Xc[:, 0], Xc[:, 1], Xc[:, 2]
        front = z > 1e-9
        zs = np.where(front, z, 1.0)
        xn = x / zs
        yn = y / zs
        r2 = xn * xn + yn * yn
        a = 1.0 + self.k1 * r2
        xd = xn * a
        yd = yn * a
        uv = np.stack([self.f * xd + self.cx, self.f * yd + self.cy], axis=1)

        n = Xc.shape[0]
        inv_z = 1.0 / zs
        # d(xn,yn)/d(x,y,z)
        M1 = np.zeros((n, 2, 3))
        M1[:, 0, 0] = inv_z
        M1[:, 1, 1] = inv_z
        M1[:, 0, 2] = -xn * inv_z
        M1[:, 1, 2] = -yn * inv_z
        # d(xd,yd)/d(xn,yn)
        M2 = np.zeros((n, 2, 2))
        M2[:, 0, 0] = a + 2.0 * self.k1 * xn * xn
        M2[:, 1, 0] = 2.0 * self.k1 * xn * yn
        M2[:, 0, 1] = 2.0 * self.k1 * xn * yn
        M2[:, 1, 1] = a + 2.0 * self.k1 * yn * yn
        J = self.f * (M2 @ M1)
        J[~front] = 0.0
        dk = np.stack([self.f * xn * r2, self.f * yn * r2], axis=1)
        dk[~front] = 0.0
        df = np.stack([xd, yd], axis=1)
        df[~front] = 0.0
        return uv, J, dk, df

    # -- pixel geometry ----------------------------------------------------
    def normalize(self, uv: np.ndarray) -> np.ndarray:
        """Pixel -> undistorted normalized image coordinates."""
        uv = _as_2d(uv)
        xd = (uv[:, 0] - self.cx) / self.f
        yd = (uv[:, 1] - self.cy) / self.f
        xn, yn = self.undistort(xd, yd)
        return np.stack([xn, yn], axis=1)

    def denormalize(self, xy: np.ndarray) -> np.ndarray:
        """Undistorted normalized coordinates -> pixel (distorted)."""
        xy = _as_2d(xy)
        xd, yd = self.distort(xy[:, 0], xy[:, 1])
        return np.stack([self.f * xd + self.cx, self.f * yd + self.cy], axis=1)

    def pixel_rays(self, uv: np.ndarray) -> np.ndarray:
        """Pixel centres -> unit direction vectors in the camera frame."""
        xy = self.normalize(uv)
        d = np.concatenate([xy, np.ones((xy.shape[0], 1))], axis=1)
        return d / np.linalg.norm(d, axis=1, keepdims=True)

    def ray_grid(self, width: int | None = None, height: int | None = None):
        """Unit ray directions for every pixel of the image (H, W, 3)."""
        w = int(width or self.width)
        h = int(height or self.height)
        jj, ii = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
        uv = np.stack([jj.ravel(), ii.ravel()], axis=1)
        return self.pixel_rays(uv).reshape(h, w, 3)


# ----------------------------------------------------------------------------
# Extrinsics
# ----------------------------------------------------------------------------

@dataclass
class Camera:
    """A posed camera: world -> camera transform plus intrinsics."""

    R: np.ndarray          # (3,3) world -> camera
    t: np.ndarray          # (3,)  world -> camera
    model: CameraModel
    name: str = ""

    def __post_init__(self) -> None:
        self.R = np.asarray(self.R, dtype=np.float64).reshape(3, 3)
        self.t = np.asarray(self.t, dtype=np.float64).reshape(3)

    # -- derived -----------------------------------------------------------
    @property
    def center(self) -> np.ndarray:
        return -self.R.T @ self.t

    @property
    def P(self) -> np.ndarray:
        """3x4 projection matrix (intrinsics included, distortion ignored)."""
        return self.model.K @ np.hstack([self.R, self.t.reshape(3, 1)])

    @property
    def view_dir(self) -> np.ndarray:
        """Optical axis in world coordinates (points into the scene)."""
        return self.R[2, :]

    def to_world(self, Xc: np.ndarray) -> np.ndarray:
        Xc = np.asarray(Xc, dtype=np.float64).reshape(-1, 3)
        return (Xc - self.t) @ self.R  # = R.T (Xc - t)

    def to_camera(self, Xw: np.ndarray) -> np.ndarray:
        Xw = np.asarray(Xw, dtype=np.float64).reshape(-1, 3)
        return Xw @ self.R.T + self.t

    def project(self, Xw: np.ndarray):
        return self.model.project(self.to_camera(Xw))

    def project_depth(self, Xw: np.ndarray):
        """Pixel coordinates and camera-frame depths for world points."""
        Xc = self.to_camera(Xw)
        uv, valid = self.model.project(Xc)
        return uv, Xc[:, 2], valid

    def pixel_dirs(self, uv: np.ndarray) -> np.ndarray:
        """World-space unit rays through pixels."""
        d_cam = self.model.pixel_rays(uv)
        return d_cam @ self.R

    def copy(self, **kw) -> "Camera":
        return replace(self, **kw)

    def as_dict(self) -> dict:
        return {
            "name": self.name,
            "R": self.R.tolist(),
            "t": self.t.tolist(),
            "center": self.center.tolist(),
            "f": self.model.f,
            "cx": self.model.cx,
            "cy": self.model.cy,
            "k1": self.model.k1,
            "width": self.model.width,
            "height": self.model.height,
        }

    @staticmethod
    def from_dict(d: dict) -> "Camera":
        return Camera(
            R=np.array(d["R"], dtype=np.float64),
            t=np.array(d["t"], dtype=np.float64),
            model=CameraModel(
                f=float(d["f"]),
                cx=float(d["cx"]),
                cy=float(d["cy"]),
                k1=float(d.get("k1", 0.0)),
                width=int(d.get("width", 0)),
                height=int(d.get("height", 0)),
            ),
            name=d.get("name", ""),
        )


# ----------------------------------------------------------------------------
# Stereo / rectification helpers
# ----------------------------------------------------------------------------

def relative_pose(cam_a: Camera, cam_b: Camera) -> tuple[np.ndarray, np.ndarray]:
    """Rotation and translation taking camera A coordinates into camera B."""
    R = cam_b.R @ cam_a.R.T
    t = cam_b.t - R @ cam_a.t
    return R, t


def look_at(
    center, target, up=(0.0, 0.0, 1.0), model: CameraModel | None = None, name: str = ""
) -> Camera:
    """Build a camera at ``center`` that looks at ``target`` (z forward, y down)."""
    C = np.asarray(center, dtype=np.float64)
    T = np.asarray(target, dtype=np.float64)
    fwd = T - C
    n = np.linalg.norm(fwd)
    if n < 1e-12:
        raise ValueError("look_at: center and target coincide")
    fwd /= n
    upv = np.asarray(up, dtype=np.float64)
    if abs(np.dot(fwd, upv)) > 0.999:
        upv = np.array([0.0, 1.0, 0.0])
    right = np.cross(fwd, upv)
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    R = np.stack([right, down, fwd], axis=0)
    t = -R @ C
    if model is None:
        model = CameraModel(f=1000.0, cx=0.0, cy=0.0)
    return Camera(R=R, t=t, model=model, name=name)


def rotation_to_quaternion(R: np.ndarray) -> np.ndarray:
    """Rotation matrix -> quaternion (w, x, y, z), stable branch method."""
    R = np.asarray(R, dtype=np.float64)
    tr = np.trace(R)
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z])
    return q / np.linalg.norm(q)
