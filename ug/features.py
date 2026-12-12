"""SIFT feature extraction with rootSIFT descriptors."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import cv2
import numpy as np

from . import memory as memory_mod


@dataclass
class FeatureSet:
    xy: np.ndarray          # (N,2) float32 pixel coordinates
    size: np.ndarray        # (N,)   float32 keypoint scale
    angle: np.ndarray       # (N,)   float32 orientation
    score: np.ndarray       # (N,)   float32
    desc: np.ndarray        # (N,128) float32, L2-normalised
    name: str = ""

    def __len__(self) -> int:
        return int(len(self.xy))

    def subset(self, idx: np.ndarray) -> "FeatureSet":
        return FeatureSet(self.xy[idx], self.size[idx], self.angle[idx],
                          self.score[idx], self.desc[idx], self.name)


def _root_sift(desc: np.ndarray) -> np.ndarray:
    d = np.maximum(desc.astype(np.float32), 0.0)
    s = d.sum(axis=1, keepdims=True)
    s[s <= 0] = 1.0
    d = np.sqrt(d / s)
    n = np.linalg.norm(d, axis=1, keepdims=True)
    n[n <= 0] = 1.0
    return (d / n).astype(np.float32)


def detect_sift(
    rgb: np.ndarray,
    n_features: int = 8000,
    contrast: float = 0.004,
    edge: float = 12.0,
    sigma: float = 1.6,
    margin: int = 6,
    root_sift: bool = True,
    name: str = "",
    min_distance: float = 2.0,
) -> FeatureSet:
    """Detect and describe SIFT features in an RGB uint8 image.

    ``min_distance`` suppresses near-duplicate keypoints at a similar scale.
    This keeps feature identities stable between image pairs, which is what
    allows multi-view tracks to grow past two views.
    """
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    if gray.dtype != np.uint8:
        gray = np.clip(gray, 0, 255).astype(np.uint8)
    sift = cv2.SIFT_create(nfeatures=n_features, contrastThreshold=contrast,
                           edgeThreshold=edge, sigma=sigma)
    kps, desc = sift.detectAndCompute(gray, None)
    if desc is None or len(kps) == 0:
        return FeatureSet(
            np.zeros((0, 2), np.float32), np.zeros(0, np.float32),
            np.zeros(0, np.float32), np.zeros(0, np.float32),
            np.zeros((0, 128), np.float32), name)
    h, w = gray.shape
    xy = np.array([k.pt for k in kps], dtype=np.float32)
    size = np.array([k.size for k in kps], dtype=np.float32)
    ang = np.array([k.angle for k in kps], dtype=np.float32)
    score = np.array([k.response for k in kps], dtype=np.float32)
    keep = ((xy[:, 0] >= margin) & (xy[:, 0] < w - margin) &
            (xy[:, 1] >= margin) & (xy[:, 1] < h - margin))
    xy, size, ang, score, desc = xy[keep], size[keep], ang[keep], score[keep], desc[keep]
    if root_sift:
        desc = _root_sift(desc)
    else:
        desc = desc.astype(np.float32)
    # deterministic order (strongest first) and near-duplicate suppression
    order = np.argsort(-score, kind="stable")
    xy, size, ang, score, desc = xy[order], size[order], ang[order], score[order], desc[order]
    if min_distance > 0 and len(xy) > 1:
        from scipy.spatial import cKDTree
        tree = cKDTree(xy)
        suppressed = np.zeros(len(xy), bool)
        log_size = np.log2(np.maximum(size, 1e-3))
        for i in range(len(xy)):
            if suppressed[i]:
                continue
            for j in tree.query_ball_point(xy[i], r=min_distance):
                if j != i and not suppressed[j] and abs(log_size[j] - log_size[i]) < 0.75:
                    suppressed[j] = True
        xy, size, ang, score, desc = (xy[~suppressed], size[~suppressed],
                                      ang[~suppressed], score[~suppressed],
                                      desc[~suppressed])
    return FeatureSet(xy, size, ang, score, desc, name)


def extract_all(
    images: list[np.ndarray],
    names: list[str],
    n_features: int = 8000,
    verbose: Callable[[str], None] | None = None,
    threads: int = 8,
) -> list[FeatureSet]:
    """Extract features for all images, in parallel threads (OpenCV releases the GIL)."""
    from concurrent.futures import ThreadPoolExecutor

    log = verbose or (lambda s: None)
    requested = max(1, int(threads))
    biggest = max((int(im.shape[0]) * int(im.shape[1]) for im in images), default=1)
    # SIFT on a 7 MP photo peaks at about 1.7 GB; measure the biggest image
    per_image = int(260 * biggest + 64 * 1024**2)
    workers = memory_mod.limit_workers(requested, per_image)
    if workers < requested:
        log(f"  memory guard: {workers} of {requested} feature threads "
            f"(one image needs about {per_image / 1024**3:.1f} GB)")

    def job(i):
        f = detect_sift(images[i], n_features=n_features, name=names[i])
        log(f"features {names[i]}: {len(f)} keypoints")
        return f

    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(job, range(len(images))))


# ----------------------------------------------------------------------------
# Cache
# ----------------------------------------------------------------------------

def save_features(path, feats: list[FeatureSet]) -> None:
    arrays = {}
    for i, f in enumerate(feats):
        arrays[f"xy{i}"] = f.xy
        arrays[f"size{i}"] = f.size
        arrays[f"angle{i}"] = f.angle
        arrays[f"score{i}"] = f.score
        arrays[f"desc{i}"] = f.desc
    np.savez_compressed(path, n=len(feats), **arrays)


def load_features(path, names: list[str]) -> list[FeatureSet]:
    z = np.load(path)
    n = int(z["n"])
    out = []
    for i in range(n):
        out.append(FeatureSet(z[f"xy{i}"], z[f"size{i}"], z[f"angle{i}"],
                              z[f"score{i}"], z[f"desc{i}"],
                              names[i] if i < len(names) else f"img{i}"))
    return out
