"""ArUco marker detection for metric scale and stronger image links.

Markers are optional.  When the user gives the physical side length of the
markers they used, the pipeline

* detects every marker in every image (subpixel corners),
* adds the four corners of each marker as extra keypoints, so the same
  corner in several images seeds a 3-D point in the reconstruction,
* links image pairs that share a marker even when SIFT alone failed, and
* converts the arbitrary reconstruction scale into metres from the known
  side length of the detected squares.

Images without markers keep the normal SIFT path.  The dictionary must match
the printed markers; ``DICT_4X4_50`` is the common default.
"""

from __future__ import annotations

from typing import Callable

import cv2
import numpy as np

from .features import FeatureSet

# dictionaries offered by the command line, the server and the browser
DICTS = (
    "DICT_4X4_50", "DICT_4X4_100", "DICT_4X4_250",
    "DICT_5X5_50", "DICT_5X5_100",
    "DICT_6X6_50", "DICT_6X6_100",
)


def available() -> bool:
    """True when this OpenCV build carries the ArUco module."""
    return hasattr(cv2, "aruco") and getattr(cv2.aruco, "getPredefinedDictionary", None) is not None


def marker_token(marker_id: int, corner: int) -> int:
    """Stable token for one physical marker corner."""
    return int(marker_id) * 4 + int(corner)


def split_token(token: int) -> tuple[int, int]:
    """Marker id and corner index of a token."""
    return int(token) // 4, int(token) % 4


def _dictionary(name: str):
    if not available():
        raise RuntimeError("this OpenCV build has no ArUco module (opencv-contrib-python)")
    key = str(name or "DICT_4X4_50").strip().upper()
    if key not in DICTS:
        raise ValueError(f"unknown ArUco dictionary {name!r}; use one of {', '.join(DICTS)}")
    return cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, key))


def _detector(name: str):
    dictionary = _dictionary(name)
    if hasattr(cv2.aruco, "ArucoDetector"):
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        params.cornerRefinementWinSize = 5
        params.cornerRefinementMaxIterations = 30
        params.cornerRefinementMinAccuracy = 0.01
        # users print small markers on large photographs
        params.minMarkerPerimeterRate = 0.01
        return cv2.aruco.ArucoDetector(dictionary, params)

    params = cv2.aruco.DetectorParameters_create()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    params.cornerRefinementWinSize = 5
    params.cornerRefinementMaxIterations = 30
    params.cornerRefinementMinAccuracy = 0.01
    params.minMarkerPerimeterRate = 0.01
    return dictionary, params


def detect_markers(images: list[np.ndarray], dictionary: str = "DICT_4X4_50",
                   verbose: Callable[[str], None] | None = None,
                   threads: int = 8) -> list[dict[int, np.ndarray]]:
    """Detect markers in every image; returns ``{marker id: 4x2 corners}``.

    Corner order is OpenCV's: top-left, top-right, bottom-right, bottom-left
    of the printed marker, so corner k is the same physical corner in every
    image that sees the marker.
    """
    log = verbose or (lambda s: None)
    made = _detector(dictionary)
    single = isinstance(made, tuple)

    def job(i):
        img = images[i]
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) if img.ndim == 3 else img
        try:
            if single:
                corners, ids, _ = cv2.aruco.detectMarkers(gray, made[0], parameters=made[1])
            else:
                corners, ids, _ = made.detectMarkers(gray)
        except cv2.error:
            return {}
        out: dict[int, np.ndarray] = {}
        if ids is None:
            return out
        for c, mid in zip(corners, np.asarray(ids).ravel()):
            pts = np.asarray(c, np.float32).reshape(4, 2)
            if np.all(np.isfinite(pts)):
                out[int(mid)] = pts
        return out

    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=max(1, int(threads))) as ex:
        dets = list(ex.map(job, range(len(images))))
    total = sum(len(d) for d in dets)
    used = sum(1 for d in dets if d)
    if total:
        log(f"  ArUco: {total} marker detections in {used}/{len(images)} images "
            f"({dictionary})")
    else:
        log(f"  ArUco: no {dictionary} markers found; normal matching continues")
    return dets


def add_to_features(feats: list[FeatureSet],
                    detections: list[dict[int, np.ndarray]]
                    ) -> list[dict[int, int]]:
    """Append marker corners to the feature sets.

    The descriptor array keeps only the SIFT rows, so descriptor matching is
    untouched.  The corner points come after them and are used by the track
    builder and the bundle adjustment.  Returns, per image, a map
    ``token = marker_id * 4 + corner -> keypoint index``.
    """
    maps: list[dict[int, int]] = []
    for f, det in zip(feats, detections):
        token_map: dict[int, int] = {}
        if det:
            base = len(f.xy)
            pts, sizes, angs, scores = [], [], [], []
            for mid in sorted(det):
                corners = det[mid]
                for k in range(4):
                    token_map[marker_token(mid, k)] = base + len(pts)
                    pts.append(corners[k])
                    sizes.append(8.0)
                    angs.append(0.0)
                    scores.append(0.0)
            f.xy = np.vstack([f.xy, np.asarray(pts, np.float32)]).astype(np.float32)
            f.size = np.concatenate([f.size, np.asarray(sizes, np.float32)])
            f.angle = np.concatenate([f.angle, np.asarray(angs, np.float32)])
            f.score = np.concatenate([f.score, np.asarray(scores, np.float32)])
        maps.append(token_map)
    return maps
