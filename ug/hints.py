"""User object hints for the batch reconstruction.

Before a run the user can draw a box around the same object in two or more
photos.  The hint says "this region is one physical object", so the software
gets extra correspondences that do not depend on the file order or on a
global image descriptor.  Small objects get extra SIFT features detected on
an upscaled crop, then the region features are matched and verified with the
same fundamental/essential matrix test as normal pairs.

The file on disk is ``hints.json`` next to the ``images`` folder::

    {"version": 1,
     "objects": [{"name": "front door",
                  "regions": [{"image": "view_01.jpg",
                               "x": 0.31, "y": 0.40, "w": 0.12, "h": 0.18}]}]}

Boxes use fractions of the image size, so they survive a change of the
working resolution.  The module has no dependency on the SfM code; the SfM
stage calls :func:`prepare`, :func:`grow_features` and :func:`enhance_pairs`.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
from scipy.spatial import cKDTree

from .features import FeatureSet, detect_sift
from .matching import PairMatch, raw_matches, verify_pair

MAX_OBJECTS = 32
MAX_REGIONS = 200
MAX_REGIONS_TOTAL = 160     # feature crops per run, across all objects
MAX_REGION_PAIRS = 600      # region match attempts per run
MIN_BOX = 0.004


# ---------------------------------------------------------------------------
# File format
# ---------------------------------------------------------------------------

def _basename(name) -> str:
    return str(name or "").replace("\\", "/").split("/")[-1]


def path_for(images_dir) -> Path:
    """The hints file of an image folder.

    A dataset folder keeps ``hints.json`` next to its ``images`` folder, so
    the browser and the pipeline use the same file.  A plain photo folder
    keeps it inside the folder.
    """
    base = Path(images_dir)
    return (base.parent if base.name == "images" else base) / "hints.json"


def _finite(v, fallback=None):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return fallback
    return f if math.isfinite(f) else fallback


def clean(objects, image_names=None) -> list[dict]:
    """Validate hints and merge objects with the same name.

    ``image_names`` limits the regions to files that exist in the image set.
    Boxes are clamped to the image, and a box that is too small is dropped.
    """
    allowed = {_basename(n) for n in image_names} if image_names is not None else None
    merged: dict[str, dict] = {}
    order: list[str] = []
    for obj in objects or []:
        if not isinstance(obj, dict):
            continue
        name = " ".join(str(obj.get("name") or "").split())[:40]
        if not name:
            continue
        key = name.casefold()
        if key not in merged:
            if len(merged) >= MAX_OBJECTS:
                break
            merged[key] = {"name": name, "regions": []}
            order.append(key)
        entry = merged[key]
        by_image = {_basename(r.get("image")): r for r in entry["regions"]
                    if isinstance(r, dict)}
        for r in obj.get("regions") or []:
            if not isinstance(r, dict):
                continue
            image = _basename(r.get("image"))
            if not image or (allowed is not None and image not in allowed):
                continue
            x = _finite(r.get("x"))
            y = _finite(r.get("y"))
            w = _finite(r.get("w"))
            h = _finite(r.get("h"))
            if None in (x, y, w, h):
                continue
            x = min(max(x, 0.0), 1.0)
            y = min(max(y, 0.0), 1.0)
            w = min(max(w, 0.0), 1.0 - x)
            h = min(max(h, 0.0), 1.0 - y)
            if w < MIN_BOX or h < MIN_BOX:
                continue
            box = {"image": image, "x": round(x, 6), "y": round(y, 6),
                   "w": round(w, 6), "h": round(h, 6)}
            by_image[image] = box
        entry["regions"] = [by_image[k] for k in sorted(by_image)]
        if len(entry["regions"]) > MAX_REGIONS:
            entry["regions"] = entry["regions"][:MAX_REGIONS]
    return [merged[k] for k in order if merged[k]["regions"]]


def load(path) -> list[dict]:
    """Read and validate a hints file.  Returns [] for a missing file."""
    p = Path(path)
    if not p.is_file():
        return []
    data = json.loads(p.read_text(encoding="utf-8"))
    objects = data.get("objects") if isinstance(data, dict) else data
    return clean(objects)


def save(path, objects, image_names=None) -> list[dict]:
    """Write a validated hints file atomically and return what was saved."""
    objects = clean(objects, image_names)
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps({"version": 1, "objects": objects}, indent=2) + "\n",
                   encoding="utf-8")
    os.replace(tmp, p)
    return objects


def summary(objects) -> dict:
    regions = sum(len(o.get("regions") or []) for o in objects or [])
    images = {_basename(r.get("image")) for o in objects or []
              for r in o.get("regions") or []}
    return {"objects": len(objects or []), "regions": regions,
            "images": len(images)}


# ---------------------------------------------------------------------------
# Prepare boxes in pixel coordinates
# ---------------------------------------------------------------------------

def prepare(objects, names, sizes, log: Callable[[str], None] | None = None
            ) -> list[dict]:
    """Match hinted image names to the loaded images and make pixel boxes.

    ``names`` are the loaded paths or names, ``sizes`` is ``[(w, h), ...]``.
    Objects that are marked in fewer than two loaded images are skipped.
    """
    objects = clean(objects, names)
    by_name: dict[str, list[int]] = {}
    for i, n in enumerate(names):
        by_name.setdefault(_basename(n), []).append(i)
    out = []
    for obj in objects or []:
        boxes = {}
        for r in obj.get("regions") or []:
            ids = by_name.get(_basename(r.get("image"))) or []
            if len(ids) != 1:
                if len(ids) > 1 and log is not None:
                    log(f"  object hint {obj['name']!r}: the image name "
                        f"{_basename(r.get('image'))!r} is not unique; region skipped")
                continue
            i = ids[0]
            w, h = sizes[i]
            x0 = int(round(float(r["x"]) * w))
            y0 = int(round(float(r["y"]) * h))
            x1 = int(round((float(r["x"]) + float(r["w"])) * w))
            y1 = int(round((float(r["y"]) + float(r["h"])) * h))
            x0, x1 = max(0, x0), min(w, x1)
            y0, y1 = max(0, y0), min(h, y1)
            if x1 - x0 < 8 or y1 - y0 < 8:
                continue
            boxes[i] = (x0, y0, x1, y1)
        if len(boxes) >= 2:
            out.append({"name": str(obj.get("name") or "object"), "boxes": boxes})
        elif log is not None:
            log(f"  object hint {obj.get('name')!r}: {len(boxes)} of the marked "
                f"images are in this run; needs at least two, skipped")
    return out


# ---------------------------------------------------------------------------
# Extra features inside the boxes
# ---------------------------------------------------------------------------

def _inside(f: FeatureSet, box) -> np.ndarray:
    x0, y0, x1, y1 = box
    xy = f.xy
    return np.nonzero((xy[:, 0] >= x0) & (xy[:, 0] < x1) &
                      (xy[:, 1] >= y0) & (xy[:, 1] < y1))[0]


def grow_features(feats: list[FeatureSet], images: list[np.ndarray],
                  objects: list[dict], log: Callable[[str], None] | None = None,
                  max_total: int = 30000) -> tuple[list[FeatureSet], int]:
    """Detect extra SIFT features on upscaled crops of the marked boxes.

    The extra points are appended, so the normal feature indices stay valid.
    Points closer than 2 px to an existing keypoint are dropped to keep the
    tracks clean.
    """
    feats = list(feats)
    added_total = 0
    regions = 0
    for obj in objects:
        if regions >= MAX_REGIONS_TOTAL:
            break
        for i, box in obj["boxes"].items():
            if regions >= MAX_REGIONS_TOTAL:
                break
            img = images[i]
            h, w = img.shape[:2]
            x0, y0, x1, y1 = box
            bw, bh = x1 - x0, y1 - y0
            margin = int(round(max(bw, bh) * 0.04)) + 4
            cx0, cy0 = max(0, x0 - margin), max(0, y0 - margin)
            cx1, cy1 = min(w, x1 + margin), min(h, y1 + margin)
            crop = img[cy0:cy1, cx0:cx1]
            if crop.size == 0:
                continue
            scale = min(4.0, max(1.0, 720.0 / max(crop.shape[0], crop.shape[1])))
            if scale > 1.05:
                crop = cv2.resize(crop, (int(round(crop.shape[1] * scale)),
                                         int(round(crop.shape[0] * scale))),
                                  interpolation=cv2.INTER_CUBIC)
            sub = detect_sift(crop, n_features=3500, contrast=0.0025, edge=10.0,
                              min_distance=1.2, name=f"{obj['name']} crop {i}")
            if len(sub) == 0:
                continue
            xy = sub.xy.astype(np.float64) / scale + np.array([cx0, cy0])
            sizes = sub.size.astype(np.float64) / scale
            keep = ((xy[:, 0] >= x0 + 1) & (xy[:, 0] < x1 - 1) &
                    (xy[:, 1] >= y0 + 1) & (xy[:, 1] < y1 - 1))
            if not keep.any():
                continue
            xy = xy[keep]
            sizes = sizes[keep]
            angles = sub.angle[keep]
            scores = sub.score[keep]
            desc = sub.desc[keep]
            f = feats[i]
            if len(f.xy):
                dist, _ = cKDTree(np.asarray(f.xy, np.float64)).query(xy, k=1)
                ok = dist > 2.0
                xy, sizes, angles, scores, desc = (xy[ok], sizes[ok], angles[ok],
                                                   scores[ok], desc[ok])
            if len(xy) == 0:
                continue
            room = max(0, int(max_total) - len(f.xy))
            if room <= 0:
                continue
            if len(xy) > room:
                xy, sizes, angles, scores, desc = (xy[:room], sizes[:room],
                                                   angles[:room], scores[:room],
                                                   desc[:room])
            feats[i] = FeatureSet(
                np.vstack([f.xy, xy.astype(np.float32)]),
                np.concatenate([f.size, sizes.astype(np.float32)]),
                np.concatenate([f.angle, angles.astype(np.float32)]),
                np.concatenate([f.score, scores.astype(np.float32)]),
                np.vstack([f.desc, desc.astype(np.float32)]),
                f.name,
            )
            added_total += len(xy)
            regions += 1
    if log is not None and (added_total or regions):
        log(f"  object hints: +{added_total} features in {regions} marked regions")
        if regions >= MAX_REGIONS_TOTAL:
            log(f"  object hints: stopped after {MAX_REGIONS_TOTAL} regions")
    return feats, added_total


# ---------------------------------------------------------------------------
# Region matching and pair enhancement
# ---------------------------------------------------------------------------

def _region_indices(f: FeatureSet, box, cap: int = 3000) -> np.ndarray:
    idx = _inside(f, box)
    if len(idx) > cap:
        # strongest first, so a large box keeps the reliable corners
        order = np.argsort(-f.score[idx], kind="stable")
        idx = idx[order[:cap]]
    return idx


def _sampson_ok(F, model, xy_i, xy_j, px: float = 4.0) -> np.ndarray:
    """Which new correspondences agree with an existing pair's F matrix."""
    if F is None or len(xy_i) == 0:
        return np.zeros(len(xy_i), bool)
    a = model.normalize(np.asarray(xy_i, np.float64))
    b = model.normalize(np.asarray(xy_j, np.float64))
    ha = np.hstack([a, np.ones((len(a), 1))])
    hb = np.hstack([b, np.ones((len(b), 1))])
    fa = ha @ np.asarray(F, np.float64).T
    fb = hb @ np.asarray(F, np.float64)
    num = np.abs(np.sum(hb * fa, axis=1))
    den = np.sqrt(fa[:, 0] ** 2 + fa[:, 1] ** 2 +
                  fb[:, 0] ** 2 + fb[:, 1] ** 2)
    err = num / np.maximum(den, 1e-12)
    thr = max(float(px), 1.0) / max(float(getattr(model, "f", 1.0)), 1.0)
    return err < thr


def enhance_pairs(pairs: list[PairMatch], feats: list[FeatureSet],
                  model, objects: list[dict], cfg,
                  log: Callable[[str], None] | None = None
                  ) -> tuple[list[PairMatch], dict]:
    """Match the marked regions and add or strengthen image pairs.

    A region pair is kept only when the essential-matrix test accepts it.
    Existing pairs get only new correspondences that agree with the pair's
    own F matrix.  A pair that normal matching missed is added only when it
    has enough inliers and is not a planar / low-parallax view.
    """
    pairs = list(pairs)
    by_key = {(min(p.i, p.j), max(p.i, p.j)): p for p in pairs}
    stats = {"region_matches": 0, "new_matches": 0, "pairs_added": 0,
             "pairs_extended": 0, "objects_matched": 0, "weak_pairs": 0}
    gpu = getattr(cfg, "gpu", "auto")
    ransac_px = max(3.0, float(getattr(cfg, "ransac_px", 2.5)))
    min_angle = max(0.15, min(float(getattr(cfg, "min_parallax_deg", 0.6)), 0.3))
    matched_objects = 0
    budget = MAX_REGION_PAIRS
    for obj in objects:
        if budget <= 0:
            break
        boxes = obj["boxes"]
        imgs = sorted(boxes)
        obj_matches = 0
        for a_i in range(len(imgs)):
            if budget <= 0:
                break
            for b_i in range(a_i + 1, len(imgs)):
                if budget <= 0:
                    break
                budget -= 1
                i, j = imgs[a_i], imgs[b_i]
                ia = _region_indices(feats[i], boxes[i])
                ib = _region_indices(feats[j], boxes[j])
                if len(ia) < 8 or len(ib) < 8:
                    continue
                sub_i, sub_j = feats[i].subset(ia), feats[j].subset(ib)
                ma, mb, _ = raw_matches(sub_i, sub_j, ratio=0.90, mutual=True,
                                        gpu=gpu)
                if len(ma) < 8:
                    continue
                info = verify_pair(sub_i.xy[ma], sub_j.xy[mb], model,
                                   ransac_px=ransac_px, min_inliers=8,
                                   min_angle_deg=min_angle)
                mask = info["mask"]
                n_ok = int(np.asarray(mask).sum())
                if info["R"] is None or n_ok < 8:
                    continue
                ga = ia[ma[np.asarray(mask, bool)]]
                gb = ib[mb[np.asarray(mask, bool)]]
                stats["region_matches"] += int(n_ok)
                obj_matches += int(n_ok)
                key = (min(i, j), max(i, j))
                pm = by_key.get(key)
                if pm is not None:
                    agree = _sampson_ok(pm.F, model, feats[i].xy[ga],
                                       feats[j].xy[gb])
                    ga, gb = ga[agree], gb[agree]
                    have = set(zip(pm.idx_i.tolist(), pm.idx_j.tolist()))
                    keep = [(int(a), int(b)) for a, b in zip(ga, gb)
                            if (int(a), int(b)) not in have]
                    if keep:
                        na = np.array([k[0] for k in keep], np.int64)
                        nb = np.array([k[1] for k in keep], np.int64)
                        pm.idx_i = np.concatenate([pm.idx_i, na])
                        pm.idx_j = np.concatenate([pm.idx_j, nb])
                        pm.n_raw += len(keep)
                        pm.n_inliers += len(keep)
                        pm.hint = True
                        # The extra matches can turn a weak link strong.
                        pm.weak = not (pm.n_inliers >= 20
                                       and pm.h_ratio <= 0.55
                                       and pm.angle_deg >= 1.0)
                        pm.score = pm.n_inliers * min(1.0, pm.angle_deg / 4.0)
                        stats["new_matches"] += len(keep)
                        stats["pairs_extended"] += 1
                    continue
                if n_ok < 8 or info["angle_deg"] < 0.3:
                    continue
                weak = not (n_ok >= 20 and info["h_ratio"] <= 0.55
                            and info["angle_deg"] >= 1.0)
                if weak and info["h_ratio"] > 0.85:
                    continue
                pm = PairMatch(
                    i=i, j=j, idx_i=np.asarray(ga, np.int64),
                    idx_j=np.asarray(gb, np.int64), n_raw=int(len(ma)),
                    n_inliers=int(n_ok), F=info["F"], E=info["E"],
                    R=info["R"], t=info["t"], h_ratio=info["h_ratio"],
                    angle_deg=info["angle_deg"],
                    triangulated=info["triangulated"], weak=weak, hint=True,
                )
                pairs.append(pm)
                by_key[key] = pm
                stats["pairs_added"] += 1
                if weak:
                    stats["weak_pairs"] += 1
                stats["new_matches"] += int(n_ok)
        if obj_matches:
            matched_objects += 1
            if log is not None:
                log(f"  object hint {obj['name']!r}: {obj_matches} verified "
                    f"matches across {len(imgs)} images")
    stats["objects_matched"] = matched_objects
    if log is not None and objects:
        log(f"  object hints: {stats['region_matches']} region matches, "
            f"+{stats['pairs_added']} pairs ({stats['weak_pairs']} weak), "
            f"{stats['pairs_extended']} pairs extended, "
            f"{stats['new_matches']} new correspondences")
        if budget <= 0:
            log(f"  object hints: stopped after {MAX_REGION_PAIRS} region pairs")
    return pairs, stats
