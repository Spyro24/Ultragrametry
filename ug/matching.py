"""Feature matching, two-view verification and track building."""

from __future__ import annotations

import threading
from collections import defaultdict
from dataclasses import dataclass
from typing import Callable

import cv2
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

from . import gpu as gpu_mod
from .camera import CameraModel, Camera
from .features import FeatureSet
from .geo import triangulate_two


def _gpu_wanted(flag: str | bool | None) -> bool:
    if flag is None:
        return gpu_mod.mode() != "off"
    if isinstance(flag, str):
        return flag.lower() not in ("off", "0", "false", "no", "cpu")
    return bool(flag)


def _raw_matches_gpu(desc_a: np.ndarray, desc_b: np.ndarray, ratio: float,
                     mutual: bool):
    """Ratio-test matching on the GPU with the custom top-2 kernel."""
    idx1, idx2, d1, d2 = gpu_mod.desc_top2(desc_a, desc_b)
    # the kernel returns squared distances, so the ratio is squared too
    r2 = float(ratio) * float(ratio)
    keep = (idx1 >= 0) & (idx2 >= 0) & (d1 < r2 * d2)
    ia = np.nonzero(keep)[0].astype(np.int64)
    ib = idx1[keep].astype(np.int64)
    dist = np.sqrt(np.maximum(d1[keep], 0.0)).astype(np.float32)
    if not mutual:
        return ia, ib, dist
    idx1b, idx2b, d1b, d2b = gpu_mod.desc_top2(desc_b, desc_a)
    keep_b = (idx1b >= 0) & (idx2b >= 0) & (d1b < r2 * d2b)
    # backward best match per descriptor of b: index of b -> index of a
    back = np.full(desc_b.shape[0], -1, np.int64)
    back[np.nonzero(keep_b)[0]] = idx1b[keep_b]
    ok = back[ib] == ia
    return ia[ok], ib[ok], dist[ok]


# ----------------------------------------------------------------------------
# Raw descriptor matching
# ----------------------------------------------------------------------------

def raw_matches(fa: FeatureSet, fb: FeatureSet, ratio: float = 0.82,
                mutual: bool = True, gpu: str | bool | None = None
                ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Ratio-test (and optionally mutual) nearest neighbour matches.

    The custom CUDA kernel takes over when a device is available; the CPU
    path is the reference and owns the fallback.
    """
    if fa.desc.shape[0] == 0 or fb.desc.shape[0] == 0:
        return np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0, np.float32)
    if _gpu_wanted(gpu) and gpu_mod.load():
        try:
            return _raw_matches_gpu(
                np.ascontiguousarray(fa.desc, np.float32),
                np.ascontiguousarray(fb.desc, np.float32), ratio, mutual)
        except Exception:  # noqa: BLE001 - never lose the CPU path
            pass
    bf = cv2.BFMatcher(cv2.NORM_L2)
    ab = bf.knnMatch(fa.desc, fb.desc, k=2)
    keep_a, keep_b, dist = [], [], []
    for m in ab:
        if len(m) < 2:
            continue
        m0, m1 = m
        if m0.distance < ratio * m1.distance:
            keep_a.append(m0.queryIdx)
            keep_b.append(m0.trainIdx)
            dist.append(m0.distance)
    if not mutual:
        return (np.array(keep_a, np.int64), np.array(keep_b, np.int64),
                np.array(dist, np.float32))
    # reverse direction
    ba = bf.knnMatch(fb.desc, fa.desc, k=2)
    back = {}
    for m in ba:
        if len(m) < 2:
            continue
        m0, m1 = m
        if m0.distance < ratio * m1.distance:
            back[m0.queryIdx] = m0.trainIdx
    ia, ib, ds = [], [], []
    for a, b, d in zip(keep_a, keep_b, dist):
        if back.get(b, -1) == a:
            ia.append(a)
            ib.append(b)
            ds.append(d)
    return (np.array(ia, np.int64), np.array(ib, np.int64),
            np.array(ds, np.float32))


# ----------------------------------------------------------------------------
# Geometric verification
# ----------------------------------------------------------------------------

@dataclass
class PairMatch:
    i: int
    j: int
    idx_i: np.ndarray
    idx_j: np.ndarray
    n_raw: int
    n_inliers: int
    F: np.ndarray | None = None
    E: np.ndarray | None = None
    R: np.ndarray | None = None
    t: np.ndarray | None = None
    h_ratio: float = 0.0
    angle_deg: float = 0.0
    triangulated: float = 0.0
    score: float = 0.0
    weak: bool = False        # 8-19 inliers: registration only, no seed/tracks
    hint: bool = False        # the user marked this object region

    @property
    def inlier_ratio(self) -> float:
        return self.n_inliers / max(self.n_raw, 1)


def verify_pair(
    xy_i: np.ndarray,
    xy_j: np.ndarray,
    model: CameraModel,
    ransac_px: float = 2.5,
    min_inliers: int = 20,
    min_angle_deg: float = 0.35,
) -> dict:
    """Verify matches with F + E (MAGSAC) and return the essential pose."""
    out = {"mask": np.zeros(len(xy_i), bool), "F": None, "E": None,
           "R": None, "t": None, "h_ratio": 0.0, "angle_deg": 0.0,
           "triangulated": 0.0}
    if len(xy_i) < 8:
        return out
    n_i = model.normalize(xy_i)
    n_j = model.normalize(xy_j)
    thr = max(ransac_px, 1.0) / max(model.f, 1.0)

    mask_f = np.zeros(len(n_i), bool)
    try:
        F, mF = cv2.findFundamentalMat(n_i, n_j, cv2.USAC_MAGSAC, thr,
                                       0.9999, 10000)
        if F is not None and F.shape == (3, 3):
            out["F"] = F
            mask_f = mF.ravel().astype(bool)
    except cv2.error:
        pass

    mask_e = np.zeros(len(n_i), bool)
    try:
        E, mE = cv2.findEssentialMat(n_i, n_j, np.eye(3), method=cv2.USAC_MAGSAC,
                                     prob=0.9999, threshold=thr)
        if E is not None and E.shape == (3, 3):
            out["E"] = E
            mask_e = mE.ravel().astype(bool)
    except cv2.error:
        pass

    mask = np.zeros(len(n_i), bool)
    if out["E"] is not None and mask_e.sum() >= 8:
        try:
            n_in, R, tvec, mask_p = cv2.recoverPose(out["E"], n_i, n_j, np.eye(3),
                                                   mask=mask_e.astype(np.uint8).copy())
            if R is not None and n_in >= 8:
                out["R"], out["t"] = R, tvec.ravel()
                mask = mask_p.ravel().astype(bool)
        except cv2.error:
            pass
    if mask.sum() < min_inliers:
        mask = mask_f
    if mask.sum() < min_inliers:
        mask = mask_e
    if mask.sum() < min_inliers:
        return out

    # homography ratio (detect planar / low parallax configurations)
    try:
        H, mH = cv2.findHomography(n_i[mask], n_j[mask], cv2.USAC_MAGSAC, thr)
        if H is not None:
            out["h_ratio"] = float(mH.mean())
    except cv2.error:
        pass

    # parallax: triangulate the verified matches with the recovered pose
    if out["R"] is not None:
        P1 = np.hstack([np.eye(3), np.zeros((3, 1))])
        P2 = np.hstack([out["R"], out["t"].reshape(3, 1)])
        pts1 = n_i[mask].T
        pts2 = n_j[mask].T
        Xh = cv2.triangulatePoints(P1, P2, pts1, pts2)
        w = Xh[3]
        finite = np.abs(w) > 1e-9
        X = np.zeros((Xh.shape[1], 3))
        X[finite] = (Xh[:3, finite] / w[finite]).T
        C2 = -out["R"].T @ out["t"]
        # cheirality: the point must be in front of both cameras
        z1 = X[:, 2]
        z2 = X @ out["R"].T @ np.array([0.0, 0.0, 1.0]) + float(out["t"][2])
        # a valid point must be in front of both cameras; checking only the
        # first one let planar / wide-baseline matches pass with an angle
        # near 180 degrees and a wrong pose
        in_front = finite & (z1 > 1e-6) & (z2 > 1e-6)
        v1 = X[in_front]
        v2 = X[in_front] - C2[None, :]
        n1 = np.linalg.norm(v1, axis=1)
        n2 = np.linalg.norm(v2, axis=1)
        cosang = np.sum(v1 * v2, axis=1) / np.maximum(n1 * n2, 1e-12)
        ang = np.degrees(np.arccos(np.clip(cosang, -1, 1)))
        # keep only the original inliers whose triangle is sane
        sel = np.nonzero(mask)[0][in_front]
        good = ang > min_angle_deg
        newmask = np.zeros(len(n_i), bool)
        newmask[sel[good]] = True
        out["mask"] = newmask
        out["angle_deg"] = float(np.median(ang[good])) if good.any() else 0.0
        out["triangulated"] = float(np.mean(ang > min_angle_deg)) if len(ang) else 0.0
        if good.sum() < min_inliers:
            out["mask"] = np.zeros(len(n_i), bool)
        return out
    out["mask"] = mask
    return out


def guided_matches(
    fa: FeatureSet, fb: FeatureSet, F: np.ndarray | None, E: np.ndarray | None,
    model: CameraModel, existing: tuple[np.ndarray, np.ndarray] | None = None,
    epi_px: float = 3.0, ratio: float = 0.95, ncc_min: float = 0.45,
    gray_a: np.ndarray | None = None, gray_b: np.ndarray | None = None,
    gpu: str | bool | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Second matching pass guided by the epipolar geometry.

    A loose ratio test produces candidates, the epipolar distance gates
    them, one-to-one uniqueness is enforced by descriptor distance, and a
    small normalised cross-correlation check removes residual outliers.
    This recovers many matches that the strict ratio test discards.
    """
    if len(fa) == 0 or len(fb) == 0 or (E is None and F is None):
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    ia, ib, dist = raw_matches(fa, fb, ratio=ratio, mutual=False, gpu=gpu)
    if len(ia) < 1:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    n_i = model.normalize(fa.xy[ia])
    n_j = model.normalize(fb.xy[ib])
    if E is not None:
        M = E
    else:
        M = F
    p1 = np.hstack([n_i, np.ones((len(n_i), 1))])
    l = p1 @ M.T
    num = np.abs(np.sum(np.hstack([n_j, np.ones((len(n_j), 1))]) * l, axis=1))
    den = np.sqrt(np.maximum(l[:, 0] ** 2 + l[:, 1] ** 2, 1e-12))
    epi_px_dist = num / den * model.f
    keep = epi_px_dist < epi_px
    if not keep.any():
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    ia, ib, dist = ia[keep], ib[keep], dist[keep]

    # photometric verification with 9x9 patches
    if gray_a is not None and gray_b is not None:
        nac = _patch_ncc(gray_a, gray_b, fa.xy[ia], fb.xy[ib])
        ok = nac > ncc_min
        ia, ib, dist = ia[ok], ib[ok], dist[ok]

    # enforce one-to-one by increasing descriptor distance
    order = np.lexsort((dist, ia))
    ia, ib, dist = ia[order], ib[order], dist[order]
    _, first = np.unique(ia, return_index=True)
    ia, ib, dist = ia[first], ib[first], dist[first]
    order = np.lexsort((dist, ib))
    ia, ib, dist = ia[order], ib[order], dist[order]
    _, first = np.unique(ib, return_index=True)
    ia, ib = ia[first], ib[first]

    if existing is not None and len(existing[0]):
        # drop pairs that already exist
        have = set(zip(existing[0].tolist(), existing[1].tolist()))
        keep = np.array([(int(a), int(b)) not in have for a, b in zip(ia, ib)], bool)
        ia, ib = ia[keep], ib[keep]
    return ia, ib


def _patch_ncc(ga, gb, xa, xb, r: int = 4) -> np.ndarray:
    ha, wa = ga.shape
    hb, wb = gb.shape
    off = np.arange(-r, r + 1)
    xa = np.asarray(xa, np.float32).reshape(-1, 2)
    xb = np.asarray(xb, np.float32).reshape(-1, 2)
    xi = np.clip(np.round(xa[:, 0]).astype(np.int32)[:, None, None] + off[None, None, :], 0, wa - 1)
    yi = np.clip(np.round(xa[:, 1]).astype(np.int32)[:, None, None] + off[None, :, None], 0, ha - 1)
    xj = np.clip(np.round(xb[:, 0]).astype(np.int32)[:, None, None] + off[None, None, :], 0, wb - 1)
    yj = np.clip(np.round(xb[:, 1]).astype(np.int32)[:, None, None] + off[None, :, None], 0, hb - 1)
    pa = ga[yi, xi].astype(np.float32)
    pb = gb[yj, xj].astype(np.float32)
    pa -= pa.mean(axis=(1, 2), keepdims=True)
    pb -= pb.mean(axis=(1, 2), keepdims=True)
    den = np.sqrt(np.sum(pa * pa, axis=(1, 2)) * np.sum(pb * pb, axis=(1, 2)))
    out = np.where(den > 1e-9, np.sum(pa * pb, axis=(1, 2)) / np.maximum(den, 1e-9), 0.0)
    return out


# ----------------------------------------------------------------------------
# All pairs
# ----------------------------------------------------------------------------

@dataclass
class MatchConfig:
    ratio: float = 0.82
    ransac_px: float = 2.5
    min_inliers: int = 20
    weak_min_inliers: int = 8
    min_angle_deg: float = 0.35
    max_pairs: int | None = None
    threads: int = 8
    guided: bool = True
    guided_epi_px: float = 3.0
    gpu: str = "auto"          # auto | on | off for the descriptor kernel
    progress: Callable[[float], None] | None = None   # pairs done, 0..1


def select_pairs(feats: list[FeatureSet], window: int = 4, top_k: int = 10,
                 min_per_image: int = 3) -> list[tuple[int, int]]:
    """Candidate pairs for large sets: nearby frames plus visually similar views.

    All pairs grow as n^2, which dominates real photo sets (200 images mean
    19,900 matches). Frames close in file order always match; a global
    descriptor (centred mean rootSIFT) adds the most similar far views, so a
    capture loop or an unordered set still connects.
    """
    n = len(feats)
    pairs: set[tuple[int, int]] = set()
    for i in range(n):
        for j in range(i + 1, min(n, i + window + 1)):
            pairs.add((i, j))
    sim = None
    if top_k > 0 and n > 2:
        D = np.zeros((n, 128), np.float32)
        for k, f in enumerate(feats):
            if f.desc.shape[0]:
                D[k] = f.desc.mean(axis=0)
        D -= D.mean(axis=0, keepdims=True)
        D /= np.maximum(np.linalg.norm(D, axis=1, keepdims=True), 1e-9)
        sim = D @ D.T
        np.fill_diagonal(sim, -np.inf)
        for i in range(n):
            for j in np.argsort(-sim[i])[:top_k]:
                a, b = (i, int(j)) if i < j else (int(j), i)
                pairs.add((a, b))
    if min_per_image > 0 and sim is not None:
        deg = np.zeros(n, np.int64)
        for a, b in pairs:
            deg[a] += 1
            deg[b] += 1
        for i in np.nonzero(deg < min_per_image)[0]:
            for j in np.argsort(-sim[i]):
                a, b = (i, int(j)) if i < j else (int(j), i)
                if (a, b) not in pairs:
                    pairs.add((a, b))
                    deg[a] += 1
                    deg[b] += 1
                    if deg[i] >= min_per_image:
                        break
    return sorted(pairs)


def match_pairs(
    feats: list[FeatureSet],
    model: CameraModel,
    cfg: MatchConfig | None = None,
    pairs: list[tuple[int, int]] | None = None,
    verbose: Callable[[str], None] | None = None,
    gray_images: list[np.ndarray] | None = None,
) -> list[PairMatch]:
    """Match and verify all image pairs (matched in parallel threads)."""
    from concurrent.futures import ThreadPoolExecutor

    cfg = cfg or MatchConfig()
    log = verbose or (lambda s: None)
    n = len(feats)
    if pairs is None:
        pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
        if cfg.max_pairs and len(pairs) > cfg.max_pairs:
            rng = np.random.default_rng(0)
            sel = rng.choice(len(pairs), cfg.max_pairs, replace=False)
            pairs = [pairs[k] for k in sorted(sel)]

    def one(pair):
        try:
            return _one_pair(pair)
        finally:
            if cfg.progress is not None:
                with _done_lock:
                    _done[0] += 1
                    k = _done[0]
                cfg.progress(k / max(len(pairs), 1))

    def _one_pair(pair):
        i, j = pair
        a, b = feats[i], feats[j]
        ia, ib, _ = raw_matches(a, b, ratio=cfg.ratio, gpu=cfg.gpu)
        if len(ia) < 8:
            return None
        # 8-19 inlier pairs stay available as weak links: they can pose an
        # image once a neighbour is solved, but they do not seed the model
        info = verify_pair(a.xy[ia], b.xy[ib], model, ransac_px=cfg.ransac_px,
                           min_inliers=cfg.weak_min_inliers,
                           min_angle_deg=min(cfg.min_angle_deg, 0.3))
        m = info["mask"]
        n_inl = int(np.asarray(m).sum())
        if n_inl < cfg.weak_min_inliers:
            return None
        weak = n_inl < cfg.min_inliers
        # guided second pass with the epipolar geometry (strong pairs only:
        # a weak pair has too little support to expand safely)
        if cfg.guided and not weak:
            ga = gray_images[i] if gray_images is not None else None
            gb = gray_images[j] if gray_images is not None else None
            gia, gib = guided_matches(a, b, info["F"], info["E"], model,
                                      existing=(ia[m], ib[m]),
                                      epi_px=cfg.guided_epi_px, ratio=0.95,
                                      gray_a=ga, gray_b=gb, gpu=cfg.gpu)
            if len(gia):
                ia = np.concatenate([ia[m], gia])
                ib = np.concatenate([ib[m], gib])
                m = np.ones(len(ia), bool)
                n_inl = len(ia)
                info["mask"] = m
        pm = PairMatch(
            i=i, j=j, idx_i=ia[m], idx_j=ib[m], n_raw=int(len(ia)),
            n_inliers=int(n_inl), F=info["F"], E=info["E"],
            R=info["R"], t=info["t"], h_ratio=info["h_ratio"],
            angle_deg=info["angle_deg"],
            triangulated=info["triangulated"], weak=weak,
        )
        pm.score = float(pm.n_inliers * min(1.0, pm.angle_deg / 4.0))
        if weak:
            pm.score *= 0.25
        return pm

    with ThreadPoolExecutor(max_workers=cfg.threads) as ex:
        _done = [0]
        _done_lock = threading.Lock()
        results = list(ex.map(one, pairs))
    out = [r for r in results if r is not None]
    out.sort(key=lambda p: (p.i, p.j))
    if log:
        tot = sum(p.n_inliers for p in out)
        n_weak = sum(1 for p in out if p.weak)
        log(f"matched {len(out) - n_weak}/{len(pairs)} pairs strongly, "
            f"{n_weak} weakly, {tot} verified correspondences")
        for p in out[:5]:
            log(f"  pair {p.i}-{p.j}: {p.n_inliers}/{p.n_raw} inliers, "
                f"parallax {p.angle_deg:.1f} deg")
    return out


# ----------------------------------------------------------------------------
# Tracks
# ----------------------------------------------------------------------------

@dataclass
class Tracks:
    obs_img: np.ndarray     # (O,)
    obs_feat: np.ndarray    # (O,)
    obs_xy: np.ndarray      # (O,2)
    ptr: np.ndarray         # (T+1,)

    def __len__(self) -> int:
        return len(self.ptr) - 1

    @property
    def n_obs(self) -> int:
        return len(self.obs_img)

    def track(self, t: int):
        a, b = self.ptr[t], self.ptr[t + 1]
        return self.obs_img[a:b], self.obs_feat[a:b], self.obs_xy[a:b]

    def lengths(self) -> np.ndarray:
        return np.diff(self.ptr)


def build_tracks(feats: list[FeatureSet], matches: list[PairMatch],
                 min_len: int = 2, verbose: Callable[[str], None] | None = None) -> Tracks:
    """Union verified matches into tracks with a clique consistency test."""
    log = verbose or (lambda s: None)
    sizes = np.array([len(f) for f in feats], dtype=np.int64)
    offsets = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)
    total = int(offsets[-1])
    if total == 0:
        return Tracks(np.zeros(0, np.int32), np.zeros(0, np.int32),
                      np.zeros((0, 2), np.float32), np.zeros(1, np.int64))

    ea, eb, keys = [], [], set()
    for m in matches:
        a = offsets[m.i] + m.idx_i
        b = offsets[m.j] + m.idx_j
        ea.append(a)
        eb.append(b)
        lo = np.minimum(a, b) * total + np.maximum(a, b)
        keys.update(lo.tolist())
    if not ea:
        return Tracks(np.zeros(0, np.int32), np.zeros(0, np.int32),
                      np.zeros((0, 2), np.float32), np.zeros(1, np.int64))
    ea = np.concatenate(ea)
    eb = np.concatenate(eb)
    graph = sp.coo_matrix((np.ones(len(ea), np.float32), (ea, eb)), shape=(total, total))
    _, labels = connected_components(graph, directed=False)

    order = np.argsort(labels, kind="stable")
    sorted_labels = labels[order]
    boundaries = np.flatnonzero(np.diff(sorted_labels)) + 1
    starts = np.concatenate([[0], boundaries])
    ends = np.concatenate([boundaries, [len(order)]])
    comp_labels = sorted_labels[starts]
    keep_comps = (ends - starts) >= min_len

    obs_img, obs_feat, obs_xy, ptr = [], [], [], [0]
    n_dropped_dup = n_dropped_clique = 0
    for k in np.nonzero(keep_comps)[0]:
        nodes = order[starts[k]:ends[k]]
        imgs = np.searchsorted(offsets[1:], nodes, side="right")
        if len(np.unique(imgs)) != len(imgs):
            n_dropped_dup += 1
            continue
        if len(nodes) >= 3:
            # a track is kept when at least half of its observation pairs are
            # independent verified matches (not a single-linkage chain)
            total_pairs = len(nodes) * (len(nodes) - 1) // 2
            matched = 0
            for a_i in range(len(nodes)):
                na = int(nodes[a_i])
                for b_i in range(a_i + 1, len(nodes)):
                    nb = int(nodes[b_i])
                    key = min(na, nb) * total + max(na, nb)
                    if key in keys:
                        matched += 1
            if matched < max(1, int(np.ceil(0.5 * total_pairs))):
                n_dropped_clique += 1
                continue
        feats_idx = nodes - offsets[imgs]
        xy = np.stack([feats[im].xy[fi] for im, fi in zip(imgs, feats_idx)], axis=0)
        obs_img.extend(imgs.tolist())
        obs_feat.extend(feats_idx.tolist())
        obs_xy.extend(xy.tolist())
        ptr.append(len(obs_img))
    out = Tracks(np.array(obs_img, np.int32), np.array(obs_feat, np.int32),
                 np.array(obs_xy, np.float32).reshape(-1, 2),
                 np.array(ptr, np.int64))
    log(f"tracks: {len(out)} ({out.n_obs} observations), "
        f"dropped {n_dropped_dup} duplicate-image, {n_dropped_clique} inconsistent")
    if len(out):
        lens = out.lengths()
        log(f"  track length: mean {lens.mean():.2f}, max {lens.max()}, "
            f">=4 views: {int((lens >= 4).sum())}")
    return out


def add_marker_pairs(pairs: list[PairMatch], feats: list[FeatureSet],
                     token_maps: list[dict[int, int]], model: CameraModel,
                     ransac_px: float = 3.0, min_inliers: int = 6,
                     min_angle_deg: float = 0.35,
                     verbose: Callable[[str], None] | None = None) -> list[PairMatch]:
    """Add ArUco corners to the matches and connect marker-only image pairs.

    ``token_maps[i]`` maps ``marker_id * 4 + corner`` to a keypoint index in
    image ``i`` (see :func:`ug.aruco.add_to_features`).  A pair that SIFT
    already matched gets the extra correspondences; a pair without a SIFT
    match is verified from its shared markers alone (at least two shared
    markers, because a pose needs eight points).
    """
    log = verbose or (lambda s: None)
    obs: dict[int, dict[int, int]] = defaultdict(dict)
    for i, m in enumerate(token_maps):
        for token, kp in m.items():
            obs[token][i] = kp
    pair_rows: dict[tuple[int, int], list[tuple[int, int]]] = defaultdict(list)
    for token, imgs in obs.items():
        ks = sorted(imgs)
        for a in range(len(ks)):
            for b in range(a + 1, len(ks)):
                pair_rows[(ks[a], ks[b])].append((imgs[ks[a]], imgs[ks[b]]))
    by_pair = {(p.i, p.j): p for p in pairs}
    n_extra = n_new = 0
    for (i, j), rows in sorted(pair_rows.items()):
        ia = np.array([r[0] for r in rows], np.int64)
        ib = np.array([r[1] for r in rows], np.int64)
        pm = by_pair.get((i, j))
        if pm is not None:
            have = set(zip(pm.idx_i.tolist(), pm.idx_j.tolist()))
            keep = [k for k, (a, b) in enumerate(zip(ia, ib))
                    if (int(a), int(b)) not in have]
            if keep:
                pm.idx_i = np.concatenate([pm.idx_i, ia[keep]])
                pm.idx_j = np.concatenate([pm.idx_j, ib[keep]])
                pm.n_raw = int(len(pm.idx_i))
                pm.n_inliers = int(len(pm.idx_i))
                n_extra += len(keep)
            continue
        if len(ia) < 8:
            continue
        info = verify_pair(feats[i].xy[ia], feats[j].xy[ib], model,
                           ransac_px=ransac_px, min_inliers=min_inliers,
                           min_angle_deg=min_angle_deg)
        m = info["mask"]
        if info["R"] is None or int(m.sum()) < min_inliers:
            continue
        pm = PairMatch(i=i, j=j, idx_i=ia[m], idx_j=ib[m], n_raw=int(len(ia)),
                       n_inliers=int(m.sum()), F=info["F"], E=info["E"],
                       R=info["R"], t=info["t"], h_ratio=info["h_ratio"],
                       angle_deg=info["angle_deg"],
                       triangulated=info["triangulated"])
        pm.score = float(pm.n_inliers * min(1.0, pm.angle_deg / 4.0))
        pairs.append(pm)
        by_pair[(i, j)] = pm
        n_new += 1
    if n_extra or n_new:
        log(f"  ArUco: +{n_extra} corner matches on verified pairs, "
            f"{n_new} marker-only pairs")
    return pairs


def track_view_pairs(tracks: Tracks, img_a: int, img_b: int):
    """Observations of tracks that are visible in exactly two given images."""
    out = []
    for t in range(len(tracks)):
        imgs, feats, xy = tracks.track(t)
        ia = np.nonzero(imgs == img_a)[0]
        ib = np.nonzero(imgs == img_b)[0]
        if len(ia) == 1 and len(ib) == 1:
            out.append((t, int(ib[0]), int(ia[0])))
    return out
