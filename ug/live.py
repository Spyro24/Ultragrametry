"""Live camera mode: a scan that grows while you move.

The browser sends about four frames per second.  Every frame is stored.  A
tracker follows the camera pose frame by frame with PnP against the latest
sparse model, and the point cloud grows from new matches.  In parallel, a
worker rebuilds the sparse model from a small set of keyframes (frames that
differ enough from the previous keyframe).  On stop, one final pass rebuilds
the scan from all captured frames (up to a memory cap).

Only sparse SfM runs here: a dense reconstruction would be far too slow for a
live view.  The result is a normal result folder, so the viewer, the downloads
and the report work unchanged.
"""

from __future__ import annotations

import os
import queue
import shutil
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
from scipy.spatial import cKDTree

from . import gpu as gpu_mod
from . import io_utils
from .camera import Camera
from .features import FeatureSet, detect_sift
from .matching import raw_matches
from .sfm import SfMConfig, _pnp, _triangulate_two_batch, reconstruct

# a keyframe starts when the view changes this much (mean grey difference)
_KEYFRAME_DIFF = 3.0


@dataclass
class _TrackRef:
    """One tracked frame: its features, the 3-D point of some features, pose."""

    feats: FeatureSet
    points: np.ndarray          # (N,3), NaN where the feature has no point
    cam: Camera


@dataclass
class _MapRef:
    """The last build's newest frame, used as the global tracking anchor."""

    feats: FeatureSet
    points: np.ndarray          # (N,3), NaN where the feature has no point
    cam: Camera


class LiveSession:
    """One camera scan: frames in, tracked poses and a growing model out."""

    def __init__(self, results_dir, work_width: int = 960, max_frames: int = 400,
                 min_frames: int = 3, max_keyframes: int = 8,
                 final_max: int = 120, track_features: int = 1000,
                 threads: int = 4, gpu: str = "auto",
                 verbose: Callable[[str], None] | None = None):
        self.results_dir = Path(results_dir)
        self.work_width = int(work_width)
        self.max_frames = int(max_frames)
        self.min_frames = int(min_frames)
        self.max_keyframes = int(max_keyframes)
        self.final_max = int(final_max)
        self.track_features = int(track_features)
        self.threads = max(1, int(threads))
        self.gpu = gpu
        self._log = verbose

        tag = time.strftime("live-%Y%m%d-%H%M%S")
        base = self.results_dir / tag
        n = 2
        while base.exists():
            base = self.results_dir / f"{tag}-{n}"
            n += 1
        self.base = base
        self.images_dir = base / "images"
        self.sparse_dir = base / "sparse"
        self.images_dir.mkdir(parents=True)
        self.sparse_dir.mkdir(parents=True)

        self.active = True
        self.frames = 0
        self.build = 0
        self.building = False
        self.registered = 0
        self.built_from = 0
        self.points = 0
        self.live_points = 0
        self.tracked = 0
        self.cloud = 0
        self.seconds = 0.0
        self.message = "waiting for frames"
        self.tracking = "waiting for the first model"
        self.error: str | None = None
        self.finalizing = False
        self.final_from = 0
        self.started = time.time()
        self._frame_size: tuple[int, int] | None = None

        self.keyframes: list[tuple[str, Path]] = []
        self._key_serial = 0
        self._built_serial = 0
        self._last_key_thumb: np.ndarray | None = None
        self.poses: dict[str, Camera] = {}
        self.maps: list[_MapRef] = []
        self._gen = 0              # coordinate-frame generation, grows per build
        self._prev_track: _TrackRef | None = None
        self._sfm_stats: dict = {}
        self._image_size = (0, 0)
        self._live_xy = np.zeros((0, 3), np.float32)
        self._live_rgb = np.zeros((0, 3), np.uint8)
        self._write_tick = 0

        self._lock = threading.RLock()
        self._write_lock = threading.Lock()
        self._dirty = threading.Event()
        self._stop = threading.Event()
        self._track_q: queue.Queue = queue.Queue(maxsize=512)
        self._thread = threading.Thread(target=self._loop, name="live-sfm", daemon=True)
        self._track_thread = threading.Thread(target=self._track_loop, name="live-track",
                                              daemon=True)
        self._thread.start()
        self._track_thread.start()

    # -- status ---------------------------------------------------------
    def status(self) -> dict:
        with self._lock:
            return {
                "active": bool(self.active),
                "session": self.base.name,
                "run": f"results/{self.base.name}",
                "frames": self._frame_count(),
                "keyframes": len(self.keyframes),
                "build": int(self.build),
                "built_from": int(self.built_from),
                "building": bool(self.building),
                "registered": int(self.registered),
                "tracked": int(self.tracked),
                "points": int(self.points),
                "live_points": int(self.live_points),
                "cloud": int(self.cloud),
                "seconds": round(float(self.seconds), 2),
                "message": self.message,
                "tracking": self.tracking,
                "error": self.error,
                "finalizing": bool(self.finalizing),
                "final_from": int(self.final_from),
            }

    def _frame_count(self) -> int:
        try:
            return sum(1 for _ in self.images_dir.glob("frame_*.jpg"))
        except OSError:
            return int(self.frames)

    # -- frames ---------------------------------------------------------
    def add_frame(self, data: bytes) -> dict:
        """Decode one JPEG, store it, maybe mark it as keyframe, queue tracking."""
        if not self.active:
            raise ValueError("this camera session is closed")
        arr = np.frombuffer(data, np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("the frame is not a readable image")
        h, w = img.shape[:2]
        if w <= 0 or h <= 0:
            raise ValueError("the frame is empty")
        if w > self.work_width:
            s = self.work_width / float(w)
            img = cv2.resize(img, (self.work_width, max(2, int(round(h * s)))),
                             interpolation=cv2.INTER_AREA)
        h, w = img.shape[:2]
        with self._lock:
            size = self._frame_size
        if size is not None and (w, h) != size:
            # one image size for all frames (a phone rotation must not stop a scan)
            img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
            h, w = size
        with self._lock:
            if self.frames >= self.max_frames:
                raise ValueError(f"the scan is full ({self.max_frames} frames)")
            self.frames += 1
            name = f"frame_{self.frames:05d}.jpg"
            target = self.images_dir / name
            self._frame_size = (w, h)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not ok:
            with self._lock:
                self.frames -= 1
            raise ValueError("cannot store the frame")
        part = target.with_name(target.name + ".part")
        try:
            part.write_bytes(buf.tobytes())
            os.replace(part, target)
        except OSError as exc:
            part.unlink(missing_ok=True)
            with self._lock:
                self.frames -= 1
            raise ValueError(f"cannot store the frame: {exc}")

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        thumb = cv2.resize(gray, (32, 24), interpolation=cv2.INTER_AREA).astype(np.float32)
        is_key = False
        with self._lock:
            last = self._last_key_thumb
            if last is None or float(np.mean(np.abs(thumb - last))) >= _KEYFRAME_DIFF:
                self._last_key_thumb = thumb
                self.keyframes.append((name, target))
                if len(self.keyframes) > self.max_keyframes:
                    self.keyframes = self.keyframes[-self.max_keyframes:]
                self._key_serial += 1
                is_key = True
        if is_key:
            self._dirty.set()
        try:
            self._track_q.put_nowait((name, target))
        except queue.Full:
            pass        # the model still gets every keyframe; tracking catches up
        return {"saved": True, **self.status()}

    # -- keyframe rebuilds ----------------------------------------------
    def _loop(self) -> None:
        while not self._stop.is_set():
            self._dirty.wait(timeout=0.5)
            if self._stop.is_set():
                break
            if not self._dirty.is_set():
                continue
            with self._lock:
                ready = (len(self.keyframes) >= self.min_frames and
                         (self.build == 0 or
                          self._key_serial - self._built_serial >= 4))
            if not ready:
                continue
            self._dirty.clear()
            self._build()

    def _build(self) -> None:
        self.building = True
        self.error = None
        self.message = "building the live model"
        with self._lock:
            start_serial = self._key_serial
            paths = [p for _, p in self.keyframes]
        try:
            if len(paths) < self.min_frames:
                return
            self._run_build(paths, final=False)
        except Exception as exc:  # noqa: BLE001 - the scan must keep running
            if self._stop.is_set():
                return
            with self._lock:
                self.error = f"{type(exc).__name__}: {exc}"
                self.message = f"no model yet: {exc}"
        finally:
            with self._lock:
                # keyframes that arrived during the build stay pending
                self._built_serial = start_serial
                if (self._key_serial - self._built_serial >= 4 or
                        (self.build == 0 and len(self.keyframes) >= self.min_frames and
                         start_serial < self._key_serial)):
                    self._dirty.set()
            self.building = False

    def _run_build(self, paths: list[Path], final: bool) -> None:
        t0 = time.time()
        images = []
        for p in paths:
            img = cv2.imread(str(p))
            if img is None:
                raise RuntimeError(f"cannot read {p.name}")
            images.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        cfg = SfMConfig(n_features=2500 if final else 2000,
                        min_pair_inliers=16, min_register_inliers=6,
                        threads=self.threads, gpu=self.gpu, use_cache=False,
                        ba_max_iters=10 if final else 8, verbose=self._log)
        res = reconstruct(images, [str(p) for p in paths], cfg)
        if len(res.points) < 50 or len(res.cameras) < 2:
            raise RuntimeError("not enough overlap between the frames yet")
        if (final and self.build > 0 and
                len(res.cameras) < max(2, int(round(self.registered * 0.5)))):
            raise RuntimeError("the final pass found fewer cameras than the live model")
        if not final and self._stop.is_set():
            if self.build == 0:
                shutil.rmtree(self.base, ignore_errors=True)
            if not self.finalizing:
                self.message = "stopped"
            return
        seconds = round(time.time() - t0, 2)
        names = [p.name for p in paths]
        cams = []
        for i in sorted(res.cameras):
            cam = res.cameras[i]
            cam.name = names[i] if i < len(names) else str(i)
            cams.append(cam)
        anchors = self._anchors_from(res, paths, cfg.n_features)
        with self._lock:
            self.seconds = seconds
            self._sfm_stats = dict(res.stats)
            self._image_size = (res.model.width, res.model.height)
            # a new build has its own coordinate frame: drop old tracked poses
            self._gen += 1
            self.poses = {cam.name: cam for cam in cams}
            self._live_xy = np.asarray(res.points, np.float32).copy()
            self._live_rgb = np.asarray(res.point_colors, np.uint8).copy()
            self.live_points = 0
            self.points = int(len(self._live_xy))
            self.built_from = len(paths)
            self.registered = len(res.cameras)
            self.tracked = len(self.poses)
            self.cloud += 1
            self.maps = anchors
            self._prev_track = None
            self.tracking = ("tracking" if anchors
                             else "waiting for the next model")
            self.build += 1
        self._write_all(final=final)
        if final:
            self.message = (f"final model: {self.registered} cameras from "
                            f"{len(paths)} frames")
        else:
            self.message = (f"{self.registered} cameras, {self.points} points "
                            f"from {len(paths)} keyframes")

    def _anchors_from(self, res, paths: list[Path],
                      n_features: int) -> list[_MapRef]:
        """Build tracking anchors from several cameras of a build.

        One anchor only covers the view around its own frame.  Four anchors,
        spread over the registered cameras, keep the tracker alive while the
        camera moves between rebuilds.  The newest anchor comes first.
        """
        try:
            idxs = sorted(res.cameras)
            if not idxs:
                return []
            count = min(4, len(idxs))
            pos = sorted(set(int(round(i)) for i in
                             np.linspace(0, len(idxs) - 1, count)))
            anchors: list[_MapRef] = []
            for j in reversed(pos):
                ai = idxs[j]
                img = cv2.imread(str(paths[ai]))
                if img is None:
                    continue
                feats = detect_sift(cv2.cvtColor(img, cv2.COLOR_BGR2RGB),
                                    n_features=n_features, name=paths[ai].name)
                if len(feats) < 60:
                    continue
                pts = np.full((len(feats), 3), np.nan, np.float32)
                tree = cKDTree(feats.xy)
                for pi, obs in res.observations.items():
                    xy = obs.get(ai)
                    if xy is None:
                        continue
                    dist, fi = tree.query(np.asarray(xy, np.float64))
                    if dist < 0.75:
                        pts[int(fi)] = res.points[pi]
                if np.isfinite(pts[:, 0]).sum() >= 30:
                    anchors.append(_MapRef(feats=feats, points=pts,
                                           cam=res.cameras[ai]))
            return anchors
        except Exception:  # noqa: BLE001 - tracking is optional, the build is not
            return []

    # -- camera tracking ------------------------------------------------
    def _track_loop(self) -> None:
        while not self._stop.is_set():
            try:
                name, path = self._track_q.get(timeout=0.2)
            except queue.Empty:
                continue
            if self._stop.is_set():
                break
            try:
                self._track_one(name, path)
            except Exception as exc:  # noqa: BLE001 - a bad frame must not stop the scan
                with self._lock:
                    self.tracking = f"tracking error: {exc}"

    def _track_one(self, name: str, path: Path) -> None:
        with self._lock:
            if name in self.poses:
                return          # a build already has a better pose for this frame
        waited = 0.0
        while not self.maps:
            if self._stop.is_set() or not self.active:
                return
            if waited > 60.0:
                return
            time.sleep(0.2)
            waited += 0.2
        with self._lock:
            refs, gen = list(self.maps), self._gen
        img = cv2.imread(str(path))
        if img is None:
            return
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        feats = detect_sift(rgb, n_features=self.track_features, name=name)
        if len(feats) < 50:
            return
        cam = None
        source = ""
        map_ref = None
        map_ia = map_ib = sel = None
        best = -1
        for ref in refs:
            model = ref.cam.model
            try:
                ia, ib, _ = raw_matches(feats, ref.feats, gpu=self.gpu)
            except Exception:  # noqa: BLE001
                continue
            if len(ia) < 8:
                continue
            ok = np.isfinite(ref.points[ib]).all(axis=1)
            idx = np.nonzero(ok)[0]
            if len(idx) < 8:
                continue
            pnp_cam, sub = _pnp(model, ref.points[ib[idx]], feats.xy[ia[idx]],
                                ransac_px=3.0, name=name)
            if pnp_cam is not None and len(sub) > best:
                best = len(sub)
                cam = pnp_cam
                sel = idx[sub]
                map_ref = ref
                map_ia, map_ib = ia, ib
        if cam is not None and best >= 8:
            source = "map"
        else:
            cam = None
        if cam is None:
            prev = self._prev_track
            if prev is not None:
                try:
                    ia, ib, _ = raw_matches(feats, prev.feats, gpu=self.gpu)
                except Exception:  # noqa: BLE001
                    ia = np.zeros(0, np.int64)
                ok = np.isfinite(prev.points[ib]).all(axis=1) if len(ia) else np.zeros(0, bool)
                idx = np.nonzero(ok)[0]
                if len(idx) >= 8:
                    cam, sub = _pnp(prev.cam.model, prev.points[ib[idx]],
                                    feats.xy[ia[idx]], ransac_px=3.5, name=name)
                    if cam is not None and len(sub) >= 6:
                        sel = idx[sub]
                        source = "chain"
                    else:
                        cam = None
        if cam is None:
            with self._lock:
                self.tracking = "tracking lost - move slower"
            return
        cam.name = name
        chain_pts = np.full((len(feats), 3), np.nan, np.float32)
        # carry every matched 3-D point, not only the PnP inliers: the next
        # frame needs as many anchors as it can get
        if source == "chain":
            okc = np.isfinite(prev.points[ib]).all(axis=1) if len(ib) else np.zeros(0, bool)
            if len(ib):
                chain_pts[ia[okc]] = prev.points[ib[okc]]
        okm = (np.isfinite(map_ref.points[map_ib]).all(axis=1)
               if map_ref is not None and len(map_ib) else np.zeros(0, bool))
        if map_ref is not None and len(map_ib):
            chain_pts[map_ia[okm]] = map_ref.points[map_ib[okm]]
        new_idx, X = (None, None)
        if map_ref is not None and len(map_ia):
            new_idx, X = self._add_points(
                map_ref, cam, feats, map_ia, map_ib,
                np.zeros(0, np.int64) if source == "chain" else sel, rgb, gen)
        if new_idx is not None and len(new_idx):
            chain_pts[new_idx] = X
        with self._lock:
            if self._gen != gen:
                return          # a rebuild replaced this frame's coordinate frame
            self._prev_track = _TrackRef(feats=feats, points=chain_pts, cam=cam)
        added = 0 if new_idx is None else len(new_idx)
        with self._lock:
            if self._gen != gen:
                return
            self.poses[name] = cam
            self.tracked = len(self.poses)
            self.tracking = "tracking" + (" (map)" if source == "map" else "")
            if added:
                self.points = len(self._live_xy)
                self.live_points += added
                self.cloud += 1
            self._write_tick += 1
            write = self._write_tick % 4 == 0
        if write:
            self._write_all()

    def _add_points(self, map_ref: _MapRef, cam: Camera, feats: FeatureSet,
                    ia: np.ndarray, ib: np.ndarray, sel: np.ndarray,
                    rgb: np.ndarray, gen: int):
        """Triangulate matched features that the map anchor had no point for.

        Returns the feature indices of the current frame and their 3-D points,
        so the tracking chain can use them as anchors on the next frame.
        """
        empty = (np.zeros(0, np.int64), None)
        if len(ia) == 0:
            return empty
        used = np.zeros(len(ia), bool)
        used[sel] = True
        ok = ~np.isfinite(map_ref.points[ib]).all(axis=1)
        free = np.nonzero(~used & ok)[0]
        if len(free) == 0:
            return empty
        free = free[:240]
        X, err, angle = _triangulate_two_batch(
            map_ref.cam, cam, map_ref.feats.xy[ib[free]], feats.xy[ia[free]],
            map_ref.cam.model)
        good = (np.isfinite(X).all(axis=1) & (err < 2.0) & (angle > 0.4))
        if not good.any():
            return empty
        X = X[good]
        idx = ia[free[good]]
        kp = feats.xy[idx]
        h, w = rgb.shape[:2]
        xs = np.clip(np.round(kp[:, 0]).astype(int), 0, w - 1)
        ys = np.clip(np.round(kp[:, 1]).astype(int), 0, h - 1)
        cols = rgb[ys, xs]
        with self._lock:
            if self._gen != gen:
                return empty
            self._live_xy = np.concatenate([self._live_xy, X.astype(np.float32)], axis=0)
            self._live_rgb = np.concatenate([self._live_rgb, cols.astype(np.uint8)], axis=0)
        return idx, X.astype(np.float32)

    # -- products -------------------------------------------------------
    def _write_all(self, final: bool = False) -> None:
        with self._write_lock:
            with self._lock:
                names = sorted(self.poses)
                cams = [{"index": i, "name": n, **self.poses[n].as_dict()}
                        for i, n in enumerate(names)]
                points = self._live_xy.copy()
                colors = self._live_rgb.copy()
                stats = dict(self._sfm_stats)
                size = self._image_size
                frames = self._frame_count()
                tracked = len(names)
                keyframes = len(self.keyframes)
                registered = self.registered
            tmp = self.sparse_dir / "cameras.json.tmp"
            io_utils.write_json(tmp, cams)
            os.replace(tmp, self.sparse_dir / "cameras.json")
            tmp = self.sparse_dir / "points.ply.tmp"
            io_utils.write_ply(tmp, points, colors=colors, comments=["live camera"])
            os.replace(tmp, self.sparse_dir / "points.ply")
            report = {
                "dataset": str(self.images_dir.resolve()),
                "images": frames,
                "image_size": [int(size[0]), int(size[1])],
                "quality": "live-final" if final else "live",
                "seconds": round(time.time() - self.started, 2),
                "build_seconds": round(float(self.seconds), 2),
                "sfm": stats,
                "keyframes": keyframes,
                "tracked": tracked,
                "points_live": int(self.live_points),
                "up_aligned": False,
                "gpu": gpu_mod.info(),
                "dense": {}, "orthophoto": {}, "depth_from_motion": {},
                "accuracy": {},
                "outputs": {"sparse_cloud": "sparse/points.ply",
                            "cameras": "sparse/cameras.json"},
            }
            if final:
                report["final"] = True
            tmp = self.base / "report.json.tmp"
            io_utils.write_json(tmp, report)
            os.replace(tmp, self.base / "report.json")

    # -- stop and final pass --------------------------------------------
    def stop(self) -> dict:
        if not self.active and not self.finalizing:
            return self.status()
        self.active = False
        self._stop.set()
        self._dirty.set()
        if self._thread.is_alive():
            self._thread.join(timeout=3.0)
        if self._track_thread.is_alive():
            self._track_thread.join(timeout=1.5)
        if self.build == 0 and not self._thread.is_alive():
            shutil.rmtree(self.base, ignore_errors=True)
            self.message = "stopped without a model"
            return self.status()
        if not self.finalizing:
            paths = sorted(self.images_dir.glob("frame_*.jpg"))
            if paths and self.frames >= 4 and self.frames > self.built_from:
                if len(paths) > self.final_max:
                    pick = np.linspace(0, len(paths) - 1, self.final_max)
                    paths = [paths[int(round(i))] for i in sorted(set(pick))]
                self.finalizing = True
                self.final_from = len(paths)
                self.message = f"final model from {len(paths)} frames is building"
                threading.Thread(target=self._final_pass, args=(paths,),
                                 name="live-final", daemon=True).start()
            else:
                self.message = "stopped"
        return self.status()

    def _final_pass(self, paths: list[Path]) -> None:
        try:
            self.error = None
            self._run_build(paths, final=True)
        except Exception as exc:  # noqa: BLE001
            with self._lock:
                self.error = f"{type(exc).__name__}: {exc}"
                self.message = "final pass failed; the live model stays"
                self.finalizing = False
            try:
                self._write_all()
            except Exception:  # noqa: BLE001
                pass
            return
        with self._lock:
            self.finalizing = False
            self.message = (f"final model: {self.registered} cameras from "
                            f"{len(paths)} frames")
