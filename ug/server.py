"""Self-contained web application for Ultragrametry.

The HTTP layer uses only the Python standard library; the browser client is
plain HTML, CSS, JavaScript and WebGL served from ``web/``.  Run it with::

    python3 -m ug serve --port 8765

then open http://127.0.0.1:8765 in a browser.
"""

from __future__ import annotations

import json
import mimetypes
import queue
import re
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

import numpy as np

from . import hints as hints_mod, io_utils

# ---------------------------------------------------------------------------
# Binary PLY reader (xyz + rgb), used by the point-cloud endpoint
# ---------------------------------------------------------------------------

_PLY_TYPES = {"float": "<f4", "double": "<f8", "uchar": "u1", "char": "i1",
              "uint": "<u4", "int": "<i4", "short": "<i2", "ushort": "<u2"}


def read_ply_colored(path) -> tuple[np.ndarray, np.ndarray]:
    data = Path(path).read_bytes()
    end = data.find(b"end_header")
    if end < 0:
        raise IOError("not a PLY file")
    header = data[:end].decode("ascii", "replace").splitlines()
    body = data[data.find(b"\n", end) + 1:]
    fmt, n, props, element = "", 0, [], ""
    for line in header:
        t = line.split()
        if not t:
            continue
        if t[0] == "format":
            fmt = t[1]
        elif t[0] == "element":
            element = t[1]
            if element == "vertex":
                n = int(t[2])
        elif t[0] == "property" and element == "vertex":
            props.append((t[-1], t[1]))
    if fmt != "binary_little_endian":
        pts = io_utils.read_ply_points(path)
        return pts.astype(np.float32), np.full((len(pts), 3), 190, np.uint8)
    dtype = np.dtype([(name, np.dtype(_PLY_TYPES[typ])) for name, typ in props])
    rec = np.frombuffer(body, count=n, dtype=dtype)
    xyz = np.stack([rec["x"], rec["y"], rec["z"]], axis=1).astype(np.float32)
    if {"red", "green", "blue"} <= set(rec.dtype.names):
        rgb = np.stack([rec["red"], rec["green"], rec["blue"]], axis=1).astype(np.uint8)
    else:
        rgb = np.full((n, 3), 190, np.uint8)
    return xyz, rgb


_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}
_MAX_UPLOAD = 256 * 1024 * 1024


class _Cancelled(BaseException):
    """Raised from the progress callback to stop a running reconstruction.

    It derives from BaseException, so the ``except Exception`` guards inside
    the pipeline do not swallow it.
    """


def _safe_component(raw: str, fallback: str = "upload") -> str:
    """One file or folder name without path separators or odd characters."""
    text = unquote(str(raw or "")).replace("\\", "/").split("/")[-1]
    text = re.sub(r"\s+", "-", text)
    text = re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("._- ")
    return text[:80] or fallback


# ---------------------------------------------------------------------------
# Application state
# ---------------------------------------------------------------------------

class App:
    def __init__(self, root: Path):
        self.root = Path(root).resolve()
        self.web = self.root / "web"
        self.datasets_dir = self.root / "datasets"
        self.results_dir = self.root / "results"
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.subscribers: list[queue.Queue] = []
        self.state = {"running": False, "stage": "idle", "message": "ready",
                      "fraction": 0.0, "run": None, "started": None, "error": None,
                      "stages": {}}
        self.mesh_state = {"busy": False, "stage": "idle", "message": "",
                           "fraction": 0.0, "run": None, "stats": None, "error": None}
        self.history: list[dict] = []
        self.live = None
        self.live_lock = threading.Lock()

    # -- events ---------------------------------------------------------
    def emit(self, event: dict) -> None:
        with self.lock:
            self.history = (self.history + [event])[-300:]
            subs = list(self.subscribers)
        for q in subs:
            try:
                q.put_nowait(event)
            except queue.Full:
                pass

    def subscribe(self) -> queue.Queue:
        q: queue.Queue = queue.Queue(maxsize=600)
        with self.lock:
            self.subscribers.append(q)
        return q

    def unsubscribe(self, q) -> None:
        with self.lock:
            if q in self.subscribers:
                self.subscribers.remove(q)

    # -- discovery ------------------------------------------------------
    def list_datasets(self) -> list[dict]:
        out = []
        if self.datasets_dir.is_dir():
            for d in sorted(self.datasets_dir.iterdir()):
                img = d / "images"
                if not img.is_dir():
                    continue
                files = io_utils.list_images(img)
                if not files:
                    continue
                hint_count = 0
                hint_file = hints_mod.path_for(img)
                if hint_file.is_file():
                    try:
                        hint_count = len(hints_mod.load(hint_file))
                    except Exception:
                        hint_count = 0
                out.append({"id": f"datasets/{d.name}/images", "name": d.name,
                            "images": len(files), "gt": (d / "gt").is_dir(),
                            "hints": hint_count})
        return out

    def list_runs(self) -> list[dict]:
        runs = []
        if self.results_dir.is_dir():
            for r in sorted(self.results_dir.iterdir()):
                rep = r / "report.json"
                if not rep.is_file():
                    continue
                try:
                    data = json.loads(rep.read_text(encoding="utf-8"))
                except Exception:
                    data = {}
                sfm = data.get("sfm") or {}
                runs.append({
                    "id": f"results/{r.name}", "name": r.name,
                    "images": data.get("images"),
                    "registered": sfm.get("registered"),
                    "points": sfm.get("points"),
                    "dense": (data.get("dense") or {}).get("points"),
                    "seconds": data.get("seconds"),
                    "quality": data.get("quality"),
                    "dataset": data.get("dataset"),
                })
        return runs

    # -- job control ----------------------------------------------------
    def start_job(self, images_dir: Path, out_dir: Path, quality: str, threads: int,
                  options: dict | None = None) -> bool:
        with self.lock:
            if self.state["running"] or self.mesh_state.get("busy"):
                return False
            self.state = {"running": True, "stage": "start", "message": "starting",
                          "fraction": 0.0, "started": time.time(), "error": None,
                          "run": str(out_dir.relative_to(self.root))}
            self.stop_event.clear()
        self.emit({"type": "state", **self.state})

        def work():
            from .pipeline import PipelineConfig, run
            try:
                def cb(stage: str, message: str, fraction: float = 0.0) -> None:
                    if self.stop_event.is_set():
                        raise _Cancelled()
                    overall = float(fraction or 0.0)
                    stages = _stage_map(overall)
                    self.state.update(stage=stage, message=message,
                                      fraction=overall, stages=stages)
                    self.emit({"type": "progress", "stage": stage, "message": message,
                               "fraction": overall, "stages": stages})
                cfg = PipelineConfig(quality=quality, threads=threads, **(options or {}))
                report = run(images_dir, out_dir, cfg, progress_cb=cb)
                self.state.update(running=False, stage="done", fraction=1.0,
                                  stages=_stage_map(1.0),
                                  message=f"finished in {report['seconds']:.0f} s")
                self.emit({"type": "done", "run": str(out_dir.relative_to(self.root)),
                           "report": report})
            except _Cancelled:
                self.state.update(running=False, stage="stopped",
                                  message="stopped by user")
                self.emit({"type": "stopped", "stage": "stopped",
                           "message": "stopped by user",
                           "run": str(out_dir.relative_to(self.root))})
            except Exception as exc:
                tb = traceback.format_exc()
                self.state.update(running=False, stage="error", message=str(exc),
                                  error=tb[-4000:])
                self.emit({"type": "error", "message": str(exc), "trace": tb[-4000:]})

        threading.Thread(target=work, daemon=True).start()
        return True

    def request_stop(self) -> bool:
        """Ask the running job to stop at its next progress step."""
        with self.lock:
            if not self.state.get("running"):
                return False
            self.stop_event.set()
            self.state.update(message="stopping …")
        self.emit({"type": "state", **self.state})
        return True

    # -- mesh build -----------------------------------------------------
    def start_mesh(self, run: str, mode: str, detail: str, smooth: int,
                   keep_largest: bool) -> bool:
        """Build, clean and save a mesh for one result in the background."""
        with self.lock:
            if self.mesh_state.get("busy") or self.state.get("running"):
                return False
            self.mesh_state = {"busy": True, "stage": "mesh", "message": "starting",
                               "fraction": 0.0, "run": run, "stats": None,
                               "error": None}
        self.emit({"type": "mesh", **self.mesh_state})

        def work():
            from . import mesh as meshmod
            try:
                def cb(stage: str, message: str, fraction: float = 0.0) -> None:
                    self.mesh_state.update(stage=stage, message=message,
                                           fraction=float(fraction or 0.0))
                    self.emit({"type": "mesh", **self.mesh_state})
                stats = meshmod.build(self.root / run, mode=mode, detail=detail,
                                      smooth=smooth, keep_largest=keep_largest,
                                      progress=cb)
                self.mesh_state.update(busy=False, stage="done", fraction=1.0,
                                       message=f"mesh ready in {stats['seconds']:.0f} s",
                                       stats=stats)
                self.emit({"type": "mesh", **self.mesh_state})
            except Exception as exc:
                tb = traceback.format_exc()
                self.mesh_state.update(busy=False, stage="error",
                                       message=f"{type(exc).__name__}: {exc}",
                                       error=tb[-3000:])
                self.emit({"type": "mesh", **self.mesh_state})

        threading.Thread(target=work, daemon=True).start()
        return True

    # -- helpers --------------------------------------------------------
    def resolve(self, rel: str) -> Path | None:
        """Resolve a client path inside the project root, or None."""
        try:
            p = (self.root / unquote(rel)).resolve()
        except Exception:
            return None
        try:
            p.relative_to(self.root)
        except ValueError:
            return None
        return p


# ---------------------------------------------------------------------------
# HTTP handler
# ---------------------------------------------------------------------------

class Handler(BaseHTTPRequestHandler):
    app: App = None
    server_version = "Ultragrametry/1.0"

    def log_message(self, fmt, *args):  # keep the console quiet
        pass

    # -- responses ------------------------------------------------------
    def _send(self, code: int, body: bytes, ctype: str, extra: dict | None = None) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def json(self, obj, code: int = 200) -> None:
        self._send(code, json.dumps(obj, default=_json_default).encode("utf-8"),
                   "application/json; charset=utf-8")

    def error(self, code: int, message: str) -> None:
        self.json({"error": message}, code)

    # -- GET ------------------------------------------------------------
    def do_GET(self):
        url = urlparse(self.path)
        path, qs = url.path, parse_qs(url.query)
        try:
            if path == "/api/state":
                return self.json(self.app.state)
            if path == "/api/datasets":
                return self.json({"datasets": self.app.list_datasets(),
                                  "runs": self.app.list_runs()})
            if path == "/api/events":
                return self.events()
            if path == "/api/cloud":
                return self.cloud(qs)
            if path == "/api/cameras":
                return self.cameras(qs)
            if path == "/api/runinfo":
                return self.runinfo(qs)
            if path == "/api/hints":
                return self.get_hints(qs)
            if path == "/api/live/status":
                return self.live_status()
            if path == "/api/meshinfo":
                return self.mesh_info(qs)
            if path == "/api/meshview":
                return self.mesh_view(qs)
            if path.startswith("/files/"):
                return self.file(path[len("/files/"):])
            return self.static(path)
        except BrokenPipeError:
            pass
        except Exception as exc:
            self.error(500, f"{type(exc).__name__}: {exc}")

    def static(self, path: str) -> None:
        rel = "index.html" if path in ("", "/") else unquote(path.lstrip("/"))
        p = (self.app.web / rel).resolve()
        if not str(p).startswith(str(self.app.web)) or not p.is_file():
            return self.error(404, "not found")
        self._send(200, p.read_bytes(), mimetypes.guess_type(str(p))[0]
                   or "application/octet-stream")

    def file(self, rel: str) -> None:
        p = self.app.resolve(rel)
        if p is None or not p.is_file():
            return self.error(404, "not found")
        ctype = mimetypes.guess_type(str(p))[0] or "application/octet-stream"
        self._send(200, p.read_bytes(), ctype)

    def cloud(self, qs) -> None:
        run = (qs.get("run") or [""])[0]
        kind = (qs.get("kind") or ["dense"])[0]
        try:
            max_points = int((qs.get("max") or ["450000"])[0])
        except ValueError:
            max_points = 450000
        base = self.app.resolve(run)
        if base is None:
            return self.error(400, "bad run")
        name = "cloud.ply" if kind != "sparse" else "../sparse/points.ply"
        path = (base / ("dense" if kind != "sparse" else "sparse") /
                ("cloud.ply" if kind != "sparse" else "points.ply"))
        if not path.is_file():
            return self.json({"points": 0, "note": f"{path.name} not found"})
        pts, rgb = read_ply_colored(path)
        if len(pts) == 0:
            return self.json({"points": 0})
        if len(pts) > max_points:
            step = int(np.ceil(len(pts) / max_points))
            pts, rgb = pts[::step], rgb[::step]
        payload = (np.int32(len(pts)).tobytes()
                   + np.ascontiguousarray(pts, dtype="<f4").tobytes()
                   + np.ascontiguousarray(rgb, dtype="u1").tobytes())
        self._send(200, payload, "application/octet-stream")

    def runinfo(self, qs) -> None:
        """Input images and downloadable products of one result."""
        run = (qs.get("run") or [""])[0]
        base = self.app.resolve(run)
        if base is None:
            return self.error(400, "bad run")
        report = {}
        rep_path = base / "report.json"
        if rep_path.is_file():
            try:
                report = json.loads(rep_path.read_text(encoding="utf-8"))
            except Exception:
                report = {}

        images = []
        dataset = Path(str(report.get("dataset") or "").strip() or "/nonexistent")
        if not dataset.is_dir():
            dataset = self.app.datasets_dir / base.name / "images"
        if dataset.is_dir():
            for f in io_utils.list_images(dataset):
                try:
                    rel = f.resolve().relative_to(self.app.root).as_posix()
                except ValueError:
                    continue
                images.append({"name": f.name, "url": "/files/" + rel})

        named = [("sparse_cloud", "Sparse cloud (PLY)", "sparse/points.ply"),
                 ("dense_cloud", "Dense cloud (PLY)", "dense/cloud.ply"),
                 ("mesh", "Mesh (PLY)", "dense/mesh.ply"),
                 ("orthophoto", "Orthophoto (PNG)", "ortho/orthophoto.png"),
                 ("dsm", "DSM (GeoTIFF)", "ortho/dsm.tif"),
                 ("hillshade", "Hillshade (PNG)", "ortho/hillshade.png")]
        named += [("", label, path) for path, label in (
            ("dense/mesh.obj", "Mesh (OBJ)"),
            ("ortho/dsm.png", "DSM (colour PNG)"),
            ("ortho/orthophoto.pgw", "World file (PGW)"),
            ("ortho/dsm.tfw", "World file (TFW)"),
            ("sparse/cameras.json", "Camera poses (JSON)"),
            ("sparse/sfm.json", "SfM model (JSON)"),
            ("report.json", "Report (JSON)"),
            ("log.txt", "Log (TXT)"))]
        products, seen = [], set()
        for key, label, fallback in named:
            rel = (report.get("outputs") or {}).get(key) or fallback
            if rel in seen:
                continue
            f = (base / rel)
            if not f.is_file():
                continue
            seen.add(rel)
            products.append({"label": label, "path": rel, "bytes": f.stat().st_size,
                             "url": "/files/" + run.strip("/") + "/" + rel})
        self.json({"images": images, "products": products})

    def cameras(self, qs) -> None:
        run = (qs.get("run") or [""])[0]
        base = self.app.resolve(run)
        if base is None:
            return self.error(400, "bad run")
        path = base / "sparse" / "cameras.json"
        if not path.is_file():
            return self.json({"cameras": []})
        cams = json.loads(path.read_text(encoding="utf-8"))
        self.json({"cameras": cams})

    # -- mesh export ----------------------------------------------------
    def mesh_info(self, qs) -> None:
        """The saved mesh of one result: statistics and download links."""
        run = (qs.get("run") or [""])[0]
        base = self.app.resolve(run)
        if base is None:
            return self.error(400, "bad run")
        data = None
        meta = base / "export" / "mesh.json"
        if meta.is_file():
            try:
                data = json.loads(meta.read_text(encoding="utf-8"))
            except Exception:
                data = None
        preview = False
        if data:
            preview = (base / (data.get("preview") or "export/preview.bin")).is_file()
            files = []
            for f in data.get("files") or []:
                p = base / str(f.get("path") or "")
                if not p.is_file():
                    continue
                f = dict(f)
                f["bytes"] = p.stat().st_size
                f["url"] = "/files/" + run.strip("/") + "/" + f["path"]
                files.append(f)
            data["files"] = files
        self.json({"mesh": data, "preview": preview, "state": self.app.mesh_state})

    def mesh_view(self, qs) -> None:
        """Triangle mesh for the 3-D preview in the export tab."""
        run = (qs.get("run") or [""])[0]
        base = self.app.resolve(run)
        if base is None:
            return self.error(400, "bad run")
        path = base / "export" / "preview.bin"
        if not path.is_file():
            return self.error(404, "no mesh yet")
        self._send(200, path.read_bytes(), "application/octet-stream")

    # -- upload ---------------------------------------------------------
    def upload_begin(self, body: dict) -> None:
        """Create an empty image folder for a browser upload."""
        label = _safe_component(body.get("name") or "upload")
        base = self.app.datasets_dir / label
        n = 2
        while base.exists():
            base = self.app.datasets_dir / f"{label}-{n}"
            n += 1
        try:
            (base / "images").mkdir(parents=True)
        except OSError as exc:
            return self.error(500, f"cannot create folder: {exc}")
        self.json({"folder": base.name, "dataset": f"datasets/{base.name}/images"})

    def _upload_dir(self, folder: str) -> Path | None:
        base = (self.app.datasets_dir / _safe_component(folder)).resolve()
        try:
            base.relative_to(self.app.datasets_dir.resolve())
        except ValueError:
            return None
        return base if (base / "images").is_dir() else None

    def upload_file(self, qs) -> None:
        """Write one image of an upload; the body is the raw file."""
        base = self._upload_dir((qs.get("folder") or [""])[0])
        if base is None:
            return self.error(400, "unknown upload folder")
        name = _safe_component((qs.get("name") or [""])[0])
        if not name or Path(name).suffix.lower() not in _IMAGE_EXTS:
            return self.error(400, "unsupported image file")
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = 0
        if length <= 0:
            return self.error(400, "empty file")
        if length > _MAX_UPLOAD:
            return self.error(413, "image is too large")
        target = base / "images" / name
        left = length
        try:
            with open(target, "wb") as f:
                while left > 0:
                    chunk = self.rfile.read(min(1 << 20, left))
                    if not chunk:
                        break
                    f.write(chunk)
                    left -= len(chunk)
        except OSError as exc:
            return self.error(500, f"cannot write file: {exc}")
        if left:
            target.unlink(missing_ok=True)
            return self.error(400, "upload was cut off")
        self.json({"saved": name, "bytes": length})

    def upload_finish(self, qs) -> None:
        base = self._upload_dir((qs.get("folder") or [""])[0])
        if base is None:
            return self.error(400, "unknown upload folder")
        files = io_utils.list_images(base / "images")
        if not files:
            return self.error(400, "no images were uploaded")
        self.json({"folder": base.name, "images": len(files),
                   "dataset": f"datasets/{base.name}/images"})

    # -- SSE ------------------------------------------------------------
    def events(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.end_headers()
        q = self.app.subscribe()

        def send(ev):
            self.wfile.write(b"data: " + json.dumps(ev, default=_json_default).encode("utf-8")
                             + b"\n\n")
            self.wfile.flush()

        try:
            send({"type": "state", **self.app.state})
            while True:
                try:
                    send(q.get(timeout=10))
                except queue.Empty:
                    self.wfile.write(b": ping\n\n")
                    self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            self.app.unsubscribe(q)

    # -- POST -----------------------------------------------------------
    def do_POST(self):
        url = urlparse(self.path)
        qs = parse_qs(url.query)
        try:
            if url.path == "/api/upload/file":
                return self.upload_file(qs)
            if url.path == "/api/live/frame":
                return self.live_frame()
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n).decode("utf-8") or "{}") if n else {}
        except Exception:
            return self.error(400, "bad JSON body")
        if url.path == "/api/upload/begin":
            return self.upload_begin(body)
        if url.path == "/api/upload/finish":
            return self.upload_finish(qs)
        if url.path == "/api/run":
            return self.run_job(body)
        if url.path == "/api/hints":
            return self.post_hints(body)
        if url.path == "/api/live/start":
            return self.live_start()
        if url.path == "/api/live/stop":
            return self.live_stop()
        if url.path == "/api/stop":
            if self.app.request_stop():
                return self.json({"stopping": True})
            return self.error(409, "no reconstruction is running")
        if url.path == "/api/mesh":
            return self.mesh_build(body)
        self.error(404, "not found")

    # -- live camera ----------------------------------------------------
    def live_start(self) -> None:
        from .live import LiveSession

        app = self.app
        with app.live_lock:
            if app.live is not None and app.live.active:
                return self.error(409, "camera mode is already running")
            if app.live is not None and app.live.finalizing:
                return self.error(409, "the final model is still building; wait for it")
            app.live = LiveSession(app.results_dir)
            state = app.live.status()
        self.json(state)

    def live_status(self) -> None:
        live = self.app.live
        if live is None:
            return self.json({"active": False, "session": None, "run": None,
                              "frames": 0, "keyframes": 0, "build": 0,
                              "built_from": 0, "building": False, "registered": 0,
                              "tracked": 0, "points": 0, "live_points": 0,
                              "cloud": 0, "seconds": 0.0,
                              "message": "camera mode is idle",
                              "tracking": "idle", "error": None,
                              "finalizing": False, "final_from": 0})
        self.json(live.status())

    def live_stop(self) -> None:
        live = self.app.live
        if live is None:
            return self.json({"active": False})
        if not live.active:
            return self.json(live.status())   # keeps a running final visible
        self.json(live.stop())

    def live_frame(self) -> None:
        live = self.app.live
        if live is None or not live.active:
            return self.error(409, "start camera mode first")
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = 0
        if length <= 0:
            return self.error(400, "empty frame")
        if length > 12 * 1024 * 1024:
            return self.error(413, "frame is too large")
        data = self.rfile.read(length)
        if len(data) != length:
            return self.error(400, "frame was cut off")
        try:
            self.json(live.add_frame(data))
        except ValueError as exc:
            self.error(400, str(exc))

    def mesh_build(self, body: dict) -> None:
        app = self.app
        run = str(body.get("run") or "").strip()
        base = app.resolve(run)
        if base is None or not base.is_dir():
            return self.error(400, "choose a result first")
        try:
            base.relative_to(app.results_dir.resolve())
        except ValueError:
            return self.error(400, "the mesh must come from a result folder")
        mode = str(body.get("mode") or "solid")
        if mode not in ("solid", "wall"):
            return self.error(400, "mesh type must be solid or wall")
        detail = str(body.get("detail") or "standard")
        if detail not in ("draft", "standard", "fine"):
            return self.error(400, "bad detail level")
        try:
            smooth = int(body.get("smooth"))
        except (TypeError, ValueError):
            smooth = 2
        smooth = max(0, min(8, smooth))
        keep = bool(body.get("keep_largest", True))
        if app.start_mesh(run, mode, detail, smooth, keep):
            return self.json({"started": True, "run": run})
        self.error(409, "a mesh is already being built")

    # -- object hints ---------------------------------------------------
    def get_hints(self, qs) -> None:
        """Images and saved object boxes of one image set."""
        ds = (qs.get("dataset") or [""])[0]
        base = self.app.resolve(ds)
        if base is None or not base.is_dir():
            return self.error(400, "choose an image set first")
        images = []
        for f in io_utils.list_images(base):
            try:
                rel = f.resolve().relative_to(self.app.root).as_posix()
            except ValueError:
                continue
            images.append({"name": f.name, "url": "/files/" + rel})
        objects = []
        hint_file = hints_mod.path_for(base)
        if hint_file.is_file():
            try:
                objects = hints_mod.load(hint_file)
            except Exception as exc:
                return self.error(500, f"cannot read hints: {exc}")
        self.json({"dataset": ds, "images": images, "objects": objects,
                   "summary": hints_mod.summary(objects)})

    def post_hints(self, body: dict) -> None:
        """Validate and save the object boxes of one image set."""
        ds = str(body.get("dataset") or "").strip()
        base = self.app.resolve(ds)
        if base is None or not base.is_dir():
            return self.error(400, "choose an image set first")
        files = io_utils.list_images(base)
        if not files:
            return self.error(400, "the image set has no images")
        names = [f.name for f in files]
        hint_file = hints_mod.path_for(base)
        if body.get("clear") is True:
            try:
                hint_file.unlink(missing_ok=True)
            except OSError as exc:
                return self.error(500, f"cannot clear hints: {exc}")
            return self.json({"saved": True, "objects": [],
                              "summary": hints_mod.summary([])})
        raw = body.get("objects")
        if not isinstance(raw, list) or not raw:
            return self.error(400, "no object boxes to save; use clear to remove them")
        try:
            objects = hints_mod.clean(raw, names)
        except Exception as exc:
            return self.error(400, f"bad object hints: {exc}")
        if not objects:
            return self.error(400, "no valid object boxes; use clear to remove them")
        try:
            saved = hints_mod.save(hint_file, objects, names)
        except OSError as exc:
            return self.error(500, f"cannot save hints: {exc}")
        self.json({"saved": True, "objects": saved,
                   "summary": hints_mod.summary(saved)})

    def run_job(self, body: dict) -> None:
        app = self.app
        ds = str(body.get("dataset") or "").strip()
        if not ds:
            return self.error(400, "dataset is required")
        images = Path(ds)
        if not images.is_absolute():
            images = app.root / ds
        images = images.resolve()
        if not images.is_dir():
            return self.error(400, f"no such folder: {ds}")
        quality = str(body.get("quality") or "high")
        if quality not in ("fast", "balanced", "high", "ultra"):
            return self.error(400, "bad quality")
        try:
            threads = int(body.get("threads") or 0)
        except ValueError:
            threads = 0
        options = {}
        for key in ("run_dense", "run_ortho", "run_dfm", "evaluate"):
            if body.get(key) is not None:
                options[key] = bool(body[key])
        try:
            marker_size = float(body.get("marker_size") or 0.0)
        except (TypeError, ValueError):
            return self.error(400, "bad ArUco marker size")
        if not (0.0 <= marker_size <= 100.0):
            return self.error(400, "ArUco marker size must be between 0 and 100 m")
        if marker_size > 0:
            from .aruco import DICTS
            marker_dict = str(body.get("marker_dict") or "DICT_4X4_50")
            if marker_dict not in DICTS:
                return self.error(400, f"bad ArUco dictionary: {marker_dict}")
            options["marker_size"] = marker_size
            options["marker_dict"] = marker_dict
        try:
            stereo_distance = float(body.get("stereo_distance") or 0.0)
        except (TypeError, ValueError):
            return self.error(400, "bad stereo camera distance")
        try:
            max_images = int(body.get("max_images") or 0)
        except (TypeError, ValueError):
            max_images = 0
        if stereo_distance > 0:
            from . import stereo as stereo_mod
            try:
                stereo_mod.check_distance(stereo_distance)
                files = io_utils.list_images(images)
                if max_images > 0:
                    files = files[:max_images]
                stereo_mod.require_pairs([p.name for p in files])
            except ValueError as exc:
                return self.error(400, str(exc))
            options["stereo_distance"] = stereo_distance
        if max_images > 0:
            options["max_images"] = max_images
        name = images.parent.name if images.name == "images" else images.name
        out = app.results_dir / f"{name}"
        out = out.resolve()
        if app.start_job(images, out, quality, threads, options):
            return self.json({"started": True, "run": str(out.relative_to(app.root))})
        self.error(409, "a reconstruction is already running")


def _stage_map(overall: float) -> dict:
    """Per-stage fractions for the progress panel."""
    from .pipeline import stage_map
    return stage_map(overall)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def serve(host: str = "127.0.0.1", port: int = 8765, root: str = ".") -> None:
    root = Path(root).resolve()
    app = App(root)
    Handler.app = app
    httpd = ThreadingHTTPServer((host, port), Handler)
    httpd.daemon_threads = True
    print(f"Ultragrametry web application")
    print(f"  open   http://{host}:{port}")
    print(f"  root   {root}")
    print(f"  sets   {len(app.list_datasets())} image sets, {len(app.list_runs())} results")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        httpd.server_close()
