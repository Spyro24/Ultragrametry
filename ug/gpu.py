"""CUDA offloading with custom kernels (optional, automatic).

The heavy, regular kernels of the pipeline run on the GPU when a CUDA
toolchain and device are present:

* ``desc_top2``  - rootSIFT descriptor matching (two best neighbours per
  query) for every image pair of the structure-from-motion stage.
* ``ncc_planes`` - the plane-sweep ZNCC cost volume of the dense MVS stage.
* ``ncc_refine`` - the fused per-pixel depth refinement of the dense stage.
* ``ncc_maps``   - ZNCC through projection maps (kept for verification).
* ``ortho_view`` - one orthophoto view: projection, visibility, weight, colour.

The kernels live in ``ug/cuda/ug_cuda.cu``.  They are compiled at run time
with ``nvcc`` into a small shared library and called through ``ctypes``, so
no CUDA python package is needed.  Every function falls back to the CPU path
when the device or the compiler is missing; the fallback is logged and the
report records which backend ran.

Set ``UG_GPU=off`` to force the CPU, ``UG_GPU=on`` to make a GPU failure an
error, or leave ``UG_GPU`` unset (``auto``) to use the GPU when it is
available.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

KERNELS = ("desc_top2", "ncc_planes", "ncc_maps", "ncc_refine", "ortho_view")

_SRC = Path(__file__).with_name("cuda") / "ug_cuda.cu"
_CACHE = Path(os.environ.get("UG_CUDA_CACHE",
                             Path.home() / ".cache" / "ultragrametry" / "cuda"))
_LOCK = threading.RLock()
# the device buffers are shared by the cached launchers, so kernel calls from
# the matching and MVS worker threads must not overlap
_CUDA_LOCK = threading.Lock()
_STATE: dict = {"loaded": False, "ok": False, "reason": "", "device": "",
                "lib": None, "build_seconds": 0.0,
                "calls": {name: 0 for name in KERNELS}}
_MODE: str | None = None


def configure(value: str | None) -> None:
    """Set the backend mode for this process (``auto``, ``on`` or ``off``).

    The command line wins over ``UG_GPU``.  Changing the mode after the
    kernels were loaded reloads them so ``on`` really means on.
    """
    global _MODE
    new = value if value in ("auto", "on", "off") else None
    if new == _MODE:
        return
    _MODE = new
    if _STATE["loaded"]:
        _STATE.update(loaded=False, ok=False, reason="mode changed")


def mode() -> str:
    """Return ``auto``, ``on`` or ``off`` for this process."""
    if _MODE is not None:
        return _MODE
    value = os.environ.get("UG_GPU", "auto").strip().lower()
    if value in ("0", "off", "false", "no", "cpu"):
        return "off"
    if value in ("1", "on", "true", "yes", "gpu", "cuda"):
        return "on"
    return "auto"


# ---------------------------------------------------------------------------
# Build and load
# ---------------------------------------------------------------------------

def _nvcc() -> str | None:
    return shutil.which("nvcc")


def _arch() -> str:
    """Compute capability of the visible device as an ``sm_XY`` flag."""
    candidates = []
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=compute_cap",
                              "--format=csv,noheader"], capture_output=True,
                             text=True, timeout=15)
        for line in out.stdout.splitlines():
            line = line.strip()
            if line and line[0].isdigit() and "." in line:
                major, minor = line.split(".")[:2]
                candidates.append(f"sm_{int(major)}{int(minor)}")
    except (OSError, subprocess.SubprocessError):
        pass
    if not candidates:
        try:
            import torch
            major, minor = torch.cuda.get_device_capability(0)
            candidates.append(f"sm_{major}{minor}")
        except Exception:  # noqa: BLE001 - torch is optional
            pass
    candidates.append("sm_52")
    seen = []
    for c in candidates:
        if c not in seen:
            seen.append(c)
    return seen[0]


def _compile(out: Path) -> str:
    """Compile the kernel source into a shared library, return nvcc log."""
    log_parts = []
    archs = [_arch(), "sm_52"]
    last = ""
    for arch in dict.fromkeys(archs):
        cmd = [_nvcc(), "-O3", "-shared", "-Xcompiler", "-fPIC",
               f"-arch={arch}", "-o", str(out), str(_SRC)]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        last = " ".join(cmd) + "\n" + (proc.stderr or "")
        log_parts.append(last)
        if proc.returncode == 0 and out.exists():
            return "\n".join(log_parts)
    raise RuntimeError("nvcc failed:\n" + last)


def _build() -> Path:
    """Return the compiled library path, building it once per source hash."""
    src = _SRC.read_bytes()
    digest = hashlib.sha256(src + b"v3" + _nvcc().encode() + _arch().encode()).hexdigest()[:16]
    _CACHE.mkdir(parents=True, exist_ok=True)
    out = _CACHE / f"ug_cuda_{digest}.so"
    if out.exists():
        return out
    stamp = _CACHE / f"ug_cuda_{digest}.lock"
    with _LOCK:
        if out.exists():
            return out
        if stamp.exists():
            # another process is compiling the same source; wait for it, but
            # take the lock over when its owner is gone
            for _ in range(600):
                if out.exists():
                    return out
                try:
                    owner = int(stamp.read_text(encoding="utf-8").strip() or "0")
                except (OSError, ValueError):
                    owner = 0
                alive = False
                if owner > 0:
                    try:
                        os.kill(owner, 0)
                        alive = True
                    except ProcessLookupError:
                        alive = False
                    except PermissionError:
                        alive = True
                if not alive:
                    try:
                        stamp.unlink()
                    except OSError:
                        pass
                    break
                time.sleep(0.5)
            if stamp.exists() and not out.exists():
                raise RuntimeError("CUDA build lock is stale: " + str(stamp))
        stamp.write_text(str(os.getpid()), encoding="utf-8")
        try:
            tmp = Path(tempfile.mkdtemp(dir=_CACHE))
            try:
                _compile(tmp / "ug_cuda.so")
                os.replace(tmp / "ug_cuda.so", out)
            finally:
                shutil.rmtree(tmp, ignore_errors=True)
        finally:
            try:
                stamp.unlink()
            except OSError:
                pass
    return out


def _bind(lib) -> None:
    f32 = ctypes.POINTER(ctypes.c_float)
    i32 = ctypes.POINTER(ctypes.c_int)
    u8 = ctypes.POINTER(ctypes.c_ubyte)
    lib.ug_desc_top2.argtypes = [f32, ctypes.c_int, f32, ctypes.c_int,
                                 ctypes.c_int, i32, i32, f32, f32]
    lib.ug_desc_top2.restype = ctypes.c_int
    lib.ug_ncc_planes.argtypes = [f32, f32, f32, f32, ctypes.c_int, ctypes.c_int,
                                  ctypes.c_int, f32, ctypes.c_int, f32, u8]
    lib.ug_ncc_planes.restype = ctypes.c_int
    lib.ug_ncc_maps.argtypes = [f32, f32, f32, f32, ctypes.c_int, ctypes.c_int,
                                ctypes.c_int, f32, f32, f32, u8]
    lib.ug_ncc_maps.restype = ctypes.c_int
    lib.ug_ncc_refine.argtypes = [
        f32, f32, f32, f32, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        f32, f32, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_int,
        f32, f32, f32, f32,
        ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
        f32, u8]
    lib.ug_ncc_refine.restype = ctypes.c_int
    lib.ug_ortho_view.argtypes = [
        f32, f32, u8, f32, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        f32, f32,
        ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
        f32, ctypes.c_float, f32, u8]
    lib.ug_ortho_view.restype = ctypes.c_int
    lib.ug_device_name.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.ug_device_name.restype = ctypes.c_int


def load(verbose=None) -> bool:
    """Build (once) and load the kernels.  Never raises in ``auto`` mode."""
    log = verbose or (lambda s: None)
    if _STATE["loaded"]:
        return _STATE["ok"]
    with _LOCK:
        if _STATE["loaded"]:
            return _STATE["ok"]
        _STATE["loaded"] = True
        if mode() == "off":
            _STATE["reason"] = "disabled by UG_GPU=off"
            return False
        if not _SRC.exists():
            _STATE["reason"] = f"kernel source missing: {_SRC}"
            return False
        if _nvcc() is None:
            _STATE["reason"] = "nvcc not found"
            if mode() == "on":
                raise RuntimeError("GPU backend requested but nvcc is not installed")
            return False
        try:
            t0 = time.time()
            path = _build()
            _STATE["build_seconds"] = time.time() - t0
            lib = ctypes.CDLL(str(path))
            _bind(lib)
            name = ctypes.create_string_buffer(128)
            code = lib.ug_device_name(name, 128)
            if code != 0:
                raise RuntimeError(f"no usable CUDA device (cudaError {code})")
            _STATE["device"] = name.value.decode("utf-8", "replace")
            _STATE["lib"] = lib
            # probe: a loaded library is not proof that a kernel can run
            _STATE["ok"] = True
            try:
                a = np.linspace(0.0, 1.0, 4 * 8, dtype=np.float32).reshape(4, 8)
                idx1, idx2, d1, d2 = desc_top2(a, a.copy())
                if not (np.array_equal(idx1, np.arange(4)) and
                        float(np.max(np.abs(d1))) < 1e-6 and
                        np.all(np.isfinite(d2)) and np.all(idx2 >= 0)):
                    raise RuntimeError("kernel probe returned wrong results")
                ph, pw = 6, 8
                yy, xx = np.mgrid[0:ph, 0:pw].astype(np.float32)
                f0, c0 = 20.0, 3.0
                rays0 = np.stack([(xx - c0) / f0, (yy - c0) / f0,
                                  np.ones((ph, pw), np.float32)], axis=-1)
                img0 = (xx + yy).astype(np.float32)
                cst, gd = ncc_refine(img0, img0, img0, np.ones((ph, pw), np.float32),
                                     rays0, np.ones((ph, pw), np.float32),
                                     1.0, 1.0, 0.1, 1, np.eye(3), np.zeros(3),
                                     np.eye(3), np.zeros(3), (f0, 3.0, 3.0, 0.0))
                if cst.shape != (3, ph, pw) or not np.isfinite(cst).all() or gd.sum() == 0:
                    raise RuntimeError("refine kernel probe returned wrong results")
                yy0, xx0 = np.mgrid[0:ph, 0:pw].astype(np.float32)
                f0o = 40.0
                cx0o, cy0o = (pw - 1) / 2.0, (ph - 1) / 2.0
                w0 = np.stack([(xx0 - cx0o) / f0o * 3.0,
                               (yy0 - cy0o) / f0o * 3.0,
                               np.zeros((ph, pw), np.float32)], axis=-1)
                n0 = np.zeros((ph, pw, 3), np.float32)
                n0[..., 2] = 1.0
                d0 = np.full((ph, pw), 1.0 / 3.0, np.float32)
                im0 = np.full((ph, pw, 3), 90, np.uint8)
                wg, cg = ortho_view(w0, n0, im0, d0, np.eye(3),
                                    np.array([0.0, 0.0, 3.0], np.float32),
                                    (f0o, cx0o, cy0o, 0.0),
                                    np.array([0.0, 0.0, -3.0], np.float32), 48.0)
                seen = wg > 0
                if (wg.shape != (ph, pw) or cg.shape != (ph, pw, 3) or
                        int(seen.sum()) < 4 or not np.all(cg[seen] == 90)):
                    raise RuntimeError("ortho kernel probe returned wrong results")
            except Exception:
                _STATE["ok"] = False
                _STATE["lib"] = None
                raise
            log(f"gpu: {_STATE['device']} ready (custom kernels: "
                f"{', '.join(KERNELS)})")
            return True
        except Exception as exc:  # noqa: BLE001 - the CPU path must survive
            _STATE["reason"] = f"{type(exc).__name__}: {exc}"
            _STATE["ok"] = False
            if mode() == "on":
                raise
            log(f"gpu: not used ({_STATE['reason']})")
            return False


def info() -> dict:
    """Small JSON-friendly summary for the report and ``ug gpu-info``."""
    ok = load()
    return {
        "used": bool(ok),
        "device": _STATE["device"] or None,
        "kernels": list(KERNELS) if ok else [],
        "mode": mode(),
        "reason": None if ok else (_STATE["reason"] or "not initialised"),
        "build_seconds": round(_STATE["build_seconds"], 2),
        "calls": dict(_STATE["calls"]),
    }


def status_line() -> str:
    i = info()
    if i["used"]:
        return (f"gpu {i['device']} - custom kernels {', '.join(i['kernels'])}"
                f" (build {i['build_seconds']:.1f}s)")
    return f"gpu not used ({i['reason']})"


# ---------------------------------------------------------------------------
# Kernel wrappers
# ---------------------------------------------------------------------------

def _ptr(a: np.ndarray, kind):
    return a.ctypes.data_as(ctypes.POINTER(kind))


def desc_top2(desc_a: np.ndarray, desc_b: np.ndarray):
    """Two best L2 neighbours of every row of ``desc_a`` in ``desc_b``.

    Returns ``(idx1, idx2, dist1, dist2)`` with squared L2 distances and
    ``-1`` / ``inf`` for missing entries.
    """
    if not load():
        raise RuntimeError("gpu backend not available: " + _STATE["reason"])
    a = np.ascontiguousarray(desc_a, dtype=np.float32)
    b = np.ascontiguousarray(desc_b, dtype=np.float32)
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[1]:
        raise ValueError("descriptor shapes differ")
    na, d = a.shape
    nb = b.shape[0]
    idx1 = np.full(na, -1, np.int32)
    idx2 = np.full(na, -1, np.int32)
    d1 = np.full(na, np.inf, np.float32)
    d2 = np.full(na, np.inf, np.float32)
    with _CUDA_LOCK:
        code = _STATE["lib"].ug_desc_top2(_ptr(a, ctypes.c_float), na,
                                          _ptr(b, ctypes.c_float), nb, d,
                                          _ptr(idx1, ctypes.c_int),
                                          _ptr(idx2, ctypes.c_int),
                                          _ptr(d1, ctypes.c_float),
                                          _ptr(d2, ctypes.c_float))
    if code != 0:
        raise RuntimeError(f"ug_desc_top2 failed (cudaError {code})")
    _STATE["calls"]["desc_top2"] += 1
    return idx1, idx2, d1, d2


def ncc_planes(ref: np.ndarray, nb: np.ndarray, mean_ref: np.ndarray,
               var_ref: np.ndarray, homographies: np.ndarray, win: int = 7):
    """ZNCC cost of ``nb`` against ``ref`` for several plane homographies.

    ``homographies`` is (P, 3, 3) mapping reference pixel coordinates to
    neighbour pixel coordinates (the inverse-map convention of OpenCV).

    Returns ``(cost, good)`` with shapes (P, H, W); ``cost`` is ``1 - NCC``
    where ``good`` is true and 1 otherwise.
    """
    if not load():
        raise RuntimeError("gpu backend not available: " + _STATE["reason"])
    ref = np.ascontiguousarray(ref, dtype=np.float32)
    nb = np.ascontiguousarray(nb, dtype=np.float32)
    mean_ref = np.ascontiguousarray(mean_ref, dtype=np.float32)
    var_ref = np.ascontiguousarray(var_ref, dtype=np.float32)
    H, W = ref.shape
    if nb.shape != (H, W) or mean_ref.shape != (H, W) or var_ref.shape != (H, W):
        raise ValueError("image or statistics size differs")
    if int(win) < 3 or int(win) % 2 == 0:
        raise ValueError(f"window must be odd and >= 3, got {win}")
    hs = np.ascontiguousarray(np.asarray(homographies, np.float32).reshape(-1, 9))
    nplanes = hs.shape[0]
    cost = np.zeros((nplanes, H, W), np.float32)
    good = np.zeros((nplanes, H, W), np.uint8)
    with _CUDA_LOCK:
        code = _STATE["lib"].ug_ncc_planes(
            _ptr(ref, ctypes.c_float), _ptr(nb, ctypes.c_float),
            _ptr(mean_ref, ctypes.c_float), _ptr(var_ref, ctypes.c_float),
            W, H, int(win), _ptr(hs, ctypes.c_float), nplanes,
            _ptr(cost, ctypes.c_float), _ptr(good, ctypes.c_ubyte))
    if code != 0:
        raise RuntimeError(f"ug_ncc_planes failed (cudaError {code})")
    _STATE["calls"]["ncc_planes"] += 1
    return cost, good


def ncc_maps(ref: np.ndarray, nb: np.ndarray, mean_ref: np.ndarray,
             var_ref: np.ndarray, mapx: np.ndarray, mapy: np.ndarray,
             win: int = 7):
    """ZNCC of ``nb`` sampled at per-pixel coordinates (the MVS refinement).

    ``mapx``/``mapy`` hold the neighbour pixel for every reference pixel;
    NaN marks a pixel with no valid projection.  Returns ``(cost, good)``
    with shape (H, W).
    """
    if not load():
        raise RuntimeError("gpu backend not available: " + _STATE["reason"])
    ref = np.ascontiguousarray(ref, dtype=np.float32)
    nb = np.ascontiguousarray(nb, dtype=np.float32)
    mean_ref = np.ascontiguousarray(mean_ref, dtype=np.float32)
    var_ref = np.ascontiguousarray(var_ref, dtype=np.float32)
    mapx = np.ascontiguousarray(mapx, dtype=np.float32)
    mapy = np.ascontiguousarray(mapy, dtype=np.float32)
    H, W = ref.shape
    if (nb.shape != (H, W) or mean_ref.shape != (H, W) or
            var_ref.shape != (H, W) or mapx.shape != (H, W) or mapy.shape != (H, W)):
        raise ValueError("array sizes differ")
    if int(win) < 3 or int(win) % 2 == 0:
        raise ValueError(f"window must be odd and >= 3, got {win}")
    cost = np.zeros((H, W), np.float32)
    good = np.zeros((H, W), np.uint8)
    with _CUDA_LOCK:
        code = _STATE["lib"].ug_ncc_maps(
            _ptr(ref, ctypes.c_float), _ptr(nb, ctypes.c_float),
            _ptr(mean_ref, ctypes.c_float), _ptr(var_ref, ctypes.c_float),
            W, H, int(win), _ptr(mapx, ctypes.c_float), _ptr(mapy, ctypes.c_float),
            _ptr(cost, ctypes.c_float), _ptr(good, ctypes.c_ubyte))
    if code != 0:
        raise RuntimeError(f"ug_ncc_maps failed (cudaError {code})")
    _STATE["calls"]["ncc_maps"] += 1
    return cost, good


def ncc_refine(ref: np.ndarray, nb: np.ndarray, mean_ref: np.ndarray,
               var_ref: np.ndarray, rays: np.ndarray, q: np.ndarray,
               q_lo: float, q_hi: float, step: float, offsets: int,
               Ra: np.ndarray, ta: np.ndarray, Rb: np.ndarray, tb: np.ndarray,
               model_b, win: int = 7):
    """ZNCC for every depth offset of one view/neighbour pair, on the GPU.

    The projection maps of ``ncc_maps`` are computed inside the kernel from
    the pixel rays and the camera pair, so no map array is built or copied
    on the host.  ``offsets`` is the half range (2*offsets+1 planes).
    ``model_b`` is ``(f, cx, cy, k1)`` of the neighbour camera model.
    Returns ``(cost, good)`` with shape (noff, H, W).
    """
    if not load():
        raise RuntimeError("gpu backend not available: " + _STATE["reason"])
    ref = np.ascontiguousarray(ref, dtype=np.float32)
    nb = np.ascontiguousarray(nb, dtype=np.float32)
    mean_ref = np.ascontiguousarray(mean_ref, dtype=np.float32)
    var_ref = np.ascontiguousarray(var_ref, dtype=np.float32)
    q = np.ascontiguousarray(q, dtype=np.float32)
    rays = np.ascontiguousarray(rays, dtype=np.float32)
    H, W = ref.shape
    if (nb.shape != (H, W) or mean_ref.shape != (H, W) or
            var_ref.shape != (H, W) or q.shape != (H, W) or
            rays.shape != (H, W, 3)):
        raise ValueError("array sizes differ")
    if int(win) < 3 or int(win) % 2 == 0:
        raise ValueError(f"window must be odd and >= 3, got {win}")
    noff = 2 * int(offsets) + 1
    if offsets < 0 or noff > 31:
        raise ValueError("offset range must be between 0 and 15")
    Ra = np.ascontiguousarray(Ra, dtype=np.float32).reshape(9)
    Rb = np.ascontiguousarray(Rb, dtype=np.float32).reshape(9)
    ta = np.ascontiguousarray(ta, dtype=np.float32).reshape(3)
    tb = np.ascontiguousarray(tb, dtype=np.float32).reshape(3)
    f, cx, cy, k1 = (float(v) for v in model_b)
    cost = np.zeros((noff, H, W), np.float32)
    good = np.zeros((noff, H, W), np.uint8)
    with _CUDA_LOCK:
        code = _STATE["lib"].ug_ncc_refine(
            _ptr(ref, ctypes.c_float), _ptr(nb, ctypes.c_float),
            _ptr(mean_ref, ctypes.c_float), _ptr(var_ref, ctypes.c_float),
            W, H, int(win), _ptr(rays, ctypes.c_float), _ptr(q, ctypes.c_float),
            float(q_lo), float(q_hi), float(step), noff,
            _ptr(Ra, ctypes.c_float), _ptr(ta, ctypes.c_float),
            _ptr(Rb, ctypes.c_float), _ptr(tb, ctypes.c_float),
            f, cx, cy, k1,
            _ptr(cost, ctypes.c_float), _ptr(good, ctypes.c_ubyte))
    if code != 0:
        raise RuntimeError(f"ug_ncc_refine failed (cudaError {code})")
    _STATE["calls"]["ncc_refine"] += 1
    return cost, good


def ortho_view(world: np.ndarray, normal: np.ndarray, img: np.ndarray,
               depth: np.ndarray, R: np.ndarray, t: np.ndarray, model,
               center: np.ndarray, feather: float = 48.0):
    """Project one camera over the orthophoto grid and weight its pixels.

    ``world``/``normal`` are (H,W,3), ``img`` is (Hw,Ww,3) uint8 and
    ``depth`` is the (Hw,Ww) inverse-depth map.  ``model`` is
    ``(f, cx, cy, k1)``.  Returns ``(weight (H,W) float32, colour (H,W,3)
    uint8)`` with zero weight where the pixel is not visible.
    """
    if not load():
        raise RuntimeError("gpu backend not available: " + _STATE["reason"])
    world = np.ascontiguousarray(world, dtype=np.float32)
    normal = np.ascontiguousarray(normal, dtype=np.float32)
    img = np.ascontiguousarray(img, dtype=np.uint8)
    depth = np.ascontiguousarray(depth, dtype=np.float32)
    if world.ndim != 3 or world.shape[2] != 3 or normal.shape != world.shape:
        raise ValueError("world/normal must be (H,W,3)")
    if img.ndim != 3 or img.shape[2] != 3 or depth.shape != img.shape[:2]:
        raise ValueError("image/depth sizes differ")
    H, W = world.shape[:2]
    Hw, Ww = depth.shape
    R = np.ascontiguousarray(R, dtype=np.float32).reshape(9)
    t = np.ascontiguousarray(t, dtype=np.float32).reshape(3)
    center = np.ascontiguousarray(center, dtype=np.float32).reshape(3)
    f, cx, cy, k1 = (float(v) for v in model)
    wgt = np.zeros((H, W), np.float32)
    col = np.zeros((H, W, 3), np.uint8)
    with _CUDA_LOCK:
        code = _STATE["lib"].ug_ortho_view(
            _ptr(world, ctypes.c_float), _ptr(normal, ctypes.c_float),
            _ptr(img, ctypes.c_ubyte), _ptr(depth, ctypes.c_float),
            W, H, Ww, Hw,
            _ptr(R, ctypes.c_float), _ptr(t, ctypes.c_float),
            f, cx, cy, k1, _ptr(center, ctypes.c_float), float(feather),
            _ptr(wgt, ctypes.c_float), _ptr(col, ctypes.c_ubyte))
    if code != 0:
        raise RuntimeError(f"ug_ortho_view failed (cudaError {code})")
    _STATE["calls"]["ortho_view"] += 1
    return wgt, col


# ---------------------------------------------------------------------------
# Self test
# ---------------------------------------------------------------------------

def verify(sample: int = 400) -> dict:
    """Compare both kernels against the CPU reference implementation."""
    report = info()
    if not report["used"]:
        return report
    rng = np.random.default_rng(0)

    # descriptor matching against cv2.BFMatcher
    import cv2
    a = rng.random((sample, 128), dtype=np.float32)
    b = rng.random((sample + 37, 128), dtype=np.float32)
    idx1, idx2, d1, d2 = desc_top2(a, b)
    bf = cv2.BFMatcher(cv2.NORM_L2)
    knn = bf.knnMatch(a, b, k=2)
    ref1 = np.array([m[0].trainIdx for m in knn], np.int32)
    ref2 = np.array([m[1].trainIdx for m in knn], np.int32)
    refd1 = np.array([m[0].distance ** 2 for m in knn], np.float32)
    same1 = float(np.mean(idx1 == ref1))
    same2 = float(np.mean(idx2 == ref2))
    dist_err = float(np.max(np.abs(d1 - refd1)))

    # plane-sweep NCC against the numpy implementation of mvs._ncc
    from .mvs import _ncc, _ncc_stats, _plane_homography
    h, w = 120, 160
    ref = rng.random((h, w), dtype=np.float32)
    nb = rng.random((h, w), dtype=np.float32)
    mean, var = _ncc_stats(ref, 7)
    Kr = np.array([[200.0, 0, w / 2], [0, 200.0, h / 2], [0, 0, 1]])
    Kn = np.array([[190.0, 0, w / 2 + 2], [0, 190.0, h / 2 - 1], [0, 0, 1]])
    R = cv2.Rodrigues(np.array([0.0, 0.12, 0.0]))[0]
    t = np.array([0.4, -0.1, 0.2])
    zs = np.linspace(2.0, 8.0, 5)
    hs = np.stack([_plane_homography(Kr, Kn, R, t, 1.0 / q) for q in 1.0 / zs])
    cost, good = ncc_planes(ref, nb, mean, var, hs, 7)
    err = []
    agree = []
    for p, z in enumerate(zs):
        Hm = _plane_homography(Kr, Kn, R, t, z)
        warped = cv2.warpPerspective(nb, Hm, (w, h),
                                     flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                     borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        ncc_cpu, good_cpu = _ncc(ref, mean, var, warped, np.ones((h, w), bool), 7)
        both = (good[p] > 0) & good_cpu
        # the border differs by design: OpenCV reflects the already-warped
        # image, this kernel samples the neighbour directly
        m = 6
        inner = both[m:-m, m:-m]
        if inner.sum() > 50:
            d = np.abs(cost[p][m:-m, m:-m] - (1.0 - ncc_cpu[m:-m, m:-m]))
            err.append(float(np.percentile(d[inner], 95)))
            agree.append(float(inner.mean()))
    # per-pixel map kernel against cv2.remap + the same numpy NCC, with a
    # fractional shift so the bilinear sampling is exercised
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    maps_err = None
    try:
        c_m, g_m = ncc_maps(ref, nb, mean, var, xx + 0.7, yy - 0.3, 7)
        warped2 = cv2.remap(nb, xx + 0.7, yy - 0.3, cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        ncc2, ok2 = _ncc(ref, mean, var, warped2, np.ones((h, w), bool), 7)
        both2 = (g_m > 0) & ok2
        inner2 = both2[6:-6, 6:-6]
        if inner2.sum() > 50:
            dm = np.abs(c_m[6:-6, 6:-6] - (1.0 - ncc2[6:-6, 6:-6]))
            maps_err = float(np.percentile(dm[inner2], 95))
    except Exception:  # noqa: BLE001 - report stays useful without the maps test
        maps_err = None

    # fused refine against the two-step path: rotated, distorted cameras and
    # every depth offset, so a bad projection or offset map cannot pass
    refine_err = None
    try:
        from .camera import Camera, CameraModel
        from .geo import rodrigues
        from .mvs import _pixel_dirs

        ph, pw = 40, 48
        yy, xx = np.mgrid[0:ph, 0:pw].astype(np.float32)
        f0 = 60.0
        cx0, cy0 = pw / 2.0 - 0.5, ph / 2.0 - 0.5
        r0 = cv2.GaussianBlur(rng.random((ph, pw), dtype=np.float32), (0, 0), 1.1)
        n0 = cv2.GaussianBlur(rng.random((ph, pw), dtype=np.float32), (0, 0), 1.1)
        m0, v0 = _ncc_stats(r0, 7)
        ma = CameraModel(f=f0, cx=cx0, cy=cy0, k1=-0.02, width=pw, height=ph)
        mb = CameraModel(f=f0 * 1.05, cx=cx0 + 1.0, cy=cy0 - 0.5, k1=-0.01,
                         width=pw, height=ph)
        ca = Camera(R=rodrigues(np.array([0.04, 0.0, 0.0])), t=np.zeros(3), model=ma)
        cb = Camera(R=rodrigues(np.array([0.02, 0.07, 0.0])),
                    t=np.array([-0.06, 0.02, 0.10]), model=mb)
        rays0 = _pixel_dirs(ma, pw, ph)
        q0 = np.full((ph, pw), 1.6, np.float32)
        step0, noff = 0.05, 2
        c_f, g_f = ncc_refine(r0, n0, m0, v0, rays0, q0, 0.4, 3.0, step0, noff,
                              ca.R, ca.t, cb.R, cb.t,
                              (mb.f, mb.cx, mb.cy, mb.k1), 7)
        diffs = []
        for oi, off in enumerate(range(-noff, noff + 1)):
            qq = np.clip(q0 + off * step0, 0.4 * 0.8, 3.0 * 1.25)
            Xc = rays0 * (1.0 / qq)[..., None]
            Xw = (Xc - ca.t) @ ca.R
            uv, zc, ok = cb.project_depth(Xw)
            inside = (ok & (uv[:, 0] >= 0) & (uv[:, 0] < pw - 1) &
                      (uv[:, 1] >= 0) & (uv[:, 1] < ph - 1)).reshape(ph, pw)
            c_m, g_m = ncc_maps(r0, n0, m0, v0,
                                np.where(inside, uv[:, 0].reshape(ph, pw), np.nan),
                                np.where(inside, uv[:, 1].reshape(ph, pw), np.nan), 7)
            both = (g_f[oi] > 0) & (g_m > 0)
            if both.sum() > 50:
                diffs.append(float(np.percentile(np.abs(c_f[oi] - c_m)[both], 95)))
        refine_err = max(diffs) if diffs else None
    except Exception:  # noqa: BLE001 - report stays useful without the refine test
        refine_err = None

    # ortho kernel against the host formula on a rotated, distorted pair
    ortho_agree = ortho_mae = None
    try:
        from .camera import Camera, CameraModel
        from .geo import rodrigues

        oh, ow = 36, 44
        ih, iw = 52, 60
        xs = np.linspace(-0.35, 0.35, ow, dtype=np.float64)
        ys = np.linspace(0.30, -0.30, oh, dtype=np.float64)
        GX, GY = np.meshgrid(xs, ys)
        wz = 0.05 * np.sin(GX * 4.0) * np.cos(GY * 3.0)
        world = np.stack([GX, GY, wz], axis=-1)
        dzdx = np.gradient(wz, xs, axis=1)
        dzdy = np.gradient(wz, ys, axis=0)
        nrm = np.stack([-dzdx, -dzdy, np.ones_like(wz)], axis=-1)
        nrm /= np.maximum(np.linalg.norm(nrm, axis=-1, keepdims=True), 1e-9)
        model = CameraModel(f=70.0, cx=iw / 2.0 - 0.5, cy=ih / 2.0 - 0.5,
                            k1=-0.03, width=iw, height=ih)
        cam = Camera(R=rodrigues(np.array([0.05, 0.12, 0.0])),
                     t=np.array([0.03, -0.02, 1.1]), model=model)
        img = rng.integers(0, 256, (ih, iw, 3), dtype=np.uint8)
        uv, zc, ok = cam.project_depth(world.reshape(-1, 3))
        du = np.clip(np.round(uv[:, 0]).astype(np.int32), 0, iw - 1)
        dv = np.clip(np.round(uv[:, 1]).astype(np.int32), 0, ih - 1)
        vis = ok & (uv[:, 0] >= 0) & (uv[:, 0] < iw) & (uv[:, 1] >= 0) & (uv[:, 1] < ih)
        depth = np.zeros((ih, iw), np.float32)
        depth[dv[vis], du[vis]] = (1.0 / np.maximum(zc[vis], 1e-6)).astype(np.float32)
        if (depth > 0).mean() > 0.2:
            depth = cv2.dilate(depth, np.ones((5, 5), np.float32))
            wg, cg = ortho_view(world.astype(np.float32), nrm.astype(np.float32),
                                img, depth, cam.R, cam.t,
                                (model.f, model.cx, model.cy, model.k1),
                                cam.center, 48.0)
            inside = (ok & (uv[:, 0] > 1) & (uv[:, 0] < iw - 2) &
                      (uv[:, 1] > 1) & (uv[:, 1] < ih - 2))
            q = depth[dv, du]
            zobs = np.where(q > 0, 1.0 / np.maximum(q, 1e-9), 0.0)
            rel = np.abs(zc - zobs) / np.maximum(zobs, 1e-9)
            inside &= (q > 0) & (rel < 0.08)
            v = world.reshape(-1, 3) - cam.center[None, :]
            dist = np.linalg.norm(v, axis=1)
            v /= np.maximum(dist, 1e-9)[:, None]
            cosang = np.abs(np.sum(nrm.reshape(-1, 3) * v, axis=1))
            inside &= cosang > 0.25
            border = np.minimum.reduce([uv[:, 0], uv[:, 1], iw - 1 - uv[:, 0],
                                        ih - 1 - uv[:, 1]])
            feath = np.clip(border / 48.0, 0.0, 1.0)
            w_host = np.where(inside, cosang ** 2 * feath / np.maximum(dist, 1e-6), 0.0)
            mapx = uv[:, 0].reshape(oh, ow).astype(np.float32)
            mapy = uv[:, 1].reshape(oh, ow).astype(np.float32)
            col_host = cv2.remap(img, mapx, mapy, cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            m_host = w_host.reshape(oh, ow) > 0
            m_gpu = wg > 0
            ortho_agree = float((m_host == m_gpu).mean())
            both = m_host & m_gpu
            if both.sum() > 50:
                ortho_mae = float(np.abs(col_host[both].astype(np.int16) -
                                         cg[both].astype(np.int16)).mean())
    except Exception:  # noqa: BLE001 - report stays useful without the ortho test
        ortho_agree = ortho_mae = None

    report.update({
        "match_same_best": same1,
        "match_same_second": same2,
        "match_max_dist_err": dist_err,
        "ncc_p95_err": max(err) if err else None,
        "ncc_agreement": float(np.mean(agree)) if agree else None,
        "maps_p95_err": maps_err,
        "refine_p95_err": refine_err,
        "ortho_agree": ortho_agree,
        "ortho_mae": ortho_mae,
    })
    return report



