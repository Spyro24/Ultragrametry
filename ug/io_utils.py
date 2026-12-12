"""File formats: PLY, OBJ, GeoTIFF, world files, image IO and EXIF."""

from __future__ import annotations

import json
import math
import os
import struct
from pathlib import Path

import numpy as np


# ----------------------------------------------------------------------------
# Images
# ----------------------------------------------------------------------------

def read_image(path: str | os.PathLike) -> np.ndarray:
    """Read an image as RGB uint8."""
    import cv2

    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"cannot read image: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def write_image(path: str | os.PathLike, rgb: np.ndarray, quality: int = 93) -> None:
    import cv2

    rgb = np.clip(rgb, 0, 255).astype(np.uint8)
    ext = Path(path).suffix.lower()
    if ext in (".jpg", ".jpeg"):
        cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                    [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    else:
        cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))


def exif_focal_px(path: str | os.PathLike, width: int) -> float | None:
    """Focal length in pixels from EXIF if the file carries it."""
    try:
        from PIL import Image

        with Image.open(path) as im:
            ex = im.getexif()
            f35 = ex.get(41989)  # FocalLengthIn35mmFilm
            if f35:
                return float(f35) / 36.0 * float(width)
            fl = ex.get(37386)   # FocalLength (mm)
            if fl:
                # sensor width unknown -> assume a 36 mm full-frame equivalent
                return float(fl) / 36.0 * float(width)
    except Exception:
        return None
    return None


def write_jpeg_with_exif(path, rgb, focal_mm: float = 35.0) -> None:
    """Write a JPEG with the 35 mm equivalent focal length in EXIF."""
    from PIL import Image

    rgb = np.clip(rgb, 0, 255).astype(np.uint8)
    im = Image.fromarray(rgb)
    exif = im.getexif()
    exif[271] = "Ultragrametry"          # Make
    exif[272] = "Synthetic Camera"       # Model
    exif[37386] = float(focal_mm)        # FocalLength
    exif[41989] = int(round(focal_mm))   # FocalLengthIn35mmFilm
    exif[40962] = int(rgb.shape[1])
    exif[40963] = int(rgb.shape[0])
    im.save(str(path), quality=93, exif=exif.tobytes(), subsampling=0)


# ----------------------------------------------------------------------------
# PLY / OBJ
# ----------------------------------------------------------------------------

def write_ply(
    path: str | os.PathLike,
    points: np.ndarray,
    colors: np.ndarray | None = None,
    normals: np.ndarray | None = None,
    faces: np.ndarray | None = None,
    comments: list[str] | None = None,
) -> int:
    """Write a binary little-endian PLY. Returns the number of vertices."""
    points = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    n = len(points)
    if colors is not None:
        colors = np.clip(np.asarray(colors), 0, 255).astype(np.uint8).reshape(-1, 3)
        if len(colors) != n:
            colors = None
    if normals is not None:
        normals = np.asarray(normals, dtype=np.float32).reshape(-1, 3)
        if len(normals) != n:
            normals = None
    if faces is not None:
        faces = np.asarray(faces, dtype=np.int32).reshape(-1, 3)
        faces = faces[(faces >= 0).all(axis=1) & (faces < n).all(axis=1)]

    has_color = colors is not None
    has_norm = normals is not None
    header = ["ply", "format binary_little_endian 1.0"]
    if comments:
        header += [f"comment {c}" for c in comments]
    header.append(f"element vertex {n}")
    header += ["property float x", "property float y", "property float z"]
    if has_norm:
        header += ["property float nx", "property float ny", "property float nz"]
    if has_color:
        header += ["property uchar red", "property uchar green", "property uchar blue"]
    if faces is not None and len(faces):
        header.append(f"element face {len(faces)}")
        header.append("property list uchar int vertex_indices")
    header.append("end_header")
    header_bytes = ("\n".join(header) + "\n").encode("ascii")

    # one interleaved record per vertex, in the order of the header
    fields = [("x", "<f4"), ("y", "<f4"), ("z", "<f4")]
    if has_norm:
        fields += [("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4")]
    if has_color:
        fields += [("red", "u1"), ("green", "u1"), ("blue", "u1")]
    with open(path, "wb") as f:
        f.write(header_bytes)
        buf = np.empty(n, dtype=fields)
        buf["x"], buf["y"], buf["z"] = points[:, 0], points[:, 1], points[:, 2]
        if has_norm:
            buf["nx"], buf["ny"], buf["nz"] = normals[:, 0], normals[:, 1], normals[:, 2]
        if has_color:
            buf["red"], buf["green"], buf["blue"] = colors[:, 0], colors[:, 1], colors[:, 2]
        f.write(buf.tobytes())
        if faces is not None and len(faces):
            fbuf = np.empty(len(faces), dtype=[("k", "u1"), ("a", "<i4"), ("b", "<i4"), ("c", "<i4")])
            fbuf["k"] = 3
            fbuf["a"], fbuf["b"], fbuf["c"] = faces[:, 0], faces[:, 1], faces[:, 2]
            f.write(fbuf.tobytes())
    return n


def write_obj(path, points, colors=None, faces=None) -> None:
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    with open(path, "w", encoding="utf-8") as f:
        f.write("# Ultragrametry mesh\n")
        if colors is not None:
            colors = np.asarray(colors).reshape(-1, 3)
            for p, c in zip(points, colors):
                f.write("v %.6f %.6f %.6f %.4f %.4f %.4f\n" % (
                    p[0], p[1], p[2], c[0] / 255.0, c[1] / 255.0, c[2] / 255.0))
        else:
            for p in points:
                f.write("v %.6f %.6f %.6f\n" % (p[0], p[1], p[2]))
        if faces is not None:
            for a, b, c in np.asarray(faces, dtype=np.int64):
                f.write(f"f {a+1} {b+1} {c+1}\n")


def read_ply_points(path):
    """Read the vertices of an ASCII or binary little-endian PLY."""
    with open(path, "rb") as f:
        data = f.read()
    end = data.find(b"end_header")
    if end < 0:
        raise IOError("not a PLY file")
    header = data[:end].decode("ascii", "replace").splitlines()
    body = data[data.find(b"\n", end) + 1:]
    n = 0
    fmt = None
    props = []
    in_vertex = False
    for line in header:
        t = line.split()
        if not t:
            continue
        if t[0] == "format":
            fmt = t[1]
        elif t[0] == "element":
            in_vertex = t[1] == "vertex"
            if in_vertex:
                n = int(t[2])
        elif t[0] == "property" and in_vertex:
            props.append(t[1:])
    if fmt == "ascii":
        rows = body.decode("ascii", "replace").split("\n")[1:1 + n]
        out = np.array([[float(v) for v in r.split()[:3]] for r in rows if r.strip()])
        return out
    types = {"float": "<f4", "double": "<f8", "uchar": "u1", "char": "i1",
             "uint": "<u4", "int": "<i4", "short": "<i2", "ushort": "<u2"}
    dtype = np.dtype([(f"p{i}", np.dtype(types[p[-2]])) for i, p in enumerate(props)])
    rec = np.frombuffer(body, count=n, dtype=dtype)
    return np.stack([rec["p0"], rec["p1"], rec["p2"]], axis=1).astype(np.float64)


# ----------------------------------------------------------------------------
# GeoTIFF (single band float32) and world files
# ----------------------------------------------------------------------------

def write_geotiff(
    path,
    array: np.ndarray,
    origin_x: float,
    origin_y: float,
    pixel_size: float,
    nodata: float = -9999.0,
) -> None:
    """Write a minimal georeferenced float32 GeoTIFF (north-up)."""
    arr = np.asarray(array, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError("write_geotiff expects a 2-D array")
    h, w = arr.shape
    data = np.ascontiguousarray(arr[::-1], dtype="<f4").tobytes()  # north-up rows

    entries: list[tuple[int, int, int, bytes]] = []
    entries.append((256, 4, 1, struct.pack("<I", w)))
    entries.append((257, 4, 1, struct.pack("<I", h)))
    entries.append((258, 3, 1, struct.pack("<H", 32)))
    entries.append((259, 3, 1, struct.pack("<H", 1)))
    entries.append((262, 3, 1, struct.pack("<H", 1)))
    # 273 StripOffsets is patched after we know the data offset
    entries.append((273, 4, 1, b"\x00\x00\x00\x00"))
    entries.append((277, 3, 1, struct.pack("<H", 1)))
    entries.append((278, 4, 1, struct.pack("<I", h)))
    entries.append((279, 4, 1, struct.pack("<I", len(data))))
    entries.append((284, 3, 1, struct.pack("<H", 1)))
    entries.append((339, 3, 1, struct.pack("<H", 3)))
    entries.append((33550, 12, 3, struct.pack("<3d", pixel_size, pixel_size, 0.0)))
    entries.append((33922, 12, 6, struct.pack("<6d", 0.0, 0.0, 0.0,
                                              origin_x, origin_y + arr.shape[0] * pixel_size, 0.0)))
    geokeys = [
        1, 1, 0, 4,
        1024, 0, 1, 32767,   # GTModelType = user defined
        1025, 0, 1, 1,       # GTRasterType = PixelIsArea
        3072, 0, 1, 32767,   # ProjectedCSType = user defined
        3076, 0, 1, 9001,    # ProjLinearUnits = metre
    ]
    entries.append((34735, 3, len(geokeys), struct.pack(f"<{len(geokeys)}H", *geokeys)))
    nod = b"|".join([str(nodata).encode(), b"\x00"])
    entries.append((42113, 2, len(nod), nod))
    entries.sort(key=lambda e: e[0])

    ifd_offset = 8
    n_entries = len(entries)
    data_start = ifd_offset + 2 + 12 * n_entries + 4
    # place out-of-line values after the IFD
    out_vals = bytearray()
    val_pos = {}
    for idx, (tag, typ, cnt, raw) in enumerate(entries):
        if len(raw) <= 4:
            continue
        val_pos[tag] = data_start + len(out_vals)
        out_vals += raw
        if len(out_vals) % 2:
            out_vals += b"\x00"
    strip_offset = data_start + len(out_vals)
    if strip_offset % 2:
        strip_offset += 1

    with open(path, "wb") as f:
        f.write(b"II")
        f.write(struct.pack("<H", 42))
        f.write(struct.pack("<I", ifd_offset))
        f.write(struct.pack("<H", n_entries))
        for tag, typ, cnt, raw in entries:
            if tag == 273:
                raw = struct.pack("<I", strip_offset)
            if len(raw) <= 4:
                value = raw + b"\x00" * (4 - len(raw))
                f.write(struct.pack("<HHI", tag, typ, cnt) + value)
            else:
                f.write(struct.pack("<HHI", tag, typ, cnt) + struct.pack("<I", val_pos[tag]))
        f.write(struct.pack("<I", 0))
        f.write(bytes(out_vals))
        if f.tell() < strip_offset:
            f.write(b"\x00" * (strip_offset - f.tell()))
        f.write(data)


def write_world_file(path, origin_x, origin_y, pixel_size, width, height) -> None:
    """ESRI world file (.pgw/.tfw) for a north-up image."""
    # pixel size, rotation terms, then centre of the top-left pixel
    xt = origin_x
    yt = origin_y + height * pixel_size
    content = f"{pixel_size:.10f}\n0.0\n0.0\n{-pixel_size:.10f}\n{xt:.6f}\n{yt:.6f}\n"
    Path(path).write_text(content, encoding="utf-8")


# ----------------------------------------------------------------------------
# JSON / misc
# ----------------------------------------------------------------------------

class NumpyEncoder(json.JSONEncoder):
    def default(self, o):
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.bool_,)):
            return bool(o)
        return super().default(o)


def write_json(path, obj) -> None:
    Path(path).write_text(json.dumps(obj, indent=2, cls=NumpyEncoder), encoding="utf-8")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def human_size(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{int(n)} B"
        n /= 1024.0
    return f"{n:.1f} GB"


def list_images(folder: str | os.PathLike) -> list[Path]:
    exts = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}
    p = Path(folder)
    if not p.exists():
        return []
    return sorted([f for f in p.iterdir() if f.is_file() and f.suffix.lower() in exts])


def image_size(path) -> tuple[int, int]:
    """(width, height) from the image header without full decoding."""
    from PIL import Image

    with Image.open(path) as im:
        return int(im.width), int(im.height)


def fmt_seconds(sec: float) -> str:
    if not math.isfinite(sec):
        return "-"
    if sec < 60:
        return f"{sec:.1f}s"
    m, s = divmod(sec, 60)
    return f"{int(m)}m {s:.0f}s"
