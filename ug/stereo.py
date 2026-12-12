"""Stereo photo pairs: L/R file names and the camera distance.

A stereo camera writes one image from its left lens and one from its right
lens.  The file names end with ``_L`` and ``_R`` in any case, for example
``IMG_0055_L.jpg`` and ``IMG_0055_R.jpg``.  The distance between the two
lenses is a known length, so the reconstruction gets a metric scale without
markers or ground control points.

The module only reads names and camera centers; the SfM stage calls
:func:`require_pairs` before the work starts and :func:`baselines` after the
adjustment.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

# a real stereo rig is never wider than this, and a wrong number is caught
MAX_DISTANCE_M = 100.0


class StereoError(ValueError):
    """The stereo set (names or distance) is not usable."""


def check_distance(distance: float) -> float:
    """Validate a camera distance in metres and return it as a float."""
    try:
        d = float(distance)
    except (TypeError, ValueError):
        raise StereoError("the stereo camera distance must be a number in metres") from None
    if not (0.0 <= d <= MAX_DISTANCE_M):
        raise StereoError(
            f"the stereo camera distance must be between 0 and {MAX_DISTANCE_M:g} m")
    return d


def _split(name: str) -> tuple[str, str | None]:
    """Base name and side of one file name ('photo_L.jpg' -> 'photo', 'l')."""
    stem = Path(str(name)).stem
    low = stem.lower()
    if low.endswith("_l") or low.endswith("_r"):
        return stem[:-2], low[-1]
    return stem, None


def pairs_from_names(names) -> tuple[list[tuple[int, int, str]], list[str], list[str], list[str]]:
    """Find stereo pairs in a list of file names.

    Returns ``(pairs, names_without_side, names_without_partner,
    names_with_repeated_side)``.  Each pair is ``(left_index, right_index,
    base_name)``.  Base names match without case, so ``Foto_L.JPG`` and
    ``foto_r.jpg`` are one pair.  A second file with the same base and the
    same side belongs to no pair and is reported.
    """
    groups: dict[str, dict[str, int]] = {}
    display: dict[str, str] = {}
    off: list[str] = []
    repeated: list[str] = []
    for i, name in enumerate(names):
        base, side = _split(name)
        if side is None:
            off.append(Path(str(name)).name)
            continue
        key = base.casefold()
        sides = groups.setdefault(key, {})
        display.setdefault(key, base)
        if side in sides:
            repeated.append(Path(str(name)).name)
            continue
        sides[side] = i
    pairs = [(g["l"], g["r"], display[key]) for key, g in groups.items()
             if "l" in g and "r" in g]
    incomplete = [display[key] for key, g in groups.items() if len(g) < 2]
    pairs.sort(key=lambda p: min(p[0], p[1]))
    return pairs, off, incomplete, repeated


def require_pairs(names) -> list[tuple[int, int, str]]:
    """Return the pairs, or raise StereoError that names every bad file."""
    if len(names) < 2:
        raise StereoError("stereo mode needs at least one _L/_R image pair")
    pairs, off, incomplete, repeated = pairs_from_names(names)
    if off or incomplete or repeated or not pairs:
        parts = []
        if off:
            shown = ", ".join(off[:6]) + (" ..." if len(off) > 6 else "")
            parts.append(f"{len(off)} image(s) do not end with _L or _R: {shown}")
        if incomplete:
            shown = ", ".join(incomplete[:6]) + (" ..." if len(incomplete) > 6 else "")
            parts.append(f"{len(incomplete)} name(s) have no matching other side: {shown}")
        if repeated:
            shown = ", ".join(repeated[:6]) + (" ..." if len(repeated) > 6 else "")
            parts.append(f"{len(repeated)} name(s) repeat a side of the same pair: {shown}")
        if not pairs:
            parts.append("no _L/_R pair found")
        raise StereoError("stereo mode: " + "; ".join(parts) +
                          ". Name the images like photo_L.jpg and photo_R.jpg")
    return pairs


def baselines(pairs, cameras) -> list[float]:
    """Reconstructed distance of every pair whose two cameras are solved."""
    out = []
    for i, j, _base in pairs:
        if i not in cameras or j not in cameras:
            continue
        d = float(np.linalg.norm(cameras[i].center - cameras[j].center))
        if np.isfinite(d) and d > 0:
            out.append(d)
    return out
