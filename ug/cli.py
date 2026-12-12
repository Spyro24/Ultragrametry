"""Command line interface for Ultragrametry."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _print(stage: str, message: str, fraction: float = 0.0) -> None:
    bar = ""
    if fraction:
        n = int(round(fraction * 24))
        bar = " [" + "#" * n + "." * (24 - n) + "]"
    print(f"{stage:>10}{bar} {message}", flush=True)


def cmd_run(args) -> int:
    from .pipeline import PipelineConfig, run

    cfg = PipelineConfig(quality=args.quality, focal_px=args.focal,
                         max_images=args.max_images,
                         self_calibrate=not args.no_selfcal,
                         run_dense=not args.no_dense,
                         run_ortho=not args.no_ortho,
                         run_dfm=not args.no_dfm,
                         evaluate=not args.no_eval,
                         threads=args.threads, gpu=args.gpu,
                         marker_size=args.marker_size,
                         marker_dict=args.marker_dict,
                         stereo_distance=args.stereo_distance,
                         hints_path=args.hints)
    try:
        report = run(args.images, args.out, cfg,
                     progress_cb=None if args.quiet else _print)
    except (ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}")
        return 2
    print()
    _summary(report)
    return 0


def _summary(report: dict) -> None:
    s = report.get("sfm", {})
    print("REPORT")
    print(f"  images           {report.get('images')}")
    print(f"  cameras          {s.get('registered')}/{s.get('images')}")
    print(f"  sparse points    {s.get('points')}")
    print(f"  reprojection     rms {s.get('reproj_rms_px')} px, median {s.get('reproj_median_px')} px")
    print(f"  focal / k1       {s.get('focal_px')} px / {s.get('k1')}")
    if s.get("markers"):
        m = s["markers"]
        scale = m.get("scale")
        print(f"  ArUco markers    {m.get('markers')} in {m.get('images')} images, "
              f"scale {scale if scale else 'not fixed'}")
    if s.get("stereo"):
        st = s["stereo"]
        scale = st.get("scale")
        print(f"  stereo pairs     {st.get('pairs_registered')}/{st.get('pairs')} solved, "
              f"distance {st.get('distance_m')} m, scale {scale if scale else 'not fixed'}")
    if report.get("dense"):
        d = report["dense"]
        print(f"  dense points     {d.get('points')}")
        print(f"  mesh             {d.get('mesh_triangles')} triangles")
        print(f"  valid pixels     {d.get('valid_fraction', 0) * 100:.0f}%")
    if report.get("orthophoto"):
        o = report["orthophoto"]
        print(f"  orthophoto       {o.get('size')} @ {o.get('gsd'):.4f} m, coverage {o.get('coverage', 0) * 100:.0f}%")
    if report.get("accuracy"):
        a = report["accuracy"]
        if "poses" in a:
            p = a["poses"]
            print(f"  pose error       median {p['position_median_m']:.3f} m / {p['rotation_median_deg']:.2f} deg")
        if "cloud" in a:
            c = a["cloud"]
            print(f"  cloud accuracy   median {c['accuracy_median_m']:.3f} m, completeness {c['completeness'] * 100:.0f}%")
        if "orthophoto" in a and "ncc_intensity" in a["orthophoto"]:
            o = a["orthophoto"]
            print(f"  ortho NCC        intensity {o['ncc_intensity']:.3f}, gradient {o['ncc_gradient']:.3f}")
    print(f"  total time       {report.get('seconds')} s")
    print(f"  report           {Path('report.json')}")


def cmd_demo(args) -> int:
    from .synthetic import generate_dataset
    from .pipeline import PipelineConfig, run

    out = Path(args.out) / "dataset"
    if args.regen or not (out / "images").exists():
        print(f"generating synthetic test field in {out} ({args.views} views) ...")
        generate_dataset(out, n_views=args.views, width=args.width, height=args.height,
                         seed=args.seed, verbose=None)
        print("done")
    if args.no_run:
        return 0
    cfg = PipelineConfig(quality=args.quality, threads=args.threads, gpu=args.gpu)
    report = run(out / "images", Path(args.out) / "results", cfg, progress_cb=_print)
    print()
    _summary(report)
    return 0


def cmd_serve(args) -> int:
    from . import server
    server.serve(host=args.host, port=args.port, root=args.root)
    return 0


def cmd_selftest(args) -> int:
    """Tiny end-to-end test: render a scene, reconstruct it, check accuracy."""
    import tempfile

    from .synthetic import generate_dataset
    from .pipeline import PipelineConfig, run

    tmp = Path(tempfile.mkdtemp(prefix="ug_selftest_"))
    print(f"selftest workspace {tmp}")
    gt = generate_dataset(tmp / "data", n_views=args.views, width=512, height=384,
                          seed=5, extent=11.0, gsd=0.05, verbose=None)
    cfg = PipelineConfig(quality="fast", threads=args.threads, run_dfm=False,
                         gpu=args.gpu)
    report = run(tmp / "data" / "images", tmp / "out", cfg, progress_cb=_print)
    s = report["sfm"]
    a = report.get("accuracy", {})
    ok = True
    checks = [
        ("cameras", s.get("registered", 0) >= max(3, int(0.6 * args.views))),
        ("reprojection", s.get("reproj_median_px", 99) < 1.5),
        ("ground truth", "poses" in a),
    ]
    if "poses" in a:
        checks.append(("pose error", a["poses"]["position_median_m"] < 0.4))
    if "cloud" in a:
        checks.append(("cloud accuracy", a["cloud"]["accuracy_median_m"] < 0.5))
    for name, passed in checks:
        print(f"  {'PASS' if passed else 'FAIL'}  {name}")
        ok = ok and passed
    print("SELFTEST", "PASSED" if ok else "FAILED")
    return 0 if ok else 1


def cmd_gpu(args) -> int:
    """Show the CUDA backend state and compare the kernels with the CPU."""
    from . import gpu

    rep = gpu.verify()
    print(f"device     : {rep.get('device') or '-'}")
    print(f"backend    : {'gpu' if rep.get('used') else 'cpu'}")
    print(f"mode       : {rep.get('mode')}")
    print(f"kernels    : {', '.join(rep.get('kernels') or []) or '-'}")
    if not rep.get("used"):
        print(f"reason     : {rep.get('reason')}")
        return 0
    print(f"build      : {rep['build_seconds']:.2f} s")
    print(f"desc match : best {rep['match_same_best'] * 100:.1f}% / second "
          f"{rep['match_same_second'] * 100:.1f}% identical to OpenCV, "
          f"max dist error {rep['match_max_dist_err']:.1e}")
    if rep.get("ncc_p95_err") is not None:
        print(f"ncc volume : p95 error {rep['ncc_p95_err']:.2e}, "
              f"agreement {rep['ncc_agreement'] * 100:.1f}%")
    if rep.get("maps_p95_err") is not None:
        print(f"ncc maps   : p95 error {rep['maps_p95_err']:.2e} against cv2.remap")
    if rep.get("refine_p95_err") is not None:
        print(f"ncc refine : p95 error {rep['refine_p95_err']:.2e} against maps + ncc_maps")
    if rep.get("ortho_agree") is not None:
        print(f"ortho      : mask {rep['ortho_agree'] * 100:.1f}% identical to the cpu path, "
              f"rgb mae {rep['ortho_mae']:.2f}")
    return 0


def cmd_info(args) -> int:
    """Print information about a produced reconstruction."""
    from .io_utils import read_json

    p = Path(args.project)
    report = read_json(p / "report.json") if (p / "report.json").exists() else {}
    for k in ("images", "image_size", "quality", "seconds"):
        if k in report:
            print(f"{k:>12}: {report[k]}")
    for sect in ("sfm", "dense", "orthophoto", "accuracy"):
        if report.get(sect):
            print(f"{sect}:")
            print(json.dumps(report[sect], indent=2))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="ultragrametry",
        description="Ultragrametry - structure from motion and dense "
                    "multi-view stereo photogrammetry from images.")
    sub = ap.add_subparsers(dest="cmd")

    p = sub.add_parser("run", help="reconstruct a folder of images")
    p.add_argument("images", help="folder with overlapping images")
    p.add_argument("-o", "--out", default="results", help="output folder")
    p.add_argument("--quality", default="high", choices=["fast", "balanced", "high", "ultra"])
    p.add_argument("--focal", type=float, default=None, help="initial focal length in pixels")
    p.add_argument("--max-images", type=int, default=None)
    p.add_argument("--threads", type=int, default=0,
                   help="worker threads (0 = all cores, up to 16)")
    p.add_argument("--no-dense", action="store_true")
    p.add_argument("--no-ortho", action="store_true")
    p.add_argument("--no-dfm", action="store_true")
    p.add_argument("--no-eval", action="store_true")
    p.add_argument("--no-selfcal", action="store_true")
    p.add_argument("--gpu", default="auto", choices=["auto", "on", "off"],
                   help="CUDA backend: auto (default), on (require) or off")
    p.add_argument("--hints", default=None, metavar="FILE",
                   help="object hints JSON (default: hints.json next to the images)")
    p.add_argument("--marker-size", type=float, default=0.0, metavar="M",
                   help="ArUco marker side length in metres (0 = no markers)")
    from .aruco import DICTS
    p.add_argument("--marker-dict", default="DICT_4X4_50", choices=list(DICTS),
                   help="ArUco dictionary of the printed markers (default DICT_4X4_50)")
    p.add_argument("--stereo-distance", type=float, default=0.0, metavar="M",
                   help="distance between the L and R cameras in metres; needs "
                        "names that end in _L and _R (0 = off)")
    p.add_argument("--quiet", action="store_true")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("demo", help="generate a synthetic test field and reconstruct it")
    p.add_argument("-o", "--out", default="demo")
    p.add_argument("--views", type=int, default=24)
    p.add_argument("--width", type=int, default=768)
    p.add_argument("--height", type=int, default=576)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--quality", default="high")
    p.add_argument("--threads", type=int, default=0,
                   help="worker threads (0 = all cores, up to 16)")
    p.add_argument("--regen", action="store_true")
    p.add_argument("--no-run", action="store_true")
    p.add_argument("--gpu", default="auto", choices=["auto", "on", "off"])
    p.set_defaults(func=cmd_demo)

    p = sub.add_parser("serve", help="start the web application")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--root", default=".")
    p.set_defaults(func=cmd_serve)

    p = sub.add_parser("selftest", help="run a small end-to-end reconstruction test")
    p.add_argument("--views", type=int, default=20)
    p.add_argument("--threads", type=int, default=0,
                   help="worker threads (0 = all cores, up to 16)")
    p.add_argument("--gpu", default="auto", choices=["auto", "on", "off"])
    p.set_defaults(func=cmd_selftest)

    p = sub.add_parser("info", help="summarise a reconstruction folder")
    p.add_argument("project")
    p.set_defaults(func=cmd_info)

    p = sub.add_parser("gpu", help="check the CUDA kernels against the CPU")
    p.set_defaults(func=cmd_gpu)

    args = ap.parse_args(argv)
    if not getattr(args, "cmd", None):
        ap.print_help()
        return 1
    return args.func(args)
