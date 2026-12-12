# Ultragrametry

A complete photogrammetry workbench in Python: turn a folder of overlapping
photographs into camera poses, a dense 3-D point cloud, a textured mesh, an
orthophoto and a digital surface model.

Everything is implemented in this repository: feature extraction, matching,
structure from motion, bundle adjustment, dense multi-view stereo,
orthorectification, depth from motion, and a self-contained browser viewer.

## Install

```
pip install -r requirements.txt
```

Requirements: Python 3.10+, NumPy, SciPy, OpenCV (with SIFT). No web framework,
no CDN, no external service.

## Quick start

```
# 1. render a synthetic village (24 views, ground truth) and reconstruct it
python3 -m ug demo -o demo

# 2. reconstruct your own images
python3 -m ug run path/to/images -o results/myset --quality high

# 3. open the workbench in a browser
python3 -m ug serve --port 8765
#    http://127.0.0.1:8765

# or start the server and open the page in one step
./start.sh          # port 8765, or the next free port
```

`python3 -m ug selftest` runs a small end-to-end test with checks.

## Pipeline

| stage | method |
| --- | --- |
| features | SIFT (OpenCV), root-SIFT descriptors, near-duplicate suppression |
| matching | brute force + Lowe ratio, mutual check, MAGSAC fundamental/essential matrix, epipolar-guided patch-NCC pass; pairs with 8-19 inliers stay as weak links |
| tracks | union-find tracks with one-feature-per-image and reprojection consistency tests |
| markers (optional) | ArUco detection, corners as precise tie points, extra image links, metric scale from the printed side length |
| stereo (optional) | `_L`/`_R` photo pairs; the known camera distance fixes the metric scale after the adjustment |
| initial pair | best-parallax pair in the largest strongly connected group (2 deg preferred, 1 deg floor) |
| registration | EPnP + RANSAC; a weak view is added only when it fits the model at the seed object depth with 10+ spread inliers |
| triangulation | multi-view DLT refined by Gauss-Newton; pair-wise triangulation keeps the model connected |
| bundle adjustment | sparse Levenberg-Marquardt with Schur complement, Huber loss, shared pinhole + k1 model, priors |
| dense MVS | two-scale plane sweep in inverse depth, slanted-plane 5-point refinement, per-pixel refinement, colour exposure match, confidence-weighted fusion, left-right check, median filter |
| mesh | wall: one vertex per dense point, triangles to the nearest neighbours; solid: sealed voxel volume, surface nets |
| orthophoto | DSM rasterisation, per-image z-buffer visibility, incidence/range/border weighting, blended colours |
| depth from motion | DIS optical flow forward-backward check + ray intersection |
| accuracy | similarity alignment to ground truth, pose error, cloud accuracy/completeness, ortho NCC, DSM RMSE |

## Input

* JPEG or PNG images of one static scene, taken from several positions.
* At least 60-80% overlap between consecutive views; 15-30 degrees apart works well.
* The same image size for all views.
* EXIF focal length (`FocalLengthIn35mmFilm`) improves the result; otherwise use `--focal`.

The model has an arbitrary **scale** and origin (as in all monocular
photogrammetry). Heights and distances in the products are in model units
unless ground control points are available. The pipeline rotates the model so
the camera ring is horizontal (z up) before it builds the DSM and orthophoto.

## Output

```
results/myset/
  report.json            all statistics and accuracy figures
  log.txt                progress log
  sparse/points.ply      sparse SfM cloud with colours
  sparse/cameras.json    poses and intrinsics
  sparse/sfm.json        full model (observations, tracks, statistics)
  dense/cloud.ply        dense MVS cloud with normals
  dense/mesh.ply/.obj    textured surface mesh
  dense/dfm_cloud.ply    cloud from depth-from-motion
  ortho/orthophoto.png   true orthophoto (+ .pgw world file)
  ortho/dsm.tif          DSM as 32-bit GeoTIFF (+ .tfw)
  ortho/hillshade.png    shaded relief
  ortho/dsm.png          DSM in colour
```

The GeoTIFF and world files use the model frame; set the origin and scale
with any GIS tool if you need a georeferenced product.

## Quality presets

| preset | SfM features | MVS width | ortho pixels | typical use |
| --- | --- | --- | --- | --- |
| fast | 4000 | 800 | 1200 | preview |
| balanced | 6000 | 1100 | 1600 | default work |
| high | 8000 | 1400 | 2000 | final model |
| ultra | 12000 | 1800 | 2800 | small scenes, slow |

## Measured accuracy

The synthetic `scene24` set (24 views around a textured village, 768x576,
noise, blur, JPEG) gives, at preset `balanced`:

* 24 / 24 cameras registered
* reprojection RMS 0.57 px (median 0.30 px)
* recovered focal length 747.1 px (true 746.7), k1 -0.0208 (true -0.022)
* camera position error 0.03 m (median), rotation error 0.11 deg
* dense cloud: about 760k points, 293k triangles; accuracy 0.070 m median,
  83% completeness against the reference surface
* orthophoto: 1600 x 1593 px, 0.0024 model units per pixel, 47.6% direct
  photographic coverage (gaps filled by inpainting), NCC 0.13 against the
  reference orthophoto (the reference uses a different illumination model)
* depth from motion: 69k points at 15.6% dense-flow validity on the best of
  the three closest view pairs
* total time 95 s with the GPU kernels, 193 s on the CPU, on 16 cores at
  preset `balanced` (timings move with machine load; the runs were back to
  back, see the GPU section)

These numbers come from `report.json`; a new run writes its own.

## Commands

```
python3 -m ug run IMAGES -o OUT [--quality fast|balanced|high|ultra]
                        [--focal PX] [--max-images N] [--threads N]
                        [--hints FILE] [--marker-size M] [--marker-dict NAME]
                        [--stereo-distance M]
                        [--no-dense] [--no-ortho] [--no-dfm] [--no-eval]
                        [--no-selfcal]
python3 -m ug demo  [-o demo] [--views 24] [--regen]
python3 -m ug serve [--host 127.0.0.1] [--port 8765]
python3 -m ug selftest [--views 20] [--gpu auto|on|off]
python3 -m ug gpu
python3 -m ug info results/myset
```

`--threads 0` (the default) uses all cores, up to 16. The dense stage uses at
most 8 worker views, because more views in flight only contend for one GPU.

Both stages check the free memory before they start. SIFT on a 7 MP photo
needs about 1.8 GB, so the number of feature threads and depth threads goes
down when memory is low; the log shows a `memory guard` line when that happens.
The dense stage merges each view into the shared voxel grid as it arrives, so
it does not hold the full raw cloud. On very large sets the mesh stride grows
to keep the vertex count bounded, and the log says so.
Above 64 images the matcher does not try every pair: it matches near frames in
file order (+/-4) and the 10 most similar views by a global descriptor. A
200-photo set gave 2,061 candidate pairs instead of 19,900, and 696 of them
verified. Large sets also bundle-adjust after every fourth registration; the
final tight adjustment is unchanged.

Pairs with 8-19 verified inliers are **weak links**. They can register a view
or extend its points, but they never seed the model and never build the
feature tracks. The seed is taken from the largest group of strong pairs. It
prefers a pair with at least 2 degrees of parallax and never seeds below 1
degree unless the set has no such pair, so the depth of the model is not a
guess. A weak view is accepted only
when its pose fits at least ten existing 3D points that spread across the
image and sit at the seed's object depth (0.35-2.8 times that depth). A view
that would put the same object at a different scale stays unused: adding it
would duplicate the model at a second size. The log shows the strong and weak
pair counts, the rejected weak poses and every image that stays unregistered.

After the final adjustment a point that sits far outside every camera is
dropped from the sparse model, even when it reprojects well: a pair with a
small baseline can place such a point. The dense stage takes its voxel and its
depth range from the cameras and the near points, so the far tail cannot
stretch the cloud, the DSM or the orthophoto.

## ArUco markers (optional)

Markers give the reconstruction a known size. Give the side length of the
markers you printed, in metres, and the dictionary you printed them with.
The SfM stage then detects the markers in every image, adds the four corners
of each marker as precise tie points, and links image pairs that share a
marker. At the end, the median marker side length converts the arbitrary
model scale to metres. The dense cloud, the mesh and the orthophoto then
come out in metres too.

* command line: `--marker-size 0.1 --marker-dict DICT_4X4_50`
* browser: Options -> ArUco size (m); leave the field empty for no markers
* images without a detected marker keep the normal SIFT path, so a mixed
  set needs no special handling
* two shared markers are enough to verify an image pair that SIFT alone
  could not match; one shared marker still adds tie points
* the scale needs at least one marker with all four corners in two or more
  images; the median over all measured sides rejects odd detections
* the scale is refused when the measured sides disagree by more than 10%
* a marker id must be unique on every physical marker; two different
  markers with the same id mix their corners and give a wrong scale
* the dictionary must match the printed markers; an unknown name stops the
  run with a clear error, and the supported names are listed in
  `ug/aruco.py` (`ug.aruco.DICTS`)

A 16-view synthetic test with three 1 m markers registered all 16 cameras
and gave camera baselines within 0.2% of ground truth (ratios 0.9987 to
1.0016). The same scene without markers reconstructs at an arbitrary scale.
On a photo set without markers the option changes nothing, the run still
works, and the report lists 0 markers and no scale.

## Stereo photos (optional)

A stereo camera takes two photos at the same moment, one from the left lens
and one from the right lens. Name the files so that they end in `_L` and `_R`
before the extension, in any case, for example `IMG_0055_L.jpg` and
`IMG_0055_R.jpg`. Give the distance between the two lenses in metres.

* command line: `--stereo-distance 0.12`
* browser: Options -> stereo photos, then the camera distance in metres
* every loaded image needs a side and a matching partner; a missing or
  extra name stops the run with an error that lists the files
* after the adjustment, the SfM stage measures the reconstructed distance
  between the two cameras of every pair and takes the median
* the median converts the model to metres, so the dense cloud, the mesh and
  the orthophoto come out in metres; the pair baselines must agree within 10%
* if the ArUco markers already fixed the scale, the markers win and the
  stereo block reports how well the two scales agree
* one L/R pair is enough for a scale, but more pairs make it more reliable
* with stereo off, the names and the distance are not used

## Object hints (optional, batch)

The camera solver normally links images by matching all their features. Some
sets have one object that is easy to find in several photos while the rest of
the overlap is weak, or the photos are not in capture order. You can mark that
object before the run:

1. Upload or select an image set.
2. Press **Mark objects** in the *Object hints* panel.
3. Type a name, drag a box around the object, and press **Save box** (or Enter).
4. The name clears and the photo stays open. Draw the next box on the same
   photo and give it a new name. Repeat for every box on that photo.
5. Press **next** and mark the same object with the same name in at least one
   more photo.
6. Press **Done**, then **Run reconstruction**.

One name is one object, and one name has one box per photo. Use a new name for
another box. A name that is only in one photo is saved but not used; the panel
shows *needs 2*, and the report shows how many objects were used and skipped.

SfM detects extra SIFT features on an upscaled crop of every box. It matches
only the boxes that share a name, and verifies the matches with the essential
matrix. A pair that normal matching missed can be added when it has enough
inliers and is not a planar or low-parallax view; with 8-19 inliers it becomes
a weak link that helps registration but does not build the seed or the tracks.
New points on an existing pair are kept only when they agree with that pair's
own F matrix. The report
shows the hints, the objects used and skipped, extra features, region matches,
and the pairs that were added or extended.

The boxes are saved in `hints.json` next to the `images` folder. The command
line reads that file automatically. Use `--hints FILE` for another path. A box
must be in at least two loaded photos, at least 1% of the image and 8 pixels
wide and high. Use a textured object, keep the box tight, and use the same
name in every photo. Hints help the geometry; they do
not set the model scale. Use ArUco markers when you need metres.

The browser upload is now two steps: **Upload images** first, then mark hints
if you want, then **Run reconstruction**.

## Live camera mode

You can reconstruct while you move a camera. Open the workbench, press
**Start camera** in the *Live camera* panel and allow camera access for the
page. The browser sends four frames per second and every frame is stored.

* **Camera tracking**: each frame is matched against up to four camera views
  of the latest model. A pose fit (PnP) gives the camera position and adds
  new 3-D points from the matches. If the direct match fails, the frame is
  linked to the last tracked frame instead. The viewer shows new poses and
  points while you move.
* **Model updates**: frames whose view changed enough become keyframes. A
  worker rebuilds the sparse model from the newest 8 keyframes. A build
  takes about five to ten seconds on the test machine.
* **Stop**: one final pass rebuilds the scan from all stored frames (up to
  120; longer scans are sampled evenly). The final pass is refused when it
  finds fewer than half of the live model's cameras, so a good live model is
  never replaced by a much worse one.
* every frame stays in the run folder (`results/live-<date>-<time>`), with
  the point cloud, camera poses and report; frames that the tracker or the
  final model registered have a camera pose
* sparse only: no dense cloud, mesh, orthophoto or accuracy check
* the browser crops every frame to 960x720, so a phone rotation does not
  change the image size
* a scan holds at most 400 frames (100 seconds at four frames per second)
* move slowly and keep 60-80% overlap; a fast pan loses the tracker until
  the next model update, and the status line says so
* camera access needs `http://127.0.0.1` or `https://`; a page served over
  plain HTTP from another address has no camera
* one live session at a time

## GPU offload (custom kernels)

Five hand-written CUDA kernels move the hot loops to the GPU when an NVIDIA
device and `nvcc` are available. The source is `ug/cuda/ug_cuda.cu`;
`ug/gpu.py` compiles it once with `nvcc` (cached in
`~/.cache/ultragrametry/cuda`), probes it and calls it through `ctypes`, so
no CUDA python package is needed.

| kernel | work | GTX 970, 24 views |
|---|---|---|
| `desc_top2` | rootSIFT nearest + second neighbour per image pair (tiled distance matrix, warp top-2) | matching 19.8 s -> 6.2 s for 276 pairs |
| `ncc_planes` | plane-sweep ZNCC cost volume, 72 planes per call | 100-160 ms -> 20-28 ms per call; coarse sweep per view 1.8 s -> 0.4 s |
| `ncc_refine` | fused refinement: projects one view and evaluates the ZNCC for every depth step in a single kernel | refinement per view 17.2 s -> 1.8 s |
| `ortho_view` | ortho pixel projection, z-buffer visibility, incidence/range/border weight and bilinear colour sample | orthophoto 20.5 s -> 5.4 s |
| `ncc_maps` | per-pixel ZNCC through projection maps (verification only; the live fallback is the CPU path) | checked by `ug gpu` |

The kernels are checked against the CPU by `python3 -m ug gpu`: descriptor
matches are identical to OpenCV, the cost volumes agree to about 1e-6 for an
identity map and about 1e-2 on a shifted or strongly projective sample
(which mixes in OpenCV's fixed-point interpolation). The fused refine kernel
matches the two-step maps path to 3e-5 on a rotated, distorted pair, and the
ortho kernel gives the same visibility mask with an RGB error below 1 grey
level. SIFT, RANSAC, bundle adjustment, per-pixel depth fusion and meshing
stay on the CPU (sparse or irregular work).

The structure-from-motion stage also got faster: two-view triangulation now
runs as one vectorised solve per image pair, reprojection errors are computed
one camera at a time, and the incremental bundle adjustment stops at a looser
tolerance (a final tight adjustment follows). Registration of the 24 views
fell from 58 s to about 25 s, and the whole SfM stage from 78 s to 43 s.

Same machine, back-to-back runs of the 24-view scene:

| | GPU | CPU |
|---|---|---|
| total | 95 s | 193 s |
| SfM (CPU in both) | 50 s | 70 s |
| dense MVS | 28 s | 92 s |
| orthophoto | 5 s | 21 s |
| cloud accuracy | 0.070 m median, 83.2% complete | 0.084 m, 82.3% |

Totals move by up to about 40% when the machine is busy; compare the two
columns only when the runs are back to back. SfM runs on the CPU in both
columns, so its 50 vs 70 s is load, not the kernels. The descriptor kernel keeps an
`na x nb` float matrix in device memory (about 0.6 GB at 12k features per
image); if the allocation fails, that pair falls back to the CPU.
```
python3 -m ug run IMAGES -o OUT --gpu auto|on|off   # default auto
python3 -m ug gpu        # device, cache state, kernel-vs-CPU check
UG_GPU=off python3 -m ug run ...                    # force the CPU
```

`--gpu on` fails loudly when no device or compiler is present; `auto` (the
default) logs `gpu not used` and keeps the CPU paths. `report.json` has a
`gpu` block with the device name, the kernels and the call counts.

## Browser workbench

`ug/server.py` serves `web/` with the standard library only. The viewport is a
raw WebGL point-cloud renderer (no three.js): orbit/pan/zoom, camera frustums,
dense or sparse cloud, orthophoto, DSM and report tabs. The server can start a
reconstruction and streams live progress over Server-Sent Events.

## Layout

```
ug/camera.py     pinhole + radial model, poses, projection
ug/geo.py        rotations, triangulation, similarity fitting
ug/features.py   SIFT + rootSIFT
ug/matching.py   pair matching, geometric verification, tracks
ug/ba.py         sparse bundle adjustment
ug/sfm.py        incremental structure from motion
ug/mvs.py        dense multi-view stereo and meshing
ug/ortho.py      DSM, orthophoto, hillshade, GeoTIFF
ug/dfm.py        depth from motion
ug/metrics.py    ground-truth accuracy assessment
ug/synthetic.py  ray-traced test scenes with ground truth
ug/pipeline.py   presets and end-to-end products
ug/live.py       live camera session: frames in, growing sparse model out
ug/server.py     HTTP + SSE server for the viewer
web/             HTML, CSS, JavaScript and WebGL viewer
```

## Known limits

* One shared pinhole + k1 model for all images (no per-image intrinsics, no
  rolling shutter, no fisheye).
* Bundle adjustment is sparse Levenberg-Marquardt with a fixed round budget;
  very large sets may need more rounds for full convergence.
* The scale is arbitrary. Use a known distance or ground control points for
  metric products.
* Planar or textureless scenes and pure rotation reduce accuracy.
