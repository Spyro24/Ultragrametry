"""Ultragrametry - a compact, self-contained photogrammetry engine.

The package implements a complete structure-from-motion and dense
multi-view-stereo pipeline:

* analytical photogrammetry (pinhole + Brown-Conrady camera model,
  collinearity equations, self-calibration),
* SIFT feature extraction and robust matching,
* incremental Structure from Motion with sparse bundle adjustment,
* multi-view stereo by hierarchical plane-sweep dense matching,
* depth-from-motion through dense optical flow triangulation,
* DSM generation and true-orthophoto mosaicking.

Only numpy, scipy and OpenCV are required.
"""

__version__ = "1.0.0"
