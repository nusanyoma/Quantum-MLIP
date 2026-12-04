"""Filesystem paths shared by all scripts: DATA_DIR, MODEL_DIR, RESULTS_DIR.

Resolved relative to the repository root (two levels above this file), so
scripts work regardless of the current working directory.
"""
import os
import pathlib

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
# QNNP_MODEL_DIR / QNNP_RESULTS_DIR override the output locations (e.g. smoke tests)
MODEL_DIR = pathlib.Path(os.environ.get("QNNP_MODEL_DIR", PROJECT_ROOT / "model"))
RESULTS_DIR = pathlib.Path(os.environ.get("QNNP_RESULTS_DIR", PROJECT_ROOT / "results"))

# ANI-1x energies + forces (force training, see 04_force_training/)
ANI1X_H5 = DATA_DIR / "ani1x-release.h5"
ANI1X_CACHE = DATA_DIR / "ani1x_ef_cache.npz"
# D1-D4 test conformers only (shipped with the assets): enough for evaluate.py and 05_shot_noise/
ANI1X_TEST_CACHE = DATA_DIR / "ani1x_ef_cache_test_D1-4.npz"
