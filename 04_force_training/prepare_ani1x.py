"""Convert data/ani1x-release.h5 into the ragged E+F cache used by all scripts.

The full cache (~2 GB, train/valid/test of all of ANI-1x) is needed for training. Evaluation
(evaluate.py) and 05_shot_noise/ only need the D1-D4 test conformers; ``--test-subset`` writes that
small cache (data/ani1x_ef_cache_test_D1-4.npz, the file shipped with the release assets) from the
full one. ``--skip-prepare`` only (re)writes the small cache from an existing full cache.
"""
import argparse

import numpy as np

import _bootstrap  # noqa: F401
from ani_transfer.ani1x import prepare_cache, export_test_subset, ANI1xDataset
from ani_transfer.paths import ANI1X_H5, ANI1X_CACHE, ANI1X_TEST_CACHE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--h5", default=str(ANI1X_H5))
    parser.add_argument("--out", default=str(ANI1X_CACHE))
    parser.add_argument("--test-subset", action="store_true",
                        help=f"also write the D1-D4 test-only cache {ANI1X_TEST_CACHE.name}")
    parser.add_argument("--skip-prepare", action="store_true",
                        help="do not read the h5 file; only write the test-only cache from --out")
    args = parser.parse_args()

    if not args.skip_prepare:
        prepare_cache(args.h5, args.out)

        ds = ANI1xDataset(args.out)
        print("split sizes:", {s: len(ds.indices(s)) for s in ("train", "valid", "test")})
        for n in range(1, 5):
            sizes = {s: len(ds.indices(s, n)) for s in ("train", "valid", "test")}
            print(f"D{n}:", sizes)
        print("max atoms per conformer:", int(ds.natoms.max()), "mean:", float(np.mean(ds.natoms)))

    if args.test_subset or args.skip_prepare:
        export_test_subset(args.out, ANI1X_TEST_CACHE)


if __name__ == "__main__":
    main()
