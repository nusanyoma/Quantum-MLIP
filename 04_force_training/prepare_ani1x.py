"""Convert data/ani1x-release.h5 into the ragged E+F cache used by all scripts."""
import argparse

import numpy as np

import _bootstrap  # noqa: F401
from ani_transfer.ani1x import prepare_cache, ANI1xDataset
from ani_transfer.paths import ANI1X_H5, ANI1X_CACHE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--h5", default=str(ANI1X_H5))
    parser.add_argument("--out", default=str(ANI1X_CACHE))
    args = parser.parse_args()

    prepare_cache(args.h5, args.out)

    ds = ANI1xDataset(args.out)
    print("split sizes:", {s: len(ds.indices(s)) for s in ("train", "valid", "test")})
    for n in range(1, 5):
        sizes = {s: len(ds.indices(s, n)) for s in ("train", "valid", "test")}
        print(f"D{n}:", sizes)
    print("max atoms per conformer:", int(ds.natoms.max()), "mean:", float(np.mean(ds.natoms)))


if __name__ == "__main__":
    main()
