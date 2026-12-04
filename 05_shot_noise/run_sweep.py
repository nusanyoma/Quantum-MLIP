"""Stage B: shot-noise sweep (S shots per circuit) for energies and parameter-shift forces.

Reads the caches written by precompute.py. For every seed, shot number S and noise
realization (rep) it draws the measurement outcomes of

* the 1 circuit per atom that gives the energy      (S shots each), and
* the 16 parameter-shift circuits per atom that give the force   (S shots each; ef family)

independently, and writes one CSV row with

    rmse_e / sigma_e   energy RMSE vs. DFT / vs. the exact (S = inf) model   [kcal/mol]
    rmse_f / sigma_f   same for forces                                       [kcal/mol/A]

    python run_sweep.py --family paper
    python run_sweep.py --family ef
"""
import argparse
import time

import numpy as np
import pandas as pd
from torchani.units import hartree2kcalmol as h2k

import models as M
import shotlib as sl

# shots per circuit. The E+F family has two more points (5e7, 7e7): its energy S* lies between 3e7 and 1e8.
# The random numbers are keyed by (BASE_SEED, seed, S, rep), so every point is independent of the grid.
SHOTS_PAPER = [100, 300, 1000, 3000, 10000, 20000, 30000, 100000, 200000, 300000, 500000, 1000000,
               2000000, 3000000, 5000000, 10000000, 20000000, 30000000, 100000000]
SHOTS = {"paper": SHOTS_PAPER, "ef": sorted(SHOTS_PAPER + [50000000, 70000000])}
BASE_SEED = 20261110


def load(family, seed):
    d = dict(np.load(M.cache_path(family, seed)))
    mask = d["mask"]
    d["m3"] = mask[..., None] * np.ones(3)
    d["e_exact"] = sl.energy_from_z(sl.exact_z(d["P0"]), d["wout"], d["bout"], mask)
    if "du_dr" in d:
        jac = sl.jacobian_u(sl.exact_z(d["Ps"]), d["u"])
        d["f_exact"] = sl.force_from_c(sl.coefficients(jac, d["wout"]), d["du_dr"], mask)
    return d


def one_draw(d, shots, rng):
    """One noise realization -> dict of metrics."""
    mask = d["mask"]
    e = sl.energy_from_z(sl.sample_z(d["P0"], shots, rng), d["wout"], d["bout"], mask)
    out = {
        "rmse_e": h2k(np.sqrt(np.mean((e - d["e_ref"]) ** 2))),
        "sigma_e": h2k(np.sqrt(np.mean((e - d["e_exact"]) ** 2))),
    }
    if "du_dr" in d:
        jac = sl.jacobian_u(sl.sample_z(d["Ps"], shots, rng), d["u"])
        f = sl.force_from_c(sl.coefficients(jac, d["wout"]), d["du_dr"], mask)
        n = d["m3"].sum()
        out["rmse_f"] = h2k(np.sqrt((((f - d["f_ref"]) * d["m3"]) ** 2).sum() / n))
        out["sigma_f"] = h2k(np.sqrt((((f - d["f_exact"]) * d["m3"]) ** 2).sum() / n))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--family", choices=("paper", "ef"), required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--shots", type=int, nargs="+", default=None, help="default: the grid of the family")
    parser.add_argument("--reps", type=int, default=20)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    rows = []
    t0 = time.time()
    for seed in args.seeds:
        d = load(args.family, seed)
        for shots in args.shots or SHOTS[args.family]:
            for rep in range(args.reps):
                rng = np.random.default_rng([BASE_SEED, seed, shots, rep])
                rows.append({"seed": seed, "shots": shots, "rep": rep, **one_draw(d, shots, rng)})
            sub = pd.DataFrame(rows[-args.reps:])
            print(f"seed {seed} S={shots:>8}: RMSE_E {sub.rmse_e.mean():.4f} sigma_E {sub.sigma_e.mean():.4f}"
                  + (f" | RMSE_F {sub.rmse_f.mean():.4f} sigma_F {sub.sigma_f.mean():.4f}" if "rmse_f" in sub else "")
                  + f"  [{time.time() - t0:.0f}s]", flush=True)
    out = args.out or M.OUT_DIR / f"{args.family}_sweep.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print("wrote", out)


if __name__ == "__main__":
    main()
