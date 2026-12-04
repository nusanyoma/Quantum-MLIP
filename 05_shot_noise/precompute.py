"""Stage A: deterministic quantities + exact circuit probabilities for the D1 test set.

For every seed of the RzRy model writes ``results/shot_noise/cache/<family>_RzRy_seed<s>.npz``
(inputs u, exact probabilities of the 1 + 16 circuits per atom, L_out weights, du/dr) and
appends the exact (S = infinity) metrics and the analytic noise coefficients to
``<family>_exact.csv``; the classic reference models go to ``<family>_classic.csv``.

    python precompute.py --family paper            # energy-only paper models (ANI-1)
    python precompute.py --family ef               # E+F models (ANI-1x), needs du/dr
"""
import argparse

import numpy as np
import pandas as pd
from torchani.units import hartree2kcalmol as h2k

import models as M
import shotlib as sl


def exact_metrics(d, need_f):
    mask = d["mask"]
    z0 = sl.exact_z(d["P0"])
    e = sl.energy_from_z(z0, d["wout"], d["bout"], mask)
    row = {
        "e_rmse": h2k(np.sqrt(np.mean((e - d["e_ref"]) ** 2))),
        # sigma_E(S) = kappa_e / sqrt(S), exact multinomial variance
        "kappa_e": h2k(np.sqrt(np.mean(sl.var_energy(d["P0"], d["wout"], mask)))),
        "n_mol": len(e),
        "n_atoms": int(mask.sum()),
    }
    if need_f:
        m3 = mask[..., None] * np.ones(3)
        n_comp = m3.sum()
        jac = sl.jacobian_u(sl.exact_z(d["Ps"]), d["u"])
        f = sl.force_from_c(sl.coefficients(jac, d["wout"]), d["du_dr"], mask)
        row["f_rmse"] = h2k(np.sqrt((((f - d["f_ref"]) * m3) ** 2).sum() / n_comp))
        var_f = sl.var_force(d["Ps"], d["wout"], d["u"], d["du_dr"], mask)
        row["kappa_f"] = h2k(np.sqrt((var_f * m3).sum() / n_comp))
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--family", choices=("paper", "ef"), required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--batch-size", type=int, default=1024)
    args = parser.parse_args()

    need_f = args.family == "ef"
    (M.OUT_DIR / "cache").mkdir(parents=True, exist_ok=True)
    exact_rows, classic_rows = [], []
    for seed in args.seeds:
        d = M.build_cache(args.family, seed, need_jac=need_f, batch_size=args.batch_size)
        np.savez_compressed(M.cache_path(args.family, seed), **d)
        exact_rows.append({"seed": seed, **exact_metrics(d, need_f)})
        e, f = M.classic_metrics(args.family, seed, args.batch_size)
        classic_rows.append({"seed": seed, "e_rmse": e, "f_rmse": f})
        print(f"seed {seed}: RzRy {exact_rows[-1]}  classic E {e:.4f} F {f:.4f}", flush=True)

    ex = pd.DataFrame(exact_rows)
    cl = pd.DataFrame(classic_rows)
    ex.to_csv(M.OUT_DIR / f"{args.family}_exact.csv", index=False)
    cl.to_csv(M.OUT_DIR / f"{args.family}_classic.csv", index=False)
    print("\nmean over seeds")
    print("RzRy   :", ex.drop(columns="seed").mean().round(4).to_dict())
    print("classic:", cl.drop(columns="seed").mean().round(4).to_dict())


if __name__ == "__main__":
    main()
