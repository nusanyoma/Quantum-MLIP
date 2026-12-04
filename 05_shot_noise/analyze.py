"""Stage C: summary tables and the shot numbers S* above which RzRy beats the classic model.

Criteria, for the metric RMSE vs. DFT with 5 seeds x R = 20 noise draws:

(i)  mean:   mean RMSE_noisy(S) < mean RMSE_classic and the 95 % confidence interval of the
             mean (t-interval over the 5 seed-level means) does not reach RMSE_classic
(ii) stable: Delta = RMSE_classic(seed) - RMSE_noisy(seed, S, rep) > 0 in >= 95 % of all
             seed x rep pairs (pairing by seed index)

S* = smallest S of the grid for which the criterion holds at S and at every larger S.
Also written: the analytic break-even  S_cross = kappa^2 / (RMSE_classic^2 - RMSE_exact^2)
(from E[RMSE_noisy^2] = RMSE_exact^2 + kappa^2 / S), and total shots per molecule.

    python analyze.py
"""
import numpy as np
import pandas as pd
from scipy import stats

import models as M

QUANTITIES = [  # name, family, metric prefix, unit
    ("E_paper", "paper", "e", "kcal/mol"),
    ("E_ef", "ef", "e", "kcal/mol"),
    ("F_ef", "ef", "f", "kcal/mol/A"),
]
CIRCUITS_PER_ATOM = {"e": 1, "f": 16}   # energy: 1 circuit; force: 16 parameter-shift circuits


def first_all_true(shots, flags):
    """Smallest S such that flags hold for S and all larger S (None if not even at the largest)."""
    best = None
    for s, ok in sorted(zip(shots, flags), reverse=True):
        if not ok:
            break
        best = s
    return best


def summarize(sweep, exact, classic, m):
    """One row per S: statistics of RMSE_noisy against DFT and of the noise sigma."""
    rm, sg = f"rmse_{m}", f"sigma_{m}"
    exact_mean = exact[f"{m}_rmse"].mean()
    classic_s = classic.set_index("seed")[f"{m}_rmse"]
    classic_mean = classic_s.mean()
    kappa = np.sqrt(np.mean(exact[f"kappa_{m}"] ** 2))
    t = stats.t.ppf(0.975, len(classic_s) - 1)
    rows = []
    for shots, g in sweep.groupby("shots"):
        per_seed = g.groupby("seed")[rm].mean()
        half = t * per_seed.std(ddof=1) / np.sqrt(len(per_seed))
        delta_paired = g.seed.map(classic_s) - g[rm]
        pooled = [(c - g[rm]) for c in classic_s.values]
        rows.append({
            "shots": shots,
            "rmse_mean": per_seed.mean(), "ci_lo": per_seed.mean() - half, "ci_hi": per_seed.mean() + half,
            "rmse_std_rep": g[rm].std(), "rmse_min": g[rm].min(), "rmse_max": g[rm].max(),
            "sigma_rms": np.sqrt((g[sg] ** 2).mean()), "sigma_analytic": kappa / np.sqrt(shots),
            "rmse_predicted": np.sqrt(exact_mean ** 2 + kappa ** 2 / shots),
            "frac_paired": float((delta_paired > 0).mean()),
            "frac_all_pairs": float(np.mean([(p > 0).mean() for p in pooled])),
            "ok_mean": bool(per_seed.mean() + half < classic_mean),
            "ok_stable": bool((delta_paired > 0).mean() >= 0.95),
        })
    out = pd.DataFrame(rows).sort_values("shots").reset_index(drop=True)
    info = {"exact_mean": exact_mean, "classic_mean": classic_mean, "kappa": kappa,
            "s_cross": kappa ** 2 / (classic_mean ** 2 - exact_mean ** 2) if classic_mean > exact_mean else np.nan}
    return out, info


def main():
    star_rows = []
    atoms_per_mol = {}
    for name, family, m, unit in QUANTITIES:
        if family not in M.families():       # family not run yet
            continue
        sweep = pd.read_csv(M.OUT_DIR / f"{family}_sweep.csv")
        exact = pd.read_csv(M.OUT_DIR / f"{family}_exact.csv")
        classic = pd.read_csv(M.OUT_DIR / f"{family}_classic.csv")
        atoms_per_mol[family] = (exact.n_atoms / exact.n_mol).mean()
        table, info = summarize(sweep, exact, classic, m)
        table.to_csv(M.OUT_DIR / f"summary_{name}.csv", index=False)
        n_circ = CIRCUITS_PER_ATOM[m] + (1 if m == "f" else 0)   # force run also needs the energy circuit
        for crit in ("mean", "stable"):
            s_star = first_all_true(table.shots, table[f"ok_{crit}"])
            star_rows.append({
                "quantity": name, "unit": unit, "criterion": crit, "S_star": s_star,
                "shots_per_molecule": None if s_star is None else s_star * n_circ * atoms_per_mol[family],
                "S_cross_analytic": info["s_cross"], "rmse_exact": info["exact_mean"],
                "rmse_classic": info["classic_mean"], "kappa": info["kappa"],
            })
        print(f"\n=== {name}: RzRy exact {info['exact_mean']:.4f}, classic {info['classic_mean']:.4f} {unit}, "
              f"kappa {info['kappa']:.1f}, analytic break-even S = {info['s_cross']:.3g}")
        cols = ["shots", "rmse_mean", "ci_lo", "ci_hi", "sigma_rms", "sigma_analytic", "rmse_predicted",
                "frac_paired", "frac_all_pairs", "ok_mean", "ok_stable"]
        with pd.option_context("display.width", 200, "display.float_format", "{:.4g}".format):
            print(table[cols].to_string(index=False))
    stars = pd.DataFrame(star_rows)
    stars.to_csv(M.OUT_DIR / "sstar.csv", index=False)
    print("\n=== S* (shots per circuit; per-molecule total counts all circuits of the molecule)")
    with pd.option_context("display.width", 200, "display.float_format", "{:.4g}".format):
        print(stars[["quantity", "criterion", "S_star", "shots_per_molecule", "S_cross_analytic"]].to_string(index=False))
    print("\natoms per molecule:", {k: round(v, 3) for k, v in atoms_per_mol.items()})


if __name__ == "__main__":
    main()
