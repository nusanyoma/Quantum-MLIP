# 05 — Effect of shot noise at inference (Appendix C)

How many measurement shots per circuit does the quantum model need to keep its advantage over the
classical model? The trained models are **not** retrained: only the evaluation of the test set is
repeated with finite-shot estimates of the circuit outputs ⟨Z_j⟩ (following Willow *et al.*,
cited in the paper). Setting: `D1`, `n_q = 4`, `l = 1`, `d = 1`, R_z R_y circuit, 5 seeds, for

| family | models | quantity |
|---|---|---|
| `paper` | ANI, energy-only models of the main text (`01_transfer_learning/`) | energy |
| `ef` | ANI-1x, E+F models of `04_force_training/` (λ = 0.1, 100-epoch L_pre) | energy and force |

## Method

The network is `AEV → L_in → u ∈ (0,1)^{n_q} → Q → L_out → atomic energy`. Everything before `Q` is
deterministic and everything after it is linear, so the only random quantity is the vector of
Z-expectation estimates of each circuit:

- the exact outcome probabilities of every circuit that would be run on a device (2^{n_q} = 16
  bit strings) are computed once with PennyLane;
- a run with `S` shots is a multinomial draw from them, and all four ⟨Z_j⟩ are estimated from the same shots;
- **energy**: one circuit per atom (`S` shots);
- **force**: the Jacobian ∂Q/∂u of each atom is estimated with the **parameter-shift rule** — `u_k`
  enters two gates (R_y and R_z), each shifted by ±π/2, i.e. 16 circuits per atom with `S` shots each —
  and combined with the deterministic ∂u/∂r (AEV and `L_in`, precomputed);
- 5 seeds × 20 noise draws per `S`; `S = 10^2 … 10^8` (the `ef` family has two more points, 5×10^7 and 7×10^7).

`S*` is the smallest `S` such that, for `S` and every larger `S`, the quantum RMSE is below the
classical RMSE of the same seed in at least 95 % of the (seed, draw) pairs (criterion *stable*; the
criterion *mean* of `analyze.py` additionally uses the 95 % confidence interval of the mean).
Because the estimators are unbiased, `E[RMSE_noisy²] = RMSE_exact² + κ²/S`, and `sanity_checks.py`
verifies the sampler and the parameter-shift force against independent calculations (a numpy
state-vector simulator, PennyLane's own finite-shot execution, autograd).

## Reproducing Appendix C

Needs the release assets (`./download-assets.sh` in the repository root: the transfer-learning models
of `01_transfer_learning/`, the E+F models of `04_force_training/`, and the D1–D4 test sets) and the
packages of `requirements.txt`. No GPU or cluster is needed; everything runs on the CPU.

```
./run_all.sh          # about 4 minutes on one core; 123 MB of caches in results/shot_noise/cache
```

which is, step by step:

```
python precompute.py --family paper     # exact probabilities and exact RMSEs; cache for the sweep
python precompute.py --family ef        # same, plus du/dr for the force
python run_sweep.py --family paper      # results/shot_noise/paper_sweep.csv
python run_sweep.py --family ef         # results/shot_noise/ef_sweep.csv
python sanity_checks.py                 # results/shot_noise/sanity_report.txt (optional)
python analyze.py                       # summary_*.csv and sstar.csv
python plot_paper_figures.py energy     # results/paper_figures/appendix_shot_energy_paper.png
python plot_paper_figures.py ef         # results/paper_figures/appendix_shot_energy_force_ef.png
```

The random numbers are keyed by (`BASE_SEED`, seed, `S`, draw), so a point of the sweep does not depend
on the rest of the grid, and the result is the same on every run.

### Expected results

| | classical RMSE | exact RzRy RMSE (`S = ∞`) | `S*` (stable) |
|---|---|---|---|
| ANI, energy (kcal/mol) | 1.80 | 1.48 | 5×10^5 |
| ANI-1x, energy (kcal/mol) | 0.634 | 0.600 | 7×10^7 |
| ANI-1x, force (kcal/mol/Å) | 4.86 | 4.48 | 2×10^4 |

(`sstar.csv` also lists the criterion *mean* and the analytic break-even
`S_cross = κ²/(RMSE_classic² − RMSE_exact²)`. The exact RMSEs of the `ef` family are the same
numbers as in `results/EF_test/*.csv` of `04_force_training/evaluate.py`.)

## Files

| file | content |
|---|---|
| `models.py` | loads the trained models and splits each into the deterministic part and `Q`; checkpoint paths of both families |
| `shotlib.py` | exact probabilities, multinomial sampler, parameter-shift Jacobian, analytic noise variances |
| `precompute.py` | stage A: caches and exact metrics → `results/shot_noise/{paper,ef}_{exact,classic}.csv`, `cache/` |
| `run_sweep.py` | stage B: the shot-noise sweep → `{paper,ef}_sweep.csv` |
| `analyze.py` | stage C: summaries and `S*` → `summary_{E_paper,E_ef,F_ef}.csv`, `sstar.csv` |
| `sanity_checks.py` | checks of the sampler and of the parameter-shift force → `sanity_report.txt` |
| `plot_paper_figures.py` | the two figures of Appendix C |

## Notes

- The `ef` models were trained with the input clamp `ε = 1e-6` (see `04_force_training/README.md`);
  the `paper` models without it. `models.py` reproduces this (`CLAMP_EPS`).
- Shot noise is applied at inference only; the models are trained with exact expectation values.
- Only the D1 test conformers are used (2160 molecules for ANI from `data/ani_gdb_s01.h5`, 641 for ANI-1x
  from `data/ani1x_ef_cache_test_D1-4.npz`); both are part of the release assets, the 5.6 GB ANI-1x
  download is not needed.
- `results/shot_noise/cache/` (123 MB) holds the exact probabilities and can be deleted after `run_sweep.py`.
