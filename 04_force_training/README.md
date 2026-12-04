# 04 — Energy + force (E+F) training on ANI-1x

Extension of the transfer-learning study in which the MLIP is trained on **energies and forces**
instead of energies only (Sec. "Force training and influence of shot noise" and Appendix B of the
paper). ANI-1 (`ani_gdb_s0*.h5`) contains no forces, so this directory uses **ANI-1x**
(`ani1x-release.h5`, ωB97X/6-31G*, `wb97x_dz.energy` / `wb97x_dz.forces`;
https://doi.org/10.6084/m9.figshare.c.4712477, CC0, 5.6 GB).

## Method

- **Forces** are `F = -∂E/∂x` (autograd through the AEV, `L_in`, `L_mid`/`Q` and `L_out`); training
  uses `create_graph=True` (double backprop).
- **Loss** (TorchANI `nnp_training_force.py` form), λ = 0.1:

  `L = mean_m(ΔE_m² / √N_m) + λ · mean_m(Σ_{i,xyz} ΔF_mi² / N_m)`

  `--lam 0` gives the energy-only control (the loss of the main text).
- **LR schedule and best checkpoint** use the validation value of the same loss. Logs
  (`results/EF_*/*.tsv`) record loss, energy RMSE (kcal/mol) and force RMSE (kcal/mol/Å, per
  Cartesian component) for train and valid.
- **Data**: every conformer is assigned to train/valid/test (6:2:2, seed 42) once, globally.
  Pretraining uses the whole train/valid split; D_n is the subset with n non-hydrogen atoms, so the
  D_n test conformers are never seen in pretraining. Per-element self energies are fitted by least
  squares on the train split. Transfer learning draws 5000 train / 2000 valid conformers per seed
  from the D_n splits (all of them for D1, which has 1879 / 635).
- **Quantum input clamp**: `acos(s)` / `-asin(s)` have an infinite slope at `s = ±1` and the forces
  pass through it, so the circuit input is clamped to `[-1+ε, 1-ε]` (ε = 1e-6, `--clamp-eps`).
  This leaves θ = 0 ⇒ Q = identity intact. (Energy-only training never differentiates through this
  step, which is why `01_transfer_learning/` does not need it.)
- Architectures, optimizers and schedules are those of `01_transfer_learning/` (see the docstrings
  of `pretrain.py` and `transfer.py`): pretraining AdamW (weights) + SGD (biases), lr 1e-3,
  `ReduceLROnPlateau(0.5, patience 10)`, 100 epochs, batch 2560; transfer learning classic lr 1e-4,
  quantum lr 1e-3, patience 100, 100 epochs, batch 256. All results of the paper are for
  `n_q = 4`, `d = 1`, `l = 1–4` (L_pre has `l + 1` linear layers, i.e. `pretrain.py --layers 2 3 4 5`).

## Reproducing Appendix B

**1. Figures from the supplied results** (seconds; after `./download-assets.sh` in the repository root)

```
python plot_paper_figures.py
```

writes `results/paper_figures/appendix_improvement_dataset_EF.png` (improvement over L_pre on
D1–D4) and `appendix_l_dependence_EF.png` (D1, `l = 1–4`, λ = 0 and 0.1), and prints the relative
differences and pretrained RMSEs quoted in the text. Expected output:

| | D1, `l=1` | mean of 16 conditions | RzRy better than classical |
|---|---|---|---|
| ANI, energy | 17.6 % | 4.0 % | 14 / 16 |
| ANI-1x, λ = 0.1, energy | 5.3 % | 1.1 % | 8 / 16 |
| ANI-1x, λ = 0.1, force | 7.8 % | 1.3 % | 15 / 16 |
| ANI-1x, λ = 0, energy | 3.6 % | 0.9 % | 10 / 16 |
| ANI-1x, λ = 0, force | 1.7 % | 0.4 % | 11 / 16 |

(relative difference = (RMSE_classical − RMSE_RzRy) / RMSE_classical; D1 pretrained test RMSE:
3.20 kcal/mol for ANI, 1.70 for ANI-1x with energy-only pretraining, 1.15 with λ = 0.1.)

**2. Recompute the test RMSEs from the supplied checkpoints** (2 minutes, CPU; run in `04_force_training/`). The assets contain the
eight pretrained models `model/EF_pretrain/best_EF_pre_l{2-5}_4qu_lam{0.1,0}.pt` and all D1, `l = 1`
transfer models (classic / Ry / RzRy, 5 seeds, λ = 0.1 and 0), plus a cache with the D1–D4 *test*
conformers (`data/ani1x_ef_cache_test_D1-4.npz`), which is all `evaluate.py` needs:

```
python evaluate.py --out-dir ../results/EF_test_recomputed --kind pretrain --lam 0.1 --layers 1 2 3 4
python evaluate.py --out-dir ../results/EF_test_recomputed --kind RzRy --lam 0.1 --D 1 --layers 1 --depths 1
python evaluate.py --out-dir ../results/EF_test_recomputed --kind classic --lam 0.1 --D 1 --layers 1
```

and likewise with `--lam 0` and `--kind Ry`. (`--out-dir` keeps the supplied `results/EF_test/*.csv`
untouched; the columns are the same, and the recomputed RMSEs agree with the supplied ones.)

**3. Retrain everything** (about 20 GPU-hours for pretraining and 42 CPU-hours for all 480 transfer
runs on the machine of the paper: A40 / Xeon). Needs the full ANI-1x data:

```
# download ani1x-release.h5 (see the DOI above) to data/, then, once (about 1 minute; writes a ~2 GB cache):
python prepare_ani1x.py --test-subset            # data/ani1x_ef_cache.npz and the small test-only cache

# L_pre for l+1 = 2..5 layers: 3.8-4.1 h each with lambda = 0.1, 0.9-1.1 h with lambda = 0 (A40)
for lam in 0.1 0; do python pretrain.py --nq 4 --lam $lam --layers 2 3 4 5; done

# transfer learning: classic 0.01-0.07 h, Ry 0.03-0.15 h, RzRy 0.04-0.19 h per run (D1 to D4)
for kind in classic Ry RzRy; do for lam in 0.1 0; do
  python transfer.py --kind $kind --lam $lam --D 1 2 3 4 --layers 1 2 3 4 --nq 4 --depths 1 --skip-existing
done; done

# test RMSEs -> results/EF_test/*.csv, then the figures as in 1.
for lam in 0.1 0; do for kind in pretrain classic Ry RzRy; do
  python evaluate.py --kind $kind --lam $lam --nq 4 --layers 1 2 3 4 --depths 1
done; done
python evaluate.py --summary                     # mean / std over seeds -> results/EF_test_summary.csv
python plot_paper_figures.py
```

`transfer.py` and `evaluate.py` run the quantum models on the CPU (PennyLane `default.qubit`); the
classic model and `pretrain.py` use a GPU when available. Outputs go to `model/EF_pretrain/`,
`model/EF_transfer/`, `results/EF_pretrain/`, `results/EF_transfer/`, `results/EF_test/`.

## Notes

- **Pretraining is not converged at 100 epochs**, as in the paper (same schedule as for ANI): in
  seven of the eight L_pre runs the learning rate is still 1e-3 at epoch 100, and the validation
  curve is noisy; the best-validation checkpoint (`best_*.pt`) is used. Longer pretraining lowers
  the L_pre errors, and with them the room for improvement by transfer learning.
- Retraining is not bit-reproducible on GPUs (non-deterministic kernels), so freshly trained models
  give numbers close to, but not identical with, the supplied ones. The supplied checkpoints
  reproduce the supplied CSVs.
- `pretrain.py --max-train N` and `transfer.py --tag _smoke` allow quick smoke tests.
