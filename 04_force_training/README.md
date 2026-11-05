# 04 — Energy + force (E+F) training on ANI-1x

Extension of §3.3–3.4 in which the MLIP is trained on **energies and forces**
instead of energies only. ANI-1 (`ani_gdb_s0*.h5`) contains no forces, so this
directory uses **ANI-1x** (`ani1x-release.h5`, ωB97X/6-31G*, `wb97x_dz.energy`
/ `wb97x_dz.forces`; https://doi.org/10.6084/m9.figshare.c.4712477).

## Method

- **Forces** are `F = -∂E/∂x` (autograd through the AEV, `L_in`, `L_mid`/`Q`
  and `L_out`); training uses `create_graph=True` (double backprop).
- **Loss** (TorchANI `nnp_training_force.py` form), λ = 0.1 by default:

  `L = mean_m(ΔE_m² / √N_m) + λ · mean_m(Σ_{i,xyz} ΔF_mi² / N_m)`

  `--lam 0` gives the energy-only control (the paper's loss).
- **LR schedule and best checkpoint** use the validation value of the same loss.
  Logs (`results/EF_*/*.tsv`) record loss, energy RMSE (kcal/mol) and
  force RMSE (kcal/mol/Å, per Cartesian component) for train and valid.
- **Data**: every conformer is assigned to train/valid/test (6:2:2, seed 42)
  once, globally. Pretraining uses the whole train/valid split; D_n is the
  subset with n non-hydrogen atoms, so D_n test conformers are never seen
  in pretraining. Per-element self energies are fitted by least squares on the
  train split. Transfer learning draws 5000 train / 2000 valid per seed from
  the D_n splits (or all of them if fewer — this is the case for D1).
- **Quantum input clamp**: `acos(s)` / `-asin(s)` have an infinite slope at
  `s = ±1` and the forces pass through it, so the circuit input is clamped to
  `[-1+ε, 1-ε]` (ε = 1e-6, `--clamp-eps`). This leaves θ = 0 ⇒ Q = identity
  intact. (Energy-only training never differentiates through this step,
  which is why the paper code did not need it.)
- Architectures, optimizers and schedules are unchanged from the paper
  scripts (see the docstrings of `pretrain.py` and `transfer.py`).

## Steps

```
python prepare_ani1x.py                       # once: data/ani1x-release.h5 -> data/ani1x_ef_cache.npz
python pretrain.py --nq 4 --lam 0.1 --layers 2 3 4 5     # GPU recommended
python transfer.py --kind RzRy --D 1 --layers 1 2 3 4 --nq 4 --depths 1 --lam 0.1
python evaluate.py --kind pretrain --lam 0.1   # baseline: L_pre on D_n test
python evaluate.py --kind RzRy --lam 0.1
python evaluate.py --summary                   # -> results/EF_test_summary.csv
```

Outputs: `model/EF_pretrain/`, `model/EF_transfer/`,
`results/EF_pretrain/`, `results/EF_transfer/`, `results/EF_test/`.
