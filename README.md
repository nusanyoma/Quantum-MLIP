# Reproduction guide — "Quantum machine learning interatomic potential"

This directory is a reproduction package for the numerical results and
figures in the paper ["Quantum machine learning interatomic
potential"](https://arxiv.org/abs/2607.27841) (arXiv:2607.27841), covering
§3.3–3.5 and the additions of the revised version: the conditions for an
improvement by the quantum layer (§3.4.5, Appendix A), the energy + force
training on ANI-1x (§3.4.6, Appendix B) and the effect of shot noise
(§3.4.6, Appendix C). Everything needed to run every script here — the
pretrained model checkpoints and a small slice of datasets/results — is
provided, but the large binary files (ANI datasets, model checkpoints,
per-epoch logs, result pickles) are **not committed to this repository**.
They're fetched on demand by `./download-assets.sh` into `data/`, `model/`,
and `results/`, to keep the git history small. See §3.

## 1. Requirements

Python 3.9, plus:

```
pip install -r requirements.txt
```

The figure scripts use the Arial font; without it matplotlib falls back to DejaVu Sans
(a `findfont` warning is printed) and the figures look slightly different.

## 2. Directory structure

```
Quantum-MLIP/
├── README.md
├── requirements.txt
├── download-assets.sh                    fetches data/, model/, results/ (§3)
├── .gitignore
├── lib/ani_transfer/                    shared library — model definitions,
│                                         circuit ansätze, dataset loading,
│                                         E+F loss / ANI-1x data (ef_*.py, ani1x.py)
├── data/                                 fetched by download-assets.sh (§3).
├── model/                                pretrained checkpoints, fetched by
│                                         download-assets.sh.
├── results/                              fetched + generated logs.
├── 01_transfer_learning/                 §3.3 — train the transfer models
│   ├── classic/classic_transfer.py       classical L_mid insertion
│   └── quantum/qc_{Ry,RzRy}_{4,8,12}qu.py  quantum-circuit Q insertion
├── 02_ani_dataset_results/               §3.4 — evaluate + plot
│   ├── cc_inference.py                   test-set eval (classical)
│   ├── qc_inference_{Ry,RzRy}.py         test-set eval (quantum)
│   ├── plot_ani_results.py               → figures in out/
│   ├── pre_inference.py                  test RMSE of the pretrained L_pre (Appendix A)
│   └── plot_conditions.py                §3.4.5 / Appendix A: Δ vs pretrained RMSE
├── 03_cholesterol_validation/            §3.5 — practical-molecule validation
│   ├── inference_ani.py                  per-molecule energy prediction
│   └── transform_coordinates.py          Gaussian16 .gjf.log → .xyz
├── 04_force_training/                    §3.4.6 / Appendix B — energy + force
│   │                                     training on ANI-1x (own README)
│   └── prepare_ani1x, pretrain, transfer, evaluate, plot_paper_figures .py
└── 05_shot_noise/                        §3.4.6 / Appendix C — finite-shot
                                          measurement noise at inference (own README)
```

Which script / command produces which result of the paper:

| Paper | Command (from the directory) | Output |
|---|---|---|
| §3.3–3.4 figures | `02_ani_dataset_results`: `python plot_ani_results.py` | `out/rmse_*.png`, `learning_curve_*.png`, `improvement_dataset.png` |
| §3.5 | `03_cholesterol_validation`: `python inference_ani.py <molecule> <original\|classic\|quantum>` | energy of one molecule |
| §3.4.5, Appendix A | `02_ani_dataset_results`: `python plot_conditions.py` | `out/conditions_*.png`, Spearman ρ, #(Δ>0) |
| §3.4.6, Appendix B | `04_force_training`: `python plot_paper_figures.py` | `results/paper_figures/appendix_*_EF.png`, relative differences |
| §3.4.6, Appendix C | `05_shot_noise`: `bash run_all.sh` | `results/paper_figures/appendix_shot_*.png`, `results/shot_noise/sstar.csv` |

## 3. Fetch the data and model checkpoints

```
./download-assets.sh
```

Run this once before anything else. `data/`, `model/`, and `results/` are
**not** part of this repository's git history (see `.gitignore`) — they're
~120MB of datasets and checkpoints (GitHub Release `assets-v2`), hosted externally and
fetched/extracted by this script instead. (`assets-v2` is `assets-v1` plus the files of
the revised version's new sections; if you already extracted `assets-v1`, running the
script simply completes it.)

**Fetched by `download-assets.sh`** (large; listed in `.gitignore`, not in
git history):

| Path | Contents | Why it's here |
|---|---|---|
| `data/ani_gdb_s0{1,2,3,4}.h5` | The 4 ANI-dataset shards (`D1`–`D4`, grouped by heavy-atom count) | Input for `01_transfer_learning/` and `02_ani_dataset_results/`'s inference scripts |
| `model/Classic/best_Default_nnp_shuffle_l{2..5}_..._{4,8,12}qu.pt` (12 files) | Pretrained `L_pre = L_out∘L_in` checkpoints | The starting point every transfer-learning script loads before inserting `L_mid`/`Q` (this pretraining step itself cannot be redone from this package) |
| `model/Classic_transfer/best_CC_s04_{1,2,3}layer_4qu_seed0.pt`, `model/Quantum_transfer/best_QC_s04_{1,2,3}layer_4qu_d1_seed0_all_RzRy.pt` | Already-trained transfer models for the cholesterol validation's exact configuration (`D4`, `n_q=4`, seed 0) | Lets `03_cholesterol_validation/inference_ani.py` run immediately |
| `results/valid/{Classic_transfer,Quantum_transfer}/*.txt` (39 files) | Per-epoch validation-RMSE logs for `D1` (`l=1..4`, `n_q=4`, seed 0, both ansätze, `d∈{1,5}`) and `D1`–`D4` (`l=1`, `n_q=4`, seeds 0–4) | Lets `plot_ani_results.py` draw the learning-curve panels and the `improvement_dataset.png` baseline immediately |
| `02_ani_dataset_results/*.pickle` | `CC_rmse_dict.pickle` / `QC_rmse_dict_{Ry,RzRy}.pickle` — aggregated test-RMSE over the full `(D, n_q, l, d, seed)` grid | Lets `plot_ani_results.py` draw the bar-chart figures immediately, without needing the full training grid re-run |
| `02_ani_dataset_results/PRE_rmse_dict.pickle` | Test RMSE of the pretrained `L_pre` for every `(D, n_q, l)` | The x-axis of the conditions figure (`plot_conditions.py`) |
| `model/Classic_transfer/best_CC_s01_1layer_4qu_seed{0..4}.pt`, `model/Quantum_transfer/best_QC_s01_1layer_4qu_d1_seed{0..4}_RzRy.pt` | The 5 trained classical and `R_zR_y` transfer models of `D1`, `n_q=4`, `l=1`, `d=1` (ANI) | The ANI model of the shot-noise study (`05_shot_noise/`) |
| `data/ani1x_ef_cache_test_D1-4.npz` (9.5 MB) | The D1–D4 *test* conformers of ANI-1x (energies, forces) and the fitted self energies | Test data of `04_force_training/evaluate.py` and `05_shot_noise/` without downloading ANI-1x (5.6 GB, needed only for retraining) |
| `model/EF_pretrain/best_EF_pre_l{2..5}_4qu_lam{0.1,0}.pt` (8 files) | E+F (λ = 0.1) and energy-only (λ = 0) pretrained `L_pre` on ANI-1x | Starting point of `04_force_training/transfer.py`; baseline of Appendix B |
| `model/EF_transfer/best_EF_{classic,Ry,RzRy}_s01_1layer_4qu*_seed{0..4}_lam{0.1,0}.pt` (30 files) | The E+F transfer models of `D1`, `n_q=4`, `l=1` | The E+F model of the shot-noise study; recomputing the `D1` test RMSEs |
| `results/EF_test/*.csv` (8 files) | Per-seed test RMSEs (energy, force) of all E+F models of Appendix B (`D1`–`D4`, `l=1..4`, `n_q=4`) | Lets `04_force_training/plot_paper_figures.py` draw the Appendix-B figures immediately |

**Already in git** (small enough to commit directly):

| Path | Contents | Why it's here |
|---|---|---|
| `data/{cholesterol,cholestanol,epicholesterol,7-dehydrocholesterol}_optimized*.xyz` | DFT-optimized geometries | Input for `03_cholesterol_validation/inference_ani.py` |
| `data/*.gjf.log` | The Gaussian16 DFT logs the `.xyz` files were extracted from | Reference energies, for independently checking `inference_ani.py`'s output against DFT |

If you run the training scripts in §4, they will add further checkpoints
and logs to `model/` and `results/` alongside what `download-assets.sh`
fetched.

## 4. Step-by-step reproduction

### Step A — Transfer learning (§3.3)

```
cd 01_transfer_learning/classic
python classic_transfer.py
```

Trains the classical `L_mid`-inserted model, sweeping `n_qubits∈{4,8,12}`
and `l∈{1..4}` over 5 seeds, for **one** dataset at a time. Edit the
`for data_No in range(2, 3):` line in `main()` to pick `D1`–`D4`, and rerun
once per dataset to cover the full grid. Writes checkpoints to
`model/Classic_transfer/` and per-epoch logs to `results/{train,valid}/Classic_transfer/`.

```
cd 01_transfer_learning/quantum
python qc_Ry_4qu.py      # or qc_Ry_8qu.py / qc_Ry_12qu.py / qc_RzRy_*qu.py
```

Same idea for the quantum-circuit-inserted model, at the qubit count in the
filename. Edit `main()`'s loops to pick `l`, circuit depth `d∈{1,5}`, and
dataset. Writes to `model/Quantum_transfer/` and
`results/{train,valid}/Quantum_transfer/`.

> Both scripts load the pretrained checkpoint from `model/Classic/` — no
> pretraining step is needed first; it's already done.

### Step B — Aggregate results and draw the figures (§3.4)

```
cd 02_ani_dataset_results
python cc_inference.py            # only if you re-ran Step A and want fresh pickles
python qc_inference_Ry.py         # (same)
python qc_inference_RzRy.py       # (same)
python plot_ani_results.py
```

`plot_ani_results.py` is the one you actually need — it reads the
already-supplied `*_rmse_dict.pickle` files and the logs in `results/valid/`,
and writes `rmse_nq.png`, `rmse_l.png`, `rmse_d.png`, 8×
`learning_curve_l*_d*.png`, and `improvement_dataset.png` to `out/`. It
works immediately, without running Step A first. The `*_inference.py`
scripts are only needed if you reran Step A across the *entire*
hyperparameter grid and want to regenerate the pickles from your own
results instead of the supplied ones.

### Step C — Cholesterol validation (§3.5)

```
cd 03_cholesterol_validation
python inference_ani.py cholesterol_optimized_ original
python inference_ani.py cholesterol_optimized_ classic
python inference_ani.py cholesterol_optimized_ quantum
```

Each call predicts one molecule's energy with one model. Valid `file`
arguments (matching the `.xyz` files in `data/`):
`cholesterol_optimized_`, `cholestanol_optimized`, `epicholesterol_optimized`,
`7-dehydrocholesterol_optimized`. To compare against the DFT reference,
`grep "SCF Done" data/<file>.gjf.log | tail -1`.

### Step D — Conditions for improvement by the quantum layer (§3.4.5, Appendix A)

```
cd 02_ani_dataset_results
python plot_conditions.py         # reads CC / QC_{Ry,RzRy} / PRE pickles
python pre_inference.py           # only to regenerate PRE_rmse_dict.pickle (GPU recommended)
```

`plot_conditions.py` writes `out/conditions_{RzRy,Ry}_d{1,5}.png` (Figs. of §3.4.5 and Appendix A)
and `out/conditions_summary.csv`, and prints the statistics quoted in the text: for `R_zR_y`, `d=1`
Spearman ρ = 0.75 over the 48 conditions and Δ > 0 in 44 of 48; ρ = 0.65 for `d=5`; for `R_y`
Δ > 0 in only 17 of 48.

### Step E — Energy + force training on ANI-1x (§3.4.6, Appendix B)

See [`04_force_training/README.md`](04_force_training/README.md). From the supplied results:

```
cd 04_force_training
python plot_paper_figures.py
```

### Step F — Shot noise (§3.4.6, Appendix C)

See [`05_shot_noise/README.md`](05_shot_noise/README.md). From the supplied checkpoints:

```
cd 05_shot_noise
bash run_all.sh
```
