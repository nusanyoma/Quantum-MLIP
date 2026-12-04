#!/bin/bash
# Reproduce Appendix C (shot noise) end to end on one machine; no cluster needed.
# Needs the release assets (./download-assets.sh in the repository root) and the packages of requirements.txt.
set -euo pipefail
cd "$(dirname "$0")"

python precompute.py --family paper     # exact circuit probabilities and exact RMSEs (ANI model of the main text)
python precompute.py --family ef        # same, plus du/dr for the force (ANI-1x E+F model)
python run_sweep.py --family paper      # S = 1e2 ... 1e8 shots per circuit, 20 noise draws x 5 seeds
python run_sweep.py --family ef         # energy and parameter-shift force
python sanity_checks.py                 # checks of the sampler and of the parameter-shift force
python analyze.py                       # summary_*.csv, sstar.csv (S*)
python plot_paper_figures.py energy     # -> results/paper_figures/appendix_shot_energy_paper.png
python plot_paper_figures.py ef         # -> results/paper_figures/appendix_shot_energy_force_ef.png
