"""Test-set RMSE of the pretrained models L_pre = L_out o L_in on D1-D4.

Used as the x-axis ("pretrained-model test RMSE") of the conditions figure
(plot_conditions.py; Sec. "Conditions for improvement by the quantum layer" and
Appendix A). Same test split as cc_inference.py / qc_inference_*.py
(get_data(data_No, ..., seed=42)). L_pre is fixed per (l, n_q), so there is
one value per (D_n, n_q, l); no seed dependence.

Needs data/ani_gdb_s0{1..4}.h5 and model/Classic/ (./download-assets.sh).
Runs on a GPU if one is available (12 models x 4 datasets). The result is
already part of the assets, so this only has to be rerun to regenerate
PRE_rmse_dict.pickle.

Writes PRE_rmse_dict.pickle: {"s0{D}_{nq}qu_{l}layer": rmse_kcalmol}.
"""
import pickle
import sys
import pathlib as _pathlib

import torch

_here = _pathlib.Path(__file__).resolve()
for _p in _here.parents:
    if (_p / "lib" / "ani_transfer").is_dir():
        sys.path.insert(0, str(_p / "lib"))
        break

from ani_transfer.Model_func import validate_gpu
from ani_transfer.read_dataset import get_data
from ani_transfer.transfer_model import TransferANI


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    species_order = ["H", "C", "N", "O"]
    rmse_dict = {}
    for data_No in range(1, 5):
        _, _, test_data = get_data(data_No, species_order)
        test = test_data.collate(256).cache()
        for n_qubits in (4, 8, 12):
            for n_layer in range(1, 5):
                model = TransferANI(n_layer, n_qubits, device).load_ani()
                rmse, _, _ = validate_gpu(model, test)
                key = f"s0{data_No}_{n_qubits}qu_{n_layer}layer"
                rmse_dict[key] = rmse
                print(key, f"{rmse:.4f}", flush=True)

    with open(_here.parent / "PRE_rmse_dict.pickle", "wb") as f:
        pickle.dump(rmse_dict, f)


if __name__ == "__main__":
    main()
