"""Transfer learning with the E+F loss on D_n of ANI-1x (classic L_mid or quantum Q).

Starts from the E+F pretrained L_pre with the same ``--lam`` (see pretrain.py),
freezes it, inserts L_mid / Q, and trains only that block — as in
01_transfer_learning/, but with forces. Optimizer settings follow those scripts:
classic AdamW(weights) + SGD(biases) lr 1e-4, quantum AdamW lr 1e-3,
ReduceLROnPlateau(0.5, patience 100), 100 epochs, batch 256,
5000 train / 2000 valid samples drawn per seed from the D_n train / valid splits.

Example:
    python transfer.py --kind RzRy --D 1 --layers 1 2 3 4 --nq 4 --depths 1 --seeds 0 1 2 3 4 --lam 0.1
"""
import argparse
from itertools import product

import torch
import pennylane as qml

import _bootstrap  # noqa: F401
from ani_transfer.ani1x import ANI1xDataset, BatchLoader
from ani_transfer.ef_paths import (
    KINDS, PRETRAIN_MODEL_DIR, TRANSFER_LOG_DIR, TRANSFER_MODEL_DIR,
    make_dirs, pretrain_name, transfer_name, weight_shapes,
)
from ani_transfer.ef_train import train_ef
from ani_transfer.Model_func import fix_seed
from ani_transfer.quantum_model import RyCircuit, RzRyCircuit
from ani_transfer.transfer_model import TransferANI

CIRCUITS = {"Ry": RyCircuit, "RzRy": RzRyCircuit}


def build_transfer_model(kind, n_layer, nq, depth, lam, device, lr, clamp_eps):
    """Returns (model, optimizers, schedulers) with L_pre loaded and frozen."""
    ckpt = PRETRAIN_MODEL_DIR / f"best_{pretrain_name(n_layer + 1, nq, lam)}.pt"
    inst = TransferANI(n_layer, nq, device, lr=lr)
    if kind == "classic":
        model, opt_w, sch_w, opt_b, sch_b = inst.transfer_clayer(ckpt)
        return model.to(device), [opt_w, opt_b], [sch_w, sch_b]
    circuit = CIRCUITS[kind](qml.device("default.qubit", wires=nq), depth, clamp_eps=clamp_eps)
    model, opt_w, sch_w = inst.transfer_qlayer(circuit, weight_shapes(kind, depth, nq), ckpt)
    return model.to(device), [opt_w], [sch_w]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--kind", choices=KINDS, required=True)
    parser.add_argument("--D", type=int, nargs="+", default=[1, 2, 3, 4])
    parser.add_argument("--layers", type=int, nargs="+", default=[1, 2, 3, 4])
    parser.add_argument("--nq", type=int, nargs="+", default=[4])
    parser.add_argument("--depths", type=int, nargs="+", default=[1], help="ignored for classic")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--lam", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=None, help="default: 1e-4 classic, 1e-3 quantum")
    parser.add_argument("--n-train", type=int, default=5000)
    parser.add_argument("--n-valid", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--clamp-eps", type=float, default=1e-6)
    parser.add_argument("--skip-existing", action="store_true", help="skip runs that already finished")
    parser.add_argument("--tag", default="", help="suffix for output names (e.g. _smoke)")
    args = parser.parse_args()

    lr = args.lr if args.lr is not None else (1e-4 if args.kind == "classic" else 1e-3)
    # pennylane default.qubit runs on CPU; the classic model may use the GPU
    device = torch.device("cuda" if args.kind == "classic" and torch.cuda.is_available() else "cpu")
    depths = [0] if args.kind == "classic" else args.depths
    make_dirs()

    ds = ANI1xDataset()
    for data_No in args.D:
        train_all = ds.indices("train", data_No)
        valid_all = ds.indices("valid", data_No)
        for nq, n_layer, depth, seed in product(args.nq, args.layers, depths, args.seeds):
            name = transfer_name(args.kind, data_No, n_layer, nq, depth, seed, args.lam) + args.tag
            done = TRANSFER_LOG_DIR / f"{name}.done"
            if args.skip_existing and done.exists():
                print("skip", name)
                continue

            train_idx = ds.subsample(train_all, args.n_train, seed)
            valid_idx = ds.subsample(valid_all, args.n_valid, seed + 1000)
            training = BatchLoader(ds, train_idx, args.batch_size, seed=seed, cache=True)
            validation = BatchLoader(ds, valid_idx, args.batch_size, cache=True)

            fix_seed(seed)
            model, optimizers, schedulers = build_transfer_model(
                args.kind, n_layer, nq, depth, args.lam, device, lr, args.clamp_eps)
            print(f"=== {name}: train {len(train_idx)} / valid {len(valid_idx)}, device {device}")
            train_ef(
                model, training, validation, optimizers, schedulers, args.lam, device,
                log_path=TRANSFER_LOG_DIR / f"{name}.tsv",
                best_path=TRANSFER_MODEL_DIR / f"best_{name}.pt",
                max_epochs=args.epochs,
            )
            done.touch()


if __name__ == "__main__":
    main()
