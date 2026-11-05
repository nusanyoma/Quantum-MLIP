"""Pretrain L_pre = L_out o L_in on the whole ANI-1x with the E+F loss.

Same architecture / optimizers / schedule as the paper's pretraining
(AdamW on weights, SGD on biases, lr 1e-3, ReduceLROnPlateau(0.5, patience 10),
100 epochs, batch 2560), but on ANI-1x and with the force term ``--lam``.
``--lam 0`` gives the energy-only control.

Example:
    python pretrain.py --layers 2 3 4 5 --nq 4 --lam 0.1
"""
import argparse

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim import lr_scheduler

import _bootstrap  # noqa: F401
from ani_transfer.ani1x import ANI1xDataset, BatchLoader
from ani_transfer.ef_paths import PRETRAIN_LOG_DIR, PRETRAIN_MODEL_DIR, make_dirs, pretrain_name
from ani_transfer.ef_train import train_ef
from ani_transfer.Model_func import fix_seed
from ani_transfer.transfer_model import TransferANI


def init_params(m):
    if isinstance(m, nn.Linear):
        nn.init.kaiming_normal_(m.weight, a=1.0)
        nn.init.zeros_(m.bias)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layers", type=int, nargs="+", default=[2, 3, 4, 5],
                        help="total linear layers of L_pre (transfer l + 1)")
    parser.add_argument("--nq", type=int, default=4)
    parser.add_argument("--lam", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=2560)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-train", type=int, default=None, help="subsample train/valid (smoke tests)")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    make_dirs()

    ds = ANI1xDataset()
    train_idx, valid_idx = ds.indices("train"), ds.indices("valid")
    if args.max_train is not None:
        train_idx = ds.subsample(train_idx, args.max_train, args.seed)
        valid_idx = ds.subsample(valid_idx, args.max_train // 3, args.seed)
    training = BatchLoader(ds, train_idx, args.batch_size, seed=args.seed)
    validation = BatchLoader(ds, valid_idx, args.batch_size)
    print(f"train {len(train_idx)} / valid {len(valid_idx)} conformers, device {device}")

    for l in args.layers:
        fix_seed(args.seed)
        model = TransferANI(l - 1, args.nq, device).build_ani()
        model[1].apply(init_params)

        weights = [p for n, p in model[1].named_parameters() if n.endswith("weight")]
        biases = [p for n, p in model[1].named_parameters() if n.endswith("bias")]
        optimizers = [optim.AdamW(weights, lr=args.lr), optim.SGD(biases, lr=args.lr)]
        schedulers = [lr_scheduler.ReduceLROnPlateau(o, factor=0.5, patience=10, threshold=1e-4)
                      for o in optimizers]

        name = pretrain_name(l, args.nq, args.lam)
        print("=== pretraining", name)
        train_ef(
            model, training, validation, optimizers, schedulers, args.lam, device,
            log_path=PRETRAIN_LOG_DIR / f"{name}.tsv",
            best_path=PRETRAIN_MODEL_DIR / f"best_{name}.pt",
            max_epochs=args.epochs,
            early_stopping_learning_rate=1e-5,
            latest_path=PRETRAIN_MODEL_DIR / f"latest_{name}.pt",
        )


if __name__ == "__main__":
    main()
