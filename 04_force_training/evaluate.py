"""Test-set energy / force RMSE of the E+F models on D_n of ANI-1x.

``--kind pretrain`` evaluates L_pre itself (the baseline the transfer models
start from); the other kinds evaluate the best transfer checkpoints. Each call
writes one CSV under results/EF_test/ (``--out-dir`` writes elsewhere, e.g. to recompute the
supplied numbers without overwriting them); ``--summary`` aggregates all CSVs of that
directory (mean and std over seeds). Only the D1-D4 test sets are needed, so the test-only
cache of the release assets is sufficient.

Examples:
    python evaluate.py --kind pretrain --layers 1 2 3 4 --lam 0.1
    python evaluate.py --kind RzRy --layers 1 2 3 4 --depths 1 --lam 0.1
    python evaluate.py --summary
"""
import argparse
import pathlib
from itertools import product

import pandas as pd
import torch

import _bootstrap  # noqa: F401
from ani_transfer.ani1x import ANI1xDataset, BatchLoader
from ani_transfer.ef_paths import KINDS, PRETRAIN_MODEL_DIR, TRANSFER_MODEL_DIR, pretrain_name, transfer_name
from ani_transfer.ef_train import evaluate
from ani_transfer.paths import RESULTS_DIR
from ani_transfer.transfer_model import TransferANI
from transfer import build_transfer_model

OUT_DIR = RESULTS_DIR / "EF_test"
KEYS = ["kind", "lam", "D", "n_layer", "nq", "depth"]


def summarize(out_dir):
    df = pd.concat([pd.read_csv(p) for p in sorted(out_dir.glob("*.csv"))], ignore_index=True)
    summary = (df.groupby(KEYS)[["e_rmse", "f_rmse"]].agg(["mean", "std", "count"]).round(4))
    pd.set_option("display.width", 200)
    pd.set_option("display.max_rows", 500)
    print(summary)
    path = RESULTS_DIR / "EF_test_summary.csv" if out_dir == OUT_DIR else out_dir.parent / f"{out_dir.name}_summary.csv"
    summary.to_csv(path)
    print("wrote", path)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--kind", choices=("pretrain",) + KINDS)
    parser.add_argument("--D", type=int, nargs="+", default=[1, 2, 3, 4])
    parser.add_argument("--layers", type=int, nargs="+", default=[1, 2, 3, 4], help="transfer l (L_pre has l+1)")
    parser.add_argument("--nq", type=int, nargs="+", default=[4])
    parser.add_argument("--depths", type=int, nargs="+", default=[1])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--lam", type=float, default=0.1)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--clamp-eps", type=float, default=1e-6)
    parser.add_argument("--tag", default="")
    parser.add_argument("--out-dir", default=None,
                        help="directory of the per-call CSVs (default: results/EF_test)")
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()

    out_dir = pathlib.Path(args.out_dir) if args.out_dir else OUT_DIR
    if args.summary:
        summarize(out_dir)
        return
    if args.kind is None:
        parser.error("--kind is required unless --summary is given")

    out_dir.mkdir(parents=True, exist_ok=True)
    quantum = args.kind in ("Ry", "RzRy")
    device = torch.device("cuda" if not quantum and torch.cuda.is_available() else "cpu")
    depths = args.depths if quantum else [0]
    seeds = [None] if args.kind == "pretrain" else args.seeds

    ds = ANI1xDataset()
    rows = []
    for data_No in args.D:
        test = BatchLoader(ds, ds.indices("test", data_No), args.batch_size, cache=True)
        for nq, n_layer, depth, seed in product(args.nq, args.layers, depths, seeds):
            if args.kind == "pretrain":
                ckpt = PRETRAIN_MODEL_DIR / f"best_{pretrain_name(n_layer + 1, nq, args.lam)}.pt"
                if not ckpt.exists():
                    print("missing", ckpt.name)
                    continue
                model = TransferANI(n_layer, nq, device).load_ani(ckpt)
            else:
                name = transfer_name(args.kind, data_No, n_layer, nq, depth, seed, args.lam) + args.tag
                ckpt = TRANSFER_MODEL_DIR / f"best_{name}.pt"
                if not ckpt.exists():
                    print("missing", ckpt.name)
                    continue
                model, _, _ = build_transfer_model(
                    args.kind, n_layer, nq, depth, args.lam, device, 1e-3, args.clamp_eps)
                model.load_state_dict(torch.load(ckpt, map_location=device))
            stats = evaluate(model, test, device, args.lam)
            rows.append({"kind": args.kind, "lam": args.lam, "D": data_No, "n_layer": n_layer, "nq": nq,
                         "depth": depth, "seed": seed, "e_rmse": stats["e_rmse"], "f_rmse": stats["f_rmse"],
                         "n_test": test.n_samples})
            print(rows[-1])

    out = out_dir / f"{args.kind}_lam{args.lam:g}_nq{'-'.join(map(str, args.nq))}{args.tag}.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print("wrote", out)


if __name__ == "__main__":
    main()
