"""Checkpoint / log names for the E+F (force) training runs in 04_force_training/."""
from ani_transfer.paths import MODEL_DIR, RESULTS_DIR

PRETRAIN_MODEL_DIR = MODEL_DIR / "EF_pretrain"
TRANSFER_MODEL_DIR = MODEL_DIR / "EF_transfer"
PRETRAIN_LOG_DIR = RESULTS_DIR / "EF_pretrain"
TRANSFER_LOG_DIR = RESULTS_DIR / "EF_transfer"

KINDS = ("classic", "Ry", "RzRy")


def pretrain_name(l, nq, lam):
    """l = total number of linear layers of L_pre (paper's transfer l + 1)."""
    return f"EF_pre_l{l}_{nq}qu_lam{lam:g}"


def transfer_name(kind, data_No, n_layer, nq, depth, seed, lam):
    d = "" if kind == "classic" else f"_d{depth}"
    return f"EF_{kind}_s0{data_No}_{n_layer}layer_{nq}qu{d}_seed{seed}_lam{lam:g}"


def weight_shapes(kind, depth, nq):
    return {
        "Ry": {"weights": (depth, 2, 1, nq)},
        "RzRy": {"weights": (depth, 2, 2, nq)},
        "Rot": {"weights": (depth, 2, nq, 3)},
    }[kind]


def make_dirs():
    for d in (PRETRAIN_MODEL_DIR, TRANSFER_MODEL_DIR, PRETRAIN_LOG_DIR, TRANSFER_LOG_DIR):
        d.mkdir(parents=True, exist_ok=True)
