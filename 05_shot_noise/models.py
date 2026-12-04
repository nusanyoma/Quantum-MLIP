"""Load the trained transfer models and split them into deterministic parts + Q.

Two model families (both D1, n_q = 4, l = 1, d = 1, R_z R_y circuit, 5 seeds), all read-only:

paper  energy-only models of the main text (ANI-1):  model/{Classic,Classic_transfer,Quantum_transfer}
ef     E+F models of 04_force_training (ANI-1x, lambda = 0.1, 100-epoch pretraining of L_pre):
       model/EF_pretrain, model/EF_transfer

Results go to results/shot_noise (checkpoint / result roots follow QNNP_MODEL_DIR / QNNP_RESULTS_DIR).
"""
import numpy as np
import pennylane as qml
import torch
from torchani.units import hartree2kcalmol

import _bootstrap  # noqa: F401
from ani_transfer.ani1x import ANI1xDataset, BatchLoader
from ani_transfer.ef_paths import PRETRAIN_MODEL_DIR, TRANSFER_MODEL_DIR, pretrain_name, transfer_name
from ani_transfer.paths import MODEL_DIR, RESULTS_DIR
from ani_transfer.quantum_model import RzRyCircuit
from ani_transfer.transfer_model import TransferANI

import shotlib as sl

OUT_DIR = RESULTS_DIR / "shot_noise"

N_LAYER = 1          # transfer l
EF_LAM = 0.1
CLAMP_EPS = {"paper": None, "ef": 1e-6}   # as used when the models were trained


def families():
    """Model families that have been run into OUT_DIR."""
    return [f for f in ("paper", "ef") if (OUT_DIR / f"{f}_exact.csv").exists()]


def checkpoint_paths(family, kind, seed):
    """(pretrained L_pre checkpoint, transfer checkpoint)."""
    if family == "paper":
        pre = MODEL_DIR / "Classic" / "best_Default_nnp_shuffle_l2_lr0.001_sigmoid_un_selfE_4qu.pt"
        if kind == "classic":
            tr = MODEL_DIR / "Classic_transfer" / f"best_CC_s01_{N_LAYER}layer_4qu_seed{seed}.pt"
        else:
            tr = MODEL_DIR / "Quantum_transfer" / f"best_QC_s01_{N_LAYER}layer_4qu_d1_seed{seed}_{kind}.pt"
    elif family == "ef":
        pre = PRETRAIN_MODEL_DIR / f"best_{pretrain_name(N_LAYER + 1, sl.NQ, EF_LAM)}.pt"
        tr = TRANSFER_MODEL_DIR / f"best_{transfer_name(kind, 1, N_LAYER, sl.NQ, 1, seed, EF_LAM)}.pt"
    else:
        raise ValueError(family)
    return pre, tr


def load_model(family, kind, seed):
    """Full torchani-style model with the transfer checkpoint loaded (CPU, eval)."""
    pre, tr = checkpoint_paths(family, kind, seed)
    device = torch.device("cpu")
    inst = TransferANI(N_LAYER, sl.NQ, device)
    if kind == "classic":
        model = inst.transfer_clayer(pre)[0]
    else:
        circuit = RzRyCircuit(qml.device("default.qubit", wires=sl.NQ), 1, clamp_eps=CLAMP_EPS[family])
        model = inst.transfer_qlayer(circuit, {"weights": (1, 2, 2, sl.NQ)}, pre)[0]
    model.load_state_dict(torch.load(tr, map_location=device))
    return model.eval()


def split_quantum_model(model):
    """Per-element pieces: L_in (up to Sigmoid), Q weights, L_out (Linear nq -> 1)."""
    final_n = N_LAYER * 2
    ani = model[1]
    lin, qweights, wout, bout = {}, {}, {}, {}
    for e, name in enumerate(sl.SPECIES):
        seq = getattr(ani, name)
        lin[e] = torch.nn.Sequential(*list(seq.children())[:final_n])
        qweights[e] = seq[final_n].qnode_weights["weights"].detach().double().numpy().reshape(1, 2, 2, sl.NQ)
        wout[e] = seq[final_n + 1].weight.detach().double().numpy()[0]
        bout[e] = float(seq[final_n + 1].bias.detach().double().numpy()[0])
    return lin, qweights, wout, bout


# ---------------------------------------------------------------- data
def test_batches(family, batch_size=256):
    """Iterable of padded batch dicts (species, coordinates, energies[, forces]) of the D1 test set."""
    if family == "paper":
        from ani_transfer.read_dataset import get_data
        _, _, test = get_data(1, list(sl.SPECIES))
        return test.collate(batch_size).cache()
    ds = ANI1xDataset()
    return BatchLoader(ds, ds.indices("test", 1), batch_size, cache=True)


def _pad(arrays, A, fill=0):
    out = []
    for a in arrays:
        pad = [(0, 0), (0, A - a.shape[1])] + [(0, 0)] * (a.ndim - 2)
        out.append(np.pad(a, pad, constant_values=fill))
    return np.concatenate(out)


def extract(model, batches, clamp_eps, need_jac):
    """Deterministic part of the model on a test set.

    Returns padded numpy arrays (M molecules, A atoms): species (-1 pad), u (clamped
    L_in output, float64), e_ref, [f_ref], [du_dr (M, A, nq, A, 3)], plus the full
    model's own energies ``e_model`` (for validation).
    """
    lin, _, _, _ = split_quantum_model(model)
    res = {"species": [], "u": [], "e_ref": [], "e_model": [], "f_ref": [], "du_dr": []}
    for props in batches:
        species = props["species"]
        coords = props["coordinates"].float()
        if need_jac:
            coords = coords.detach().requires_grad_(True)
        B, A = species.shape
        _, aevs = model[0]((species, coords))
        u = torch.zeros(B, A, sl.NQ)
        for e in range(4):
            mask = species == e
            if mask.any():
                u = u.index_put(mask.nonzero(as_tuple=True), lin[e](aevs[mask]))
        if clamp_eps is not None:
            u = u.clamp(-1 + clamp_eps, 1 - clamp_eps)
        if need_jac:
            jac = np.zeros((B, A, sl.NQ, A, 3))
            for a in range(A):
                for k in range(sl.NQ):
                    g, = torch.autograd.grad(u[:, a, k].sum(), coords, retain_graph=True)
                    jac[:, a, k] = g.numpy()
            res["du_dr"].append(jac)
            res["f_ref"].append(props["forces"].numpy())
        with torch.no_grad():
            _, e_model = model((species, coords.detach()))
        res["species"].append(species.numpy())
        res["u"].append(u.detach().double().numpy())
        res["e_ref"].append(props["energies"].double().numpy())
        res["e_model"].append(e_model.double().numpy())
    A = max(s.shape[1] for s in res["species"])
    out = {
        "species": _pad(res["species"], A, -1),
        "u": _pad(res["u"], A),
        "e_ref": np.concatenate(res["e_ref"]),
        "e_model": np.concatenate(res["e_model"]),
    }
    if need_jac:
        out["f_ref"] = _pad(res["f_ref"], A)
        jac = np.concatenate([np.pad(j, [(0, 0), (0, A - j.shape[1]), (0, 0), (0, A - j.shape[3]), (0, 0)])
                              for j in res["du_dr"]])
        out["du_dr"] = jac
    return out


def build_cache(family, seed, need_jac, batch_size=256):
    """Everything the noise sweeps need for one quantum model: arrays + exact probabilities."""
    model = load_model(family, "RzRy", seed)
    _, qweights, wout, bout = split_quantum_model(model)
    data = extract(model, test_batches(family, batch_size), CLAMP_EPS[family], need_jac)
    species = data["species"]
    P0, Ps = sl.all_probs(data["u"], species, qweights)
    wo = np.zeros(species.shape + (sl.NQ,))
    bo = np.zeros(species.shape)
    for e in range(4):
        wo[species == e] = wout[e]
        bo[species == e] = bout[e]
    data.update(P0=P0, Ps=Ps, wout=wo, bout=bo, mask=(species >= 0).astype(np.float64))
    return data


def cache_path(family, seed):
    return OUT_DIR / "cache" / f"{family}_RzRy_seed{seed}.npz"


def classic_metrics(family, seed, batch_size=256):
    """Deterministic E (and F for the ef family) RMSE of the classic model [kcal/mol, kcal/mol/A]."""
    from ani_transfer.ef_train import evaluate as ef_evaluate
    model = load_model(family, "classic", seed)
    batches = test_batches(family, batch_size)
    if family == "ef":
        stats = ef_evaluate(model, batches, torch.device("cpu"), EF_LAM)
        return stats["e_rmse"], stats["f_rmse"]
    sq, n = 0.0, 0
    with torch.no_grad():
        for props in batches:
            _, e = model((props["species"], props["coordinates"].float()))
            sq += ((e - props["energies"].float()) ** 2).sum().item()
            n += e.shape[0]
    return hartree2kcalmol((sq / n) ** 0.5), float("nan")
