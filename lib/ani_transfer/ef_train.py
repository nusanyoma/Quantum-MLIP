"""Energy + force (E+F) training utilities shared by pretraining and transfer learning.

Loss (TorchANI ``nnp_training_force.py`` form):

    L = mean_m( dE_m^2 / sqrt(N_m) ) + lam * mean_m( sum_{i,xyz} dF_mi^2 / N_m )

with forces F = -dE/dx obtained by autograd. ``lam = 0`` reproduces the
energy-only loss used in the paper.
"""
import math
import time

import numpy as np
import torch
from torchani.units import hartree2kcalmol


def energy_force(model, species, coordinates, need_forces=True, create_graph=False):
    if need_forces:
        coordinates = coordinates.detach().requires_grad_(True)
    _, energies = model((species, coordinates))
    forces = None
    if need_forces:
        forces = -torch.autograd.grad(energies.sum(), coordinates, create_graph=create_graph)[0]
    return energies, forces


def ef_loss(pred_e, true_e, pred_f, true_f, num_atoms, lam):
    e_loss = ((pred_e - true_e) ** 2 / num_atoms.sqrt()).mean()
    if pred_f is None:
        return e_loss, e_loss, torch.zeros_like(e_loss)
    f_loss = (((pred_f - true_f) ** 2).sum(dim=(1, 2)) / num_atoms).mean()
    return e_loss + lam * f_loss, e_loss, f_loss


def _to_device(properties, device):
    species = properties["species"].to(device)
    coordinates = properties["coordinates"].to(device).float()
    true_e = properties["energies"].to(device).float()
    true_f = properties["forces"].to(device).float()
    num_atoms = (species >= 0).sum(dim=1, dtype=true_e.dtype)
    return species, coordinates, true_e, true_f, num_atoms


def evaluate(model, loader, device, lam):
    """Loss, energy RMSE (kcal/mol) and per-component force RMSE (kcal/mol/A).

    Forces are always evaluated, also for energy-only (lam=0) models.
    """
    was_training = model.training
    model.train(False)
    loss_sum = e_sq = f_sq = 0.0
    n_conf = n_comp = 0
    with torch.enable_grad():
        for properties in loader:
            species, coordinates, true_e, true_f, num_atoms = _to_device(properties, device)
            pred_e, pred_f = energy_force(model, species, coordinates)
            loss, _, _ = ef_loss(pred_e.detach(), true_e, pred_f.detach(), true_f, num_atoms, lam)
            m = pred_e.shape[0]
            loss_sum += loss.item() * m
            e_sq += ((pred_e.detach() - true_e) ** 2).sum().item()
            f_sq += ((pred_f.detach() - true_f) ** 2).sum().item()
            n_conf += m
            n_comp += 3 * int(num_atoms.sum().item())
    model.train(was_training)
    return {
        "loss": loss_sum / n_conf,
        "e_rmse": hartree2kcalmol(math.sqrt(e_sq / n_conf)),
        "f_rmse": hartree2kcalmol(math.sqrt(f_sq / n_comp)),
    }


def predict(model, loader, device):
    """Per-conformer predicted / reference energies (Hartree) for a loader."""
    model.train(False)
    pred, true = [], []
    with torch.no_grad():
        for properties in loader:
            species, coordinates, true_e, _, _ = _to_device(properties, device)
            _, e = model((species, coordinates))
            pred.append(e.cpu().numpy())
            true.append(true_e.cpu().numpy())
    return np.concatenate(true), np.concatenate(pred)


LOG_HEADER = "epoch\tlr\ttrain_loss\ttrain_e_rmse\ttrain_f_rmse\tvalid_loss\tvalid_e_rmse\tvalid_f_rmse\ttime_s\n"


def train_ef(
    model,
    training,
    validation,
    optimizers,
    schedulers,
    lam,
    device,
    log_path,
    best_path,
    max_epochs=100,
    early_stopping_learning_rate=1e-10,
    latest_path=None,
):
    """Train with the E+F loss; LR schedule and best checkpoint use the valid loss.

    Same loop structure as the paper scripts: validate, (save best), step the
    plateau schedulers, then one pass over the fixed training batches. One
    extra validation is done after the last epoch. If ``latest_path`` is given
    the full training state is saved every epoch and resumed if present.
    """
    need_forces = lam > 0
    start_epoch = 1
    if latest_path is not None and latest_path.exists():
        state = torch.load(latest_path, map_location=device)
        model.load_state_dict(state["model"])
        for o, s in zip(optimizers, state["optimizers"]):
            o.load_state_dict(s)
        for s, ss in zip(schedulers, state["schedulers"]):
            s.load_state_dict(ss)
        start_epoch = state["epoch"] + 1
        print("Resuming from epoch", start_epoch)
    elif log_path.exists():
        log_path.unlink()
    if not log_path.exists():
        with open(log_path, "w") as f:
            f.write(LOG_HEADER)
    # a resumed run re-validates the epoch that the previous run already logged
    last_logged = -1
    if start_epoch > 1:
        last_row = log_path.read_text().splitlines()[-1].split("\t")[0]
        last_logged = int(last_row) if last_row.isdigit() else -1

    def log(epoch, train_stats, valid_stats, t0):
        if epoch <= last_logged:
            return
        lr = optimizers[0].param_groups[0]["lr"]
        row = [epoch, lr, train_stats["loss"], train_stats["e_rmse"], train_stats["f_rmse"],
               valid_stats["loss"], valid_stats["e_rmse"], valid_stats["f_rmse"], time.time() - t0]
        with open(log_path, "a") as f:
            f.write("\t".join(f"{v:.6g}" if isinstance(v, float) else str(v) for v in row) + "\n")
        print(f"epoch {epoch}: valid loss {valid_stats['loss']:.4e}, "
              f"E {valid_stats['e_rmse']:.4f} kcal/mol, F {valid_stats['f_rmse']:.4f} kcal/mol/A")

    def maybe_save_best(valid_stats):
        if schedulers[0].is_better(valid_stats["loss"], schedulers[0].best):
            torch.save(model.state_dict(), best_path)

    nan_stats = {"loss": float("nan"), "e_rmse": float("nan"), "f_rmse": float("nan")}
    train_stats = nan_stats
    t0 = time.time()
    epoch = start_epoch - 1
    for epoch in range(start_epoch, max_epochs + 1):
        valid_stats = evaluate(model, validation, device, lam)
        log(epoch - 1, train_stats, valid_stats, t0)

        if optimizers[0].param_groups[0]["lr"] < early_stopping_learning_rate:
            break
        maybe_save_best(valid_stats)
        for s in schedulers:
            s.step(valid_stats["loss"])

        loss_sum = e_sq = f_sq = 0.0
        n_conf = n_comp = 0
        n_skipped = 0
        for properties in training:
            species, coordinates, true_e, true_f, num_atoms = _to_device(properties, device)
            pred_e, pred_f = energy_force(model, species, coordinates, need_forces, create_graph=True)
            loss, _, _ = ef_loss(pred_e, true_e, pred_f, true_f, num_atoms, lam)
            if not torch.isfinite(loss):
                n_skipped += 1
                continue
            for o in optimizers:
                o.zero_grad()
            loss.backward()
            for o in optimizers:
                o.step()
            m = pred_e.shape[0]
            loss_sum += loss.item() * m
            e_sq += ((pred_e.detach() - true_e) ** 2).sum().item()
            if need_forces:
                f_sq += ((pred_f.detach() - true_f) ** 2).sum().item()
            n_conf += m
            n_comp += 3 * int(num_atoms.sum().item())
        if n_skipped:
            print(f"WARNING: skipped {n_skipped} batches with non-finite loss in epoch {epoch}")
        train_stats = {
            "loss": loss_sum / max(n_conf, 1),
            "e_rmse": hartree2kcalmol(math.sqrt(e_sq / max(n_conf, 1))),
            "f_rmse": hartree2kcalmol(math.sqrt(f_sq / n_comp)) if need_forces and n_comp else float("nan"),
        }
        if latest_path is not None:
            torch.save({
                "epoch": epoch,
                "model": model.state_dict(),
                "optimizers": [o.state_dict() for o in optimizers],
                "schedulers": [s.state_dict() for s in schedulers],
            }, latest_path)
    else:
        valid_stats = evaluate(model, validation, device, lam)
        log(epoch, train_stats, valid_stats, t0)
        maybe_save_best(valid_stats)
    print("Calculation time:", time.time() - t0)
