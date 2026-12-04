"""Sanity checks of the shot-noise machinery (run before trusting the sweeps).

a  S = infinity: exact RMSEs of the RzRy / classic models (ef family: same as the test CSVs of
   04_force_training/evaluate.py)
b0 the exact probabilities agree with an independent numpy state-vector simulator
b  the multinomial sampler agrees with PennyLane's own finite-shot execution of the
   *model's* circuit (mean and covariance of the Z estimates)
c  parameter-shift Jacobian dQ/du == autograd Jacobian of the model's circuit
d  distribution of u and of the acos amplification 1/sqrt(1-u^2)
e  force rebuilt from the parameter-shift Jacobian == autograd force of the full model

    python sanity_checks.py          # needs the caches of precompute.py (both families)
"""
import numpy as np
import pandas as pd
import pennylane as qml
import torch
from torchani.units import hartree2kcalmol as h2k

import models as M
import shotlib as sl
from ani_transfer.ef_train import energy_force
from ani_transfer.paths import RESULTS_DIR
from ani_transfer.quantum_model import RzRyCircuit

REPORT = []


def say(*a):
    line = " ".join(str(x) for x in a)
    print(line, flush=True)
    REPORT.append(line)


def check_a():
    say("== (a) exact (S = inf) RMSEs of the RzRy and classic models")
    for fam in M.families():
        ex = pd.read_csv(M.OUT_DIR / f"{fam}_exact.csv")
        cl = pd.read_csv(M.OUT_DIR / f"{fam}_classic.csv")
        say(f"{fam}: RzRy E {ex.e_rmse.mean():.4f}" + (f" F {ex.f_rmse.mean():.4f}" if fam == "ef" else "")
            + f" | classic E {cl.e_rmse.mean():.4f}" + (f" F {cl.f_rmse.mean():.4f}" if fam == "ef" else ""))
    csv = RESULTS_DIR / "EF_test" / "RzRy_lam0.1_nq4.csv"
    csvc = csv.with_name("classic_lam0.1_nq4.csv")
    if "ef" in M.families() and csv.exists() and csvc.exists():
        for name, path in (("RzRy", csv), ("classic", csvc)):
            t = pd.read_csv(path)
            t = t[(t.D == 1) & (t.n_layer == 1)].sort_values("seed")
            mine = pd.read_csv(M.OUT_DIR / ("ef_exact.csv" if name == "RzRy" else "ef_classic.csv")).sort_values("seed")
            say(f"   EF_test csv {name}: max |dE| {np.abs(t.e_rmse.values - mine.e_rmse.values).max():.2e}, "
                f"max |dF| {np.abs(t.f_rmse.values - mine.f_rmse.values).max():.2e} (kcal/mol, per seed)")


def _ry(t):
    c, s = np.cos(t / 2), np.sin(t / 2)
    return np.array([[c, -s], [s, c]], dtype=complex)


def _rz(t):
    return np.diag([np.exp(-0.5j * t), np.exp(0.5j * t)])


def _apply1(psi, g, q):
    return np.moveaxis(np.tensordot(g, psi, axes=([1], [q])), 0, q)


def _cnot(psi, c, t):
    psi = psi.copy()
    idx = [slice(None)] * 4
    idx[c] = 1
    ax = t if t < c else t - 1
    psi[tuple(idx)] = np.flip(psi[tuple(idx)], axis=ax)
    return psi


def reference_probs(phi, theta):
    """Independent numpy simulation of the RzRy circuit (same gate order as quantum_model.py)."""
    out = np.zeros((len(phi), 2 ** sl.NQ))
    for b, ph in enumerate(phi):
        psi = np.zeros((2,) * sl.NQ, complex)
        psi[(0,) * sl.NQ] = 1
        for k in range(sl.NQ):
            psi = _apply1(psi, _ry(ph[k]), k)
        for k in range(sl.NQ):
            psi = _apply1(psi, _rz(ph[k]), k)
        for lay in theta:
            for i in (0, 2):
                psi = _cnot(psi, i, i + 1)
            psi = _cnot(psi, 1, 2)
            for k in range(sl.NQ):
                psi = _apply1(psi, _rz(lay[0][0][k]), k)
            for k in range(sl.NQ):
                psi = _apply1(psi, _ry(lay[0][1][k]), k)
            psi = _cnot(psi, 1, 2)
            for i in (0, 2):
                psi = _cnot(psi, i, i + 1)
            for k in range(sl.NQ):
                psi = _apply1(psi, _rz(lay[1][0][k]), k)
            for k in range(sl.NQ):
                psi = _apply1(psi, _ry(lay[1][1][k]), k)
        out[b] = np.abs(psi.reshape(-1)) ** 2
    return out


def check_b0(seed=0, n=40):
    say("== (b0) exact probabilities: PennyLane (shotlib) vs independent numpy simulator")
    for fam in M.families():
        d = np.load(M.cache_path(fam, seed))
        _, qw, _, _ = M.split_quantum_model(M.load_model(fam, "RzRy", seed))
        worst = 0.0
        for e in range(4):
            sel = d["species"] == e
            if sel.any():
                phi = np.arccos(d["u"][sel][:n])
                worst = max(worst, np.abs(reference_probs(phi, qw[e]) - sl.circuit_probs(phi, phi, qw[e])).max())
        say(f"   {fam}: max |dp| = {worst:.1e}")


def _patch_pennylane_sampler():
    """PennyLane 0.32 evolves the state with a ~4e-8 norm drift when trainable RZ angles are scalars,
    which its own sampler (np.random.choice) rejects; renormalise before sampling (does not change
    the physics - see b0)."""
    from pennylane.devices import DefaultQubit
    orig = DefaultQubit.sample_basis_states

    def patched(self, number_of_states, state_probability):
        return orig(self, number_of_states, state_probability / state_probability.sum(-1, keepdims=True))
    DefaultQubit.sample_basis_states = patched


def check_b(family=None, seed=0, n_draw=4000, atoms=(0, 1, 2)):
    family = family or M.families()[0]
    say(f"== (b) multinomial sampler vs PennyLane finite-shot execution of the model circuit ({family})")
    _patch_pennylane_sampler()
    d = np.load(M.cache_path(family, seed))
    m = d["mask"] > 0
    spc, u = d["species"][m], d["u"][m]
    model = M.load_model(family, "RzRy", seed)
    _, qw, _, _ = M.split_quantum_model(model)
    for shots in (100, 1000):
        dev = qml.device("default.qubit", wires=sl.NQ, shots=shots)
        # the model's own circuit function, re-wrapped for finite-shot execution (the original
        # QNode is hard-wired to diff_method="backprop", which needs shots=None)
        base = RzRyCircuit(qml.device("default.qubit", wires=sl.NQ), 1, clamp_eps=M.CLAMP_EPS[family]).q_circuit()
        circuit = qml.QNode(base.func, dev, interface="torch", diff_method=None)
        worst = 0.0
        for i in atoms:
            ui = np.tile(u[i], (n_draw, 1))
            theta = torch.tensor(qw[int(spc[i])], dtype=torch.float64)
            with torch.no_grad():
                out = circuit(torch.as_tensor(ui), theta)
            z_pl = np.stack([np.asarray(o, dtype=float) for o in out], axis=1)   # (n_draw, nq)
            p = np.tile(sl.all_probs(u[i][None, None], spc[i][None, None], {int(spc[i]): qw[int(spc[i])]})[0][0, 0],
                        (n_draw, 1))
            z_me = sl.sample_z(p, shots, np.random.default_rng(1))
            se = np.sqrt((z_pl.var(0) + z_me.var(0)) / n_draw)
            dm = np.abs(z_pl.mean(0) - z_me.mean(0)) / se
            c_pl, c_me = np.cov(z_pl.T), np.cov(z_me.T)
            dc = np.abs(c_pl - c_me).max() / np.abs(c_pl).max()
            worst = max(worst, dm.max())
            say(f"   S={shots:5d} atom {i}: max |mean diff|/s.e. = {dm.max():.2f}, max rel. cov diff = {dc:.3f}")
        say(f"   -> S={shots}: worst mean deviation {worst:.2f} standard errors (expect < ~4)")


def check_c(family="ef", seed=0, n_atoms=40):
    say("== (c) parameter-shift Jacobian vs autograd of the model's circuit")
    d = np.load(M.cache_path(family, seed))
    m = d["mask"] > 0
    spc, u, ps = d["species"][m][:n_atoms], d["u"][m][:n_atoms], d["Ps"][m][:n_atoms]
    model = M.load_model(family, "RzRy", seed)
    _, qw, _, _ = M.split_quantum_model(model)
    circuit = RzRyCircuit(qml.device("default.qubit", wires=sl.NQ), 1, clamp_eps=M.CLAMP_EPS[family]).q_circuit()
    worst = 0.0
    for i in range(len(u)):
        theta = torch.tensor(qw[int(spc[i])], dtype=torch.float64)
        f = lambda x: torch.stack(list(circuit(x, theta)))               # noqa: E731
        j_ad = torch.autograd.functional.jacobian(f, torch.as_tensor(u[i])).numpy()   # (j, k)
        j_ps = sl.jacobian_u(sl.exact_z(ps[i]), u[i])
        worst = max(worst, np.abs(j_ad - j_ps).max())
    say(f"   {len(u)} atoms: max |J_ps - J_autograd| = {worst:.2e}")


def check_d():
    say("== (d) u and acos amplification 1/sqrt(1-u^2)")
    for fam in M.families():
        ex = []
        for seed in range(5):
            d = np.load(M.cache_path(fam, seed))
            m = d["mask"] > 0
            ex.append(d["u"][m])
        u = np.concatenate(ex)
        amp = 1 / np.sqrt(1 - u ** 2)
        q = np.percentile(u, [0, 1, 50, 99, 100])
        qa = np.percentile(amp, [50, 90, 99, 99.9, 100])
        say(f"   {fam}: u min/1%/50%/99%/max = {np.round(q, 3).tolist()}; "
            f"fraction u>0.99: {np.mean(u > 0.99):.4f}")
        say(f"   {fam}: amplification 50/90/99/99.9/100 % = {np.round(qa, 2).tolist()}")


def check_e(seed=0):
    say("== (e) force from parameter-shift Jacobian vs autograd force of the full model (ef, seed 0)")
    d = np.load(M.cache_path("ef", seed))
    mask = d["mask"]
    jac = sl.jacobian_u(sl.exact_z(d["Ps"]), d["u"])
    f_ps = sl.force_from_c(sl.coefficients(jac, d["wout"]), d["du_dr"], mask)
    model = M.load_model("ef", "RzRy", seed)
    fm = []
    for p in M.test_batches("ef", 1024):
        _, f = energy_force(model, p["species"], p["coordinates"].float())
        fm.append(f.detach().numpy())
    fm = np.concatenate(fm)
    fm = np.pad(fm, [(0, 0), (0, f_ps.shape[1] - fm.shape[1]), (0, 0)])
    say(f"   max |F_ps - F_autograd| = {h2k(np.abs((f_ps - fm) * mask[..., None]).max()):.2e} kcal/mol/A")


if __name__ == "__main__":
    check_a()
    check_b0()
    check_b()
    check_c()
    check_d()
    check_e()
    (M.OUT_DIR / "sanity_report.txt").write_text("\n".join(REPORT) + "\n")
