"""Inference-time shot noise for the QCL layer Q of the hybrid ANI model.

Model structure (one network per element)::

    AEV -> L_in (... -> Linear -> Sigmoid) -> u in (0,1)^nq
        -> Q: RY(acos u_k), RZ(acos u_k) on qubit k, trainable layers, <Z_j>
        -> L_out (Linear nq -> 1) -> atomic energy;   E = sum of atomic energies

Everything before Q is deterministic and everything after Q is linear, so the
only random quantity is the vector of Z-expectation estimates of each circuit.
That allows a cheap but exact treatment of shot noise:

* the exact outcome probabilities p(b) (2^nq = 16 bit strings) of every circuit
  that has to be run on a device are computed once with PennyLane;
* a run with S shots is a multinomial draw Mult(S, p); all Z_j are estimated
  from the same shots (simultaneous measurement of all qubits);
* energy: one circuit per atom, E_noisy = sum_atoms w . Zhat + b;
* force: F = -sum_{a,k} c_{a,k} du_{a,k}/dr with c = sum_j w_j dQ_j/du_k. The
  4x4 Jacobian dQ/du is estimated by the parameter-shift rule. u_k enters two
  gates (RY and RZ), each shifted by +-pi/2 -> 16 circuits per atom, each with S
  shots. du/dr (AEV + L_in, deterministic) is precomputed once.

Because the estimators are unbiased, E[RMSE_noisy^2] = RMSE_exact^2 + sigma^2,
and sigma^2 follows from the multinomial covariance (see ``var_energy`` and
``var_force``).
"""
import numpy as np
import pennylane as qml
import torch
from torchani.units import hartree2kcalmol

import _bootstrap  # noqa: F401
from ani_transfer.quantum_model import (
    RY_layer, RZ_layer, entangling_layer, inverse_entangling_layer,
)

NQ = 4
SPECIES = ("H", "C", "N", "O")
SHIFT = np.pi / 2

# ZSIGN[b, j] = +1 / -1: eigenvalue of Z_j on bit string b (wire 0 = most significant bit)
ZSIGN = np.array([[1 - 2 * ((b >> (NQ - 1 - j)) & 1) for j in range(NQ)] for b in range(2 ** NQ)], dtype=np.float64)

_dev = qml.device("default.qubit", wires=NQ)


@qml.qnode(_dev, interface="torch")
def _probs_circuit(phi_y, phi_z, weights):
    """RzRy circuit of the paper (Table 1, type 2); RY and RZ angles passed separately."""
    qml.AngleEmbedding(phi_y, wires=range(NQ), rotation="Y")
    qml.AngleEmbedding(phi_z, wires=range(NQ), rotation="Z")
    for q_weight in weights:
        entangling_layer(NQ)
        RZ_layer(q_weight[0][0])
        RY_layer(q_weight[0][1])
        inverse_entangling_layer(NQ)
        RZ_layer(q_weight[1][0])
        RY_layer(q_weight[1][1])
    return qml.probs(wires=range(NQ))


def circuit_probs(phi_y, phi_z, weights):
    """Exact outcome probabilities, (B, 16) float64. phi_*: (B, nq); weights: (d, 2, 2, nq)."""
    with torch.no_grad():
        p = _probs_circuit(torch.as_tensor(phi_y, dtype=torch.float64),
                           torch.as_tensor(phi_z, dtype=torch.float64),
                           torch.as_tensor(weights, dtype=torch.float64))
    p = p.numpy()
    return p / p.sum(axis=-1, keepdims=True)


def exact_z(p):
    """<Z_j> from probabilities (..., 16) -> (..., nq)."""
    return p @ ZSIGN


def shifted_angles(phi):
    """The 16 parameter-shift variants of the embedding angles.

    Returns (phi_y, phi_z), each (4[k], 2[gate: RY, RZ], 2[shift: +, -], n, nq).
    """
    n = phi.shape[0]
    py = np.broadcast_to(phi, (NQ, 2, 2, n, NQ)).copy()
    pz = py.copy()
    for k in range(NQ):
        for s, sign in enumerate((+1.0, -1.0)):
            py[k, 0, s, :, k] += sign * SHIFT
            pz[k, 1, s, :, k] += sign * SHIFT
    return py, pz


def unshifted_probs(u, species, qweights):
    """Exact probabilities of the energy circuit only. u (..., A, nq), species (..., A) -> (..., A, 16)."""
    P0 = np.full(species.shape + (2 ** NQ,), 1.0 / 2 ** NQ)
    for e, theta in qweights.items():
        mask = species == e
        if mask.any():
            phi = np.arccos(u[mask])
            P0[mask] = circuit_probs(phi, phi, theta)
    return P0


def all_probs(u, species, qweights):
    """Exact probabilities of every circuit needed for energy and force.

    u: (M, A, nq) clamped inputs; species: (M, A) element index, -1 = padding;
    qweights: {element index: (d, 2, 2, nq)}.
    Returns P0 (M, A, 16) and Ps (M, A, 4[k], 2[gate], 2[shift], 16); padded atoms get
    the uniform distribution.
    """
    M, A, _ = u.shape
    P0 = np.full((M, A, 2 ** NQ), 1.0 / 2 ** NQ)
    Ps = np.full((M, A, NQ, 2, 2, 2 ** NQ), 1.0 / 2 ** NQ)
    for e, theta in qweights.items():
        mask = species == e
        if not mask.any():
            continue
        phi = np.arccos(u[mask])
        n = phi.shape[0]
        P0[mask] = circuit_probs(phi, phi, theta)
        py, pz = shifted_angles(phi)
        ps = circuit_probs(py.reshape(-1, NQ), pz.reshape(-1, NQ), theta).reshape(NQ, 2, 2, n, 2 ** NQ)
        Ps[mask] = np.moveaxis(ps, 3, 0)
    return P0, Ps


# ---------------------------------------------------------------- sampling
def sample_z(p, shots, rng):
    """Estimate <Z_j> from `shots` measurements of the circuits with probabilities p (..., 16)."""
    flat = p.reshape(-1, p.shape[-1])
    counts = rng.multinomial(shots, flat)
    return ((counts @ ZSIGN) / shots).reshape(p.shape[:-1] + (NQ,))


def dphi_du(u):
    """d acos(u)/du; u is clamped to [-1+eps, 1-eps] so this is finite."""
    return -1.0 / np.sqrt(1.0 - u ** 2)


def jacobian_u(Zs, u):
    """dQ_j/du_k (..., j, k) from the 16 shifted-circuit Z estimates Zs (..., k, gate, shift, j)."""
    dz_dphi = 0.5 * (Zs[..., 0, :] - Zs[..., 1, :]).sum(axis=-2)        # (..., k, j)
    return np.swapaxes(dz_dphi, -1, -2) * dphi_du(u)[..., None, :]       # (..., j, k)


def coefficients(jac, wout):
    """c_{a,k} = sum_j w_j dQ_j/du_k. jac (M, A, j, k), wout (M, A, j) -> (M, A, k)."""
    return np.einsum("maj,majk->mak", wout, jac)


def energy_from_z(z, wout, bout, mask):
    """Molecular energy [Hartree]: sum over real atoms of w.Z + b. z, wout (..., A, nq) -> (...)."""
    return ((np.einsum("...aj,...aj->...a", z, wout) + bout) * mask).sum(axis=-1)


def force_from_c(c, ju, mask):
    """F[m, b, x] = -sum_{a,k} c[m,a,k] du_{a,k}/dr_{b,x}  [Hartree/Angstrom]."""
    return -np.einsum("mak,makbx->mbx", c * mask[..., None], ju)


# ---------------------------------------------------------------- exact variances (per shot)
def _cov(p):
    """Covariance matrix of the Z-eigenvalue vector under distribution p (..., 16) -> (..., nq, nq)."""
    mean = p @ ZSIGN
    second = np.einsum("...b,bj,bk->...jk", p, ZSIGN, ZSIGN)
    return second - mean[..., :, None] * mean[..., None, :]


def var_energy(P0, wout, mask):
    """S * Var[E_noisy] per molecule [Hartree^2] (energy noise variance is this / S)."""
    var_atom = np.einsum("maj,majk,mak->ma", wout, _cov(P0), wout)
    return (var_atom * mask).sum(axis=1)


def var_force(Ps, wout, u, ju, mask):
    """S * Var[F[m,b,x]] [(Hartree/A)^2], shape (M, A, 3), for the parameter-shift force."""
    cov = _cov(Ps)                                                       # (M,A,k,gate,shift,j,j')
    var_w = np.einsum("maj,makgsjl,mal->makgs", wout, cov, wout)         # Var[w.Zhat] per circuit
    var_c = 0.25 * var_w.sum(axis=(-1, -2)) * dphi_du(u) ** 2            # (M, A, k)
    return np.einsum("makbx,mak->mbx", ju ** 2, var_c * mask[..., None])


def rmse_kcal(err_hartree):
    return hartree2kcalmol(float(np.sqrt(np.mean(np.square(err_hartree)))))
