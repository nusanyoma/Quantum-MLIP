"""ANI-1x (wB97X/6-31G*) energies + forces: preprocessing, splits and batching.

The raw ``ani1x-release.h5`` (one group per chemical formula, keys
``atomic_numbers`` / ``coordinates`` / ``wb97x_dz.energy`` / ``wb97x_dz.forces``)
is converted once by :func:`prepare_cache` into a flat, ragged ``.npz`` cache:

- every conformer is assigned to train / valid / test (6:2:2, seed 42) once,
  globally, so a conformer in a D_n test set is never seen in pretraining;
- per-element self energies are fitted by least squares on the train split
  only and subtracted from the energies;
- D_n is the subset of conformers with n non-hydrogen atoms.

Units: energies in Hartree, coordinates in Angstrom, forces in Hartree/Angstrom.

:func:`export_test_subset` writes the small cache of the D1-D4 *test* conformers that is shipped
with the release assets; it has the same layout, so :class:`ANI1xDataset` reads either file
(the full cache is preferred when both exist).
"""
import pathlib

import numpy as np
import torch
import h5py

from ani_transfer.paths import ANI1X_H5, ANI1X_CACHE, ANI1X_TEST_CACHE

SPECIES_ORDER = ["H", "C", "N", "O"]
Z_TO_INDEX = {1: 0, 6: 1, 7: 2, 8: 3}
SPLITS = {"train": 0, "valid": 1, "test": 2}


def prepare_cache(h5_path=ANI1X_H5, cache_path=ANI1X_CACHE, seed=42, ratios=(0.6, 0.2, 0.2)):
    species, coords, forces, energies, natoms = [], [], [], [], []
    n_dropped = 0
    with h5py.File(h5_path, "r") as f:
        for name in f:
            g = f[name]
            z = g["atomic_numbers"][()]
            e = g["wb97x_dz.energy"][()]
            c = g["coordinates"][()]
            fo = g["wb97x_dz.forces"][()]
            ok = np.isfinite(e) & np.isfinite(fo).all(axis=(1, 2)) & np.isfinite(c).all(axis=(1, 2))
            n_dropped += int((~ok).sum())
            if not ok.any():
                continue
            idx = np.array([Z_TO_INDEX[int(a)] for a in z], dtype=np.int8)
            m = int(ok.sum())
            species.append(np.tile(idx, m))
            coords.append(c[ok].reshape(-1, 3))
            forces.append(fo[ok].reshape(-1, 3))
            energies.append(e[ok])
            natoms.append(np.full(m, len(z), dtype=np.int16))

    species = np.concatenate(species)
    coords = np.concatenate(coords).astype(np.float32)
    forces = np.concatenate(forces).astype(np.float32)
    energies = np.concatenate(energies).astype(np.float64)
    natoms = np.concatenate(natoms)
    offsets = np.concatenate([[0], np.cumsum(natoms, dtype=np.int64)[:-1]])

    # Element counts per conformer -> number of heavy atoms
    conf_id = np.repeat(np.arange(len(natoms)), natoms)
    counts = np.zeros((len(natoms), len(SPECIES_ORDER)), dtype=np.int64)
    np.add.at(counts, (conf_id, species.astype(np.int64)), 1)
    n_heavy = counts[:, 1:].sum(axis=1).astype(np.int16)

    # Global 6:2:2 split
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(natoms))
    n_train = int(ratios[0] * len(natoms))
    n_valid = int(ratios[1] * len(natoms))
    split = np.full(len(natoms), SPLITS["test"], dtype=np.int8)
    split[perm[:n_train]] = SPLITS["train"]
    split[perm[n_train:n_train + n_valid]] = SPLITS["valid"]

    # Self energies fitted on the train split only
    tr = split == SPLITS["train"]
    self_energies, *_ = np.linalg.lstsq(counts[tr].astype(np.float64), energies[tr], rcond=None)

    np.savez(
        cache_path,
        species=species, coordinates=coords, forces=forces, energies=energies,
        natoms=natoms, offsets=offsets, n_heavy=n_heavy, counts=counts,
        split=split, self_energies=self_energies,
    )
    print(f"Saved {len(natoms)} conformers ({n_dropped} dropped as non-finite) to {cache_path}")
    print("Self energies (H, C, N, O) [Hartree]:", self_energies)
    return cache_path


def export_test_subset(cache_path=ANI1X_CACHE, out_path=ANI1X_TEST_CACHE, max_heavy=4):
    """Write the test conformers with 1..max_heavy non-hydrogen atoms (D1-D4) as a small cache.

    Self energies are kept as fitted on the *full* train split, so the subtracted energies are
    identical to those of the full cache.
    """
    d = np.load(cache_path)
    keep = (d["split"] == SPLITS["test"]) & (d["n_heavy"] >= 1) & (d["n_heavy"] <= max_heavy)
    conf = np.flatnonzero(keep)
    natoms = d["natoms"][conf]
    offsets_old = d["offsets"][conf]
    atom_idx = (offsets_old[:, None] + np.arange(int(natoms.max()))[None, :])
    atom_idx = atom_idx[np.arange(int(natoms.max()))[None, :] < natoms[:, None]]   # row-major = conformer order
    out = {k: d[k][conf] for k in ("energies", "natoms", "n_heavy", "counts", "split")}
    out["species"] = d["species"][atom_idx]
    out["coordinates"] = d["coordinates"][atom_idx]
    out["forces"] = d["forces"][atom_idx]
    out["offsets"] = np.concatenate([[0], np.cumsum(natoms, dtype=np.int64)[:-1]])
    out["self_energies"] = d["self_energies"]
    np.savez_compressed(out_path, **out)
    print(f"Saved {len(conf)} test conformers (D1-D{max_heavy}) to {out_path}")
    return out_path

class ANI1xDataset:
    """Ragged in-memory ANI-1x with self energies subtracted."""

    def __init__(self, cache_path=None):
        if cache_path is None:
            cache_path = ANI1X_CACHE if ANI1X_CACHE.exists() else ANI1X_TEST_CACHE
        if not pathlib.Path(cache_path).exists():
            raise FileNotFoundError(
                f"{cache_path} not found: run ./download-assets.sh (test-set cache) or "
                "04_force_training/prepare_ani1x.py (full cache from ani1x-release.h5)")
        d = np.load(cache_path)
        self.species = d["species"]
        self.coordinates = d["coordinates"]
        self.forces = d["forces"]
        self.natoms = d["natoms"].astype(np.int64)
        self.offsets = d["offsets"]
        self.n_heavy = d["n_heavy"]
        self.split = d["split"]
        self.self_energies = d["self_energies"]
        self.energies = d["energies"] - d["counts"] @ self.self_energies

    def indices(self, split, n_heavy=None):
        mask = self.split == SPLITS[split]
        if not mask.any():
            raise RuntimeError(
                f"this cache has no '{split}' conformers (the shipped test-only cache is enough for "
                "evaluate.py and 05_shot_noise/; training needs the full cache from prepare_ani1x.py)")
        if n_heavy is not None:
            mask &= self.n_heavy == n_heavy
        return np.flatnonzero(mask)

    def subsample(self, idx, n, seed):
        """Random subset of size min(n, len(idx)), reproducible per seed."""
        rng = np.random.default_rng(seed)
        return rng.permutation(idx)[:min(n, len(idx))]

    def make_batch(self, b):
        n = self.natoms[b]
        n_max = int(n.max())
        pos = self.offsets[b][:, None] + np.arange(n_max)[None, :]
        mask = np.arange(n_max)[None, :] < n[:, None]
        pos = np.where(mask, pos, 0)
        species = np.where(mask, self.species[pos], -1).astype(np.int64)
        coords = np.where(mask[..., None], self.coordinates[pos], 0.0)
        forces = np.where(mask[..., None], self.forces[pos], 0.0)
        return {
            "species": torch.from_numpy(species),
            "coordinates": torch.from_numpy(coords.astype(np.float32)),
            "forces": torch.from_numpy(forces.astype(np.float32)),
            "energies": torch.from_numpy(self.energies[b]),
        }

    def batches(self, idx, batch_size, seed=None):
        """Fixed list of batch index arrays (shuffled once if seed is given)."""
        if seed is not None:
            idx = np.random.default_rng(seed).permutation(idx)
        return [idx[i:i + batch_size] for i in range(0, len(idx), batch_size)]


class BatchLoader:
    """Iterates the same batches every epoch, like torchani's ``collate().cache()``.

    With ``cache=True`` the padded tensors are kept in memory (for the small
    transfer sets); otherwise they are rebuilt from the ragged arrays per epoch.
    """

    def __init__(self, dataset, idx, batch_size, seed=None, cache=False):
        self.dataset = dataset
        self.batch_idx = dataset.batches(idx, batch_size, seed)
        self.n_samples = len(idx)
        self.cached = [dataset.make_batch(b) for b in self.batch_idx] if cache else None

    def __len__(self):
        return len(self.batch_idx)

    def __iter__(self):
        if self.cached is not None:
            yield from self.cached
        else:
            for b in self.batch_idx:
                yield self.dataset.make_batch(b)
