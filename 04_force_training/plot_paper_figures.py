"""The two E+F figures of Appendix B (ANI-1x, n_q = 4, d = 1, 100-epoch pretraining).

Reads the per-seed test RMSEs written by evaluate.py (results/EF_test/*.csv) and draws them with the
look of the main-text figures (plot_ani_results.py): seaborn dark-grid theme, Arial, seaborn default
palette (Classical blue / Ry orange / RzRy green), bars = mean over the 5 transfer seeds with seaborn's
default 95 % bootstrap CI. No in-figure titles (the LaTeX caption names the setting).

    python plot_paper_figures.py

Writes to results/paper_figures/:
  appendix_improvement_dataset_EF.png  improvement over L_pre on D1-D4 (l = 1, lam = 0.1)
  appendix_l_dependence_EF.png         test RMSE on D1 vs l (lam = 0 | lam = 0.1)

Improvement = L_pre test RMSE on D_n minus the transferred model's test RMSE (per seed).
L_pre is one model per (D_n, l); its black line has no CI.

It also prints the relative differences (RMSE_classical - RMSE_RzRy) / RMSE_classical of the quantum
model (n_q = 4, d = 1) that the text quotes, next to those of the energy-only ANI study
(02_ani_dataset_results/*.pickle), and the test RMSE of the pretrained models on D1.
"""
import pickle

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import _bootstrap  # noqa: F401
from ani_transfer.paths import PROJECT_ROOT, RESULTS_DIR

OUT_DIR = RESULTS_DIR / "paper_figures"
TEST_DIR = RESULTS_DIR / "EF_test"
NQ, DEPTH = 4, 1
KINDS = ("classic", "Ry", "RzRy")
LABELS = {"classic": "Classical", "Ry": "Ry", "RzRy": "RzRy"}
METRICS = (("e_rmse", "Energy", "kcal/mol"), ("f_rmse", "Force", "kcal/mol/Å"))

# Same look as plot_ani_results.py / notebook/figure.ipynb: seaborn theme + Arial (math text too).
sns.set_theme(style="darkgrid", font="Arial", font_scale=1.2)
plt.rcParams.update({
    "mathtext.fontset": "custom", "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold",
})
PALETTE = dict(zip(KINDS, sns.color_palette()[:3]))


def load():
    df = pd.concat([pd.read_csv(p) for p in sorted(TEST_DIR.glob("*.csv"))], ignore_index=True)
    return df[df["nq"] == NQ]


def transfer(df, kind, lam, D, l, metric):
    depth = 0 if kind == "classic" else DEPTH
    sel = df[(df.kind == kind) & (df.lam == lam) & (df.D == D) & (df.n_layer == l) & (df.depth == depth)]
    assert len(sel) == 5, (kind, lam, D, l, len(sel))
    return sel.sort_values("seed")[metric].to_numpy()


def pretrain(df, lam, D, l, metric):
    sel = df[(df.kind == "pretrain") & (df.lam == lam) & (df.D == D) & (df.n_layer == l)]
    assert len(sel) == 1, (lam, D, l, len(sel))
    return float(sel[metric].iloc[0])


def records(df, lam, xs, x_to_Dl, metric, improvement):
    rows = []
    for x in xs:
        D, l = x_to_Dl(x)
        base = pretrain(df, lam, D, l, metric)
        for kind in KINDS:
            for v in transfer(df, kind, lam, D, l, metric):
                rows.append({"x": x, "model": LABELS[kind], "value": base - v if improvement else v})
    return pd.DataFrame(rows)


def bars(ax, rec, hue_order):
    sns.barplot(data=rec, x="x", y="value", hue="model", hue_order=hue_order,
                palette={LABELS[k]: PALETTE[k] for k in KINDS}, ax=ax, seed=0)   # fixed bootstrap seed
    ax.get_legend().remove()
    ax.set_xlabel("")
    ax.set_ylabel("")


def lpre_lines(ax, xs, values, width=0.4):
    for g, v in enumerate(values):
        ax.hlines(v, g - width, g + width, color="black", lw=2.2, zorder=5)


def fig_improvement(df, lam=0.1, Ds=(1, 2, 3, 4), l=1):
    fig, axes = plt.subplots(2, 1, figsize=(6.4, 7.2), sharex=True)
    order = [LABELS[k] for k in KINDS]
    for ax, (metric, name, unit) in zip(axes, METRICS):
        bars(ax, records(df, lam, Ds, lambda D: (D, l), metric, improvement=True), order)
        ax.axhline(0, color="black", lw=1.0)
        ax.set_ylabel(f"{name} improvement ({unit})")
    axes[-1].set_xlabel("Dataset No.")
    fig.legend(handles=[Patch(facecolor=PALETTE[k], label=LABELS[k]) for k in KINDS], loc="upper center",
               ncol=3, frameon=True, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    path = OUT_DIR / "appendix_improvement_dataset_EF.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("wrote", path)


def fig_l_dependence(df, D=1, layers=(1, 2, 3, 4), lams=(0.0, 0.1)):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.4), sharey="row")
    order = [LABELS[k] for k in KINDS]
    for i, (metric, name, unit) in enumerate(METRICS):
        for j, lam in enumerate(lams):
            ax = axes[i, j]
            bars(ax, records(df, lam, layers, lambda l: (D, l), metric, improvement=False), order)
            lpre_lines(ax, layers, [pretrain(df, lam, D, l, metric) for l in layers])
            if metric == "e_rmse":
                ax.axhline(1.0, color="black", lw=1.2, ls="--", zorder=1)
            ax.set_ylim(bottom=0)
            if i == 0:
                ax.set_title(r"$\lambda$ = 0 (energy only)" if lam == 0 else r"$\lambda$ = 0.1 (energy + force)")
            if i == 1:
                ax.set_xlabel(r"# of layer ($l$)")
        axes[i, 0].set_ylabel(f"{name} RMSE ({unit})")
    handles = [Patch(facecolor=PALETTE[k], label=LABELS[k]) for k in KINDS]
    handles += [Line2D([], [], color="black", lw=2.2, label=r"$\mathcal{L}_{pre}$ (before transfer)"),
                Line2D([], [], color="black", lw=1.2, ls="--", label="1 kcal/mol")]
    fig.legend(handles=handles, loc="upper center", ncol=5, frameon=True, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    path = OUT_DIR / "appendix_l_dependence_EF.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("wrote", path)


def print_relative_differences(df):
    """Relative difference of RzRy vs. classical, in % of the classical RMSE (seed-averaged RMSEs)."""
    ani = PROJECT_ROOT / "02_ani_dataset_results"
    cc = pickle.load(open(ani / "CC_rmse_dict.pickle", "rb"))
    qc = pickle.load(open(ani / "QC_rmse_dict_RzRy.pickle", "rb"))
    pre = pickle.load(open(ani / "PRE_rmse_dict.pickle", "rb"))
    conditions = [(D, l) for D in (1, 2, 3, 4) for l in (1, 2, 3, 4)]

    def ani_rel(D, l):
        c, q = np.mean(cc[f"s0{D}_{NQ}qu_{l}layer"]), np.mean(qc[f"s0{D}_{NQ}qu_{l}layer_{DEPTH}depth"])
        return 100 * (c - q) / c

    def ef_rel(lam, metric):
        def rel(D, l):
            c, q = transfer(df, "classic", lam, D, l, metric).mean(), transfer(df, "RzRy", lam, D, l, metric).mean()
            return 100 * (c - q) / c
        return rel

    rows = [("ANI,    energy", ani_rel)] + [(f"ANI-1x lambda = {lam:g}, {name}", ef_rel(lam, metric))
                                           for lam in (0.1, 0.0) for metric, name in (("e_rmse", "energy"), ("f_rmse", "force"))]
    print(f"\nRelative difference (RMSE_classical - RMSE_RzRy) / RMSE_classical [%], n_q = {NQ}, d = {DEPTH}")
    print(f"{'':<30s}{'D1, l=1':>9s}{'mean of 16':>12s}{'RzRy better':>13s}")
    for name, rel in rows:
        vals = [rel(D, l) for D, l in conditions]
        print(f"{name:<30s}{rel(1, 1):9.1f}{np.mean(vals):12.1f}{sum(v > 0 for v in vals):10d} / 16")
    print("(mean of 16 = mean over D1-D4 x l = 1-4)")
    print("\nTest RMSE of the pretrained L_pre on D1, l = 1 [kcal/mol]")
    print(f"  {'ANI (energy only)':<30s}{pre[f's01_{NQ}qu_1layer']:6.2f}")
    for lam in (0.0, 0.1):
        print(f"  {f'ANI-1x, lambda = {lam:g} pretraining':<30s}{pretrain(df, lam, 1, 1, 'e_rmse'):6.2f}")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load()
    fig_improvement(df)
    fig_l_dependence(df)
    print_relative_differences(df)


if __name__ == "__main__":
    main()
