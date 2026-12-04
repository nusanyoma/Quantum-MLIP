"""Conditions under which the quantum layer helps: Delta vs pretrained-model RMSE.

Delta = RMSE_classical-transfer - RMSE_quantum-transfer (test set, kcal/mol),
mean over 5 seeds; error bars = 95% CI of the difference of means
(Welch t, 5+5 seeds). x = test RMSE of the pretrained L_pre on the same D_n
test set (PRE_rmse_dict.pickle, from pre_inference.py).

One figure per (ansatz, depth); 3 panels n_q = 4, 8, 12; colour = l,
marker = D_n. Spearman rho over the 16 points of each panel is annotated (no p-values).

Inputs (same directory): CC_rmse_dict.pickle, QC_rmse_dict_{Ry,RzRy}.pickle,
PRE_rmse_dict.pickle. Outputs: out/conditions_{ansatz}_d{d}.png and
out/conditions_summary.csv.

The pooled statistics printed at the end are the numbers quoted in the text, e.g.
"RzRy d=1: rho=0.75 ... #Delta>0 44/48", "RzRy d=5: rho=0.65", "Ry d=1 / d=5: #Delta>0 17/48".
"""
import pickle
import pathlib

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import pandas as pd
import seaborn as sns
from scipy import stats

# Same look as the existing paper figures (plot_ani_results.py / notebook/figure.ipynb):
# seaborn default theme + Arial; math text also rendered in Arial.
sns.set_theme(style="darkgrid", font="Arial", font_scale=1.2)
plt.rcParams.update({
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
})

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE / "out"
OUT.mkdir(exist_ok=True)


def load(name):
    with open(HERE / name, "rb") as f:
        return pickle.load(f)


CC = load("CC_rmse_dict.pickle")
QC = {"RzRy": load("QC_rmse_dict_RzRy.pickle"), "Ry": load("QC_rmse_dict_Ry.pickle")}
PRE = load("PRE_rmse_dict.pickle")

NQS = (4, 8, 12)
LS = (1, 2, 3, 4)
DS = (1, 2, 3, 4)
# ordered variable l: 4 steps of viridis (light -> dark = l 1 -> 4); adjacent OKLab dE >= 21,
# >= 18 under simulated protan/deutan/tritan vision (Blues gave only ~13)
L_COLORS = {l: plt.cm.viridis(v) for l, v in zip(LS, (0.88, 0.62, 0.33, 0.0))}
D_MARKERS = {1: "o", 2: "s", 3: "^", 4: "D"}


def delta_stats(D, nq, l, ansatz, depth):
    c = np.asarray(CC[f"s0{D}_{nq}qu_{l}layer"])
    q = np.asarray(QC[ansatz][f"s0{D}_{nq}qu_{l}layer_{depth}depth"])
    d = c.mean() - q.mean()
    vc, vq = c.var(ddof=1) / len(c), q.var(ddof=1) / len(q)
    se = np.sqrt(vc + vq)
    dof = (vc + vq) ** 2 / (vc ** 2 / (len(c) - 1) + vq ** 2 / (len(q) - 1))
    return d, stats.t.ppf(0.975, dof) * se, c.mean(), q.mean()


def figure(ansatz, depth, rows):
    recs = []
    for nq in NQS:
        for D in DS:
            for l in LS:
                x = PRE[f"s0{D}_{nq}qu_{l}layer"]
                d, ci, cm, qm = delta_stats(D, nq, l, ansatz, depth)
                rows.append((ansatz, depth, D, nq, l, x, cm, qm, d, ci))
                recs.append({"nq": nq, "l": f"$l = {l}$", "D": f"$D_{D}$", "x": x, "delta": d, "ci": ci,
                             "color": L_COLORS[l]})
    df = pd.DataFrame(recs)
    palette = {f"$l = {l}$": L_COLORS[l] for l in LS}
    markers = {f"$D_{D}$": D_MARKERS[D] for D in DS}

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), sharey=True)
    for i, (ax, nq) in enumerate(zip(axes, NQS)):
        sub = df[df.nq == nq]
        for _, r in sub.iterrows():
            ax.errorbar(r.x, r.delta, yerr=r.ci, fmt="none", ecolor=r.color,
                        elinewidth=1.2, capsize=2, zorder=2)
        sns.scatterplot(data=sub, x="x", y="delta", hue="l", style="D", palette=palette, markers=markers,
                        hue_order=list(palette), style_order=list(markers),
                        s=70, edgecolor="0.2", linewidth=0.6, ax=ax, zorder=3, legend=(i == 2))
        rho = stats.spearmanr(sub.x, sub.delta)[0]
        ax.axhline(0, color="black", ls="--", lw=1.2, zorder=1)
        ax.set_xscale("log")
        ax.set_xticks([0.6, 1, 2, 4, 6])
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_title(f"$n_q$ = {nq}")
        ax.set_xlabel("")
        ax.set_ylabel(r"$\Delta$ (kcal/mol)" if i == 0 else "")
        ax.text(0.04, 0.95, rf"$\rho$ = {rho:.2f}".replace("-", "\u2212"), transform=ax.transAxes, va="top")
    h, lab = axes[2].get_legend_handles_labels()
    keep = [(hh, ll) for hh, ll in zip(h, lab) if ll not in ("l", "D")]  # drop auto group titles
    axes[2].legend(*zip(*keep), loc="center left", bbox_to_anchor=(1.02, 0.5))
    fig.supxlabel("Pretrained-model test RMSE (kcal/mol)", fontsize=plt.rcParams["axes.labelsize"], y=0.06)
    fig.tight_layout()
    path = OUT / f"conditions_{ansatz}_d{depth}.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("wrote", path)


def main():
    rows = []
    for ansatz, depth in (("RzRy", 1), ("RzRy", 5), ("Ry", 1), ("Ry", 5)):
        figure(ansatz, depth, rows)
    with open(OUT / "conditions_summary.csv", "w") as f:
        f.write("ansatz,depth,D,nq,l,pre_rmse,cc_rmse,qc_rmse,delta,ci95\n")
        for r in rows:
            f.write(",".join(str(v) if isinstance(v, (str, int)) else f"{v:.5f}" for v in r) + "\n")
    # pooled statistics for the text
    for ansatz, depth in (("RzRy", 1), ("RzRy", 5), ("Ry", 1), ("Ry", 5)):
        sel = [r for r in rows if r[0] == ansatz and r[1] == depth]
        x = np.array([r[5] for r in sel]); d = np.array([r[8] for r in sel]); cc = np.array([r[6] for r in sel])
        rho, p = stats.spearmanr(x, d)
        rho_rel, p_rel = stats.spearmanr(x, d / cc)
        print(f"{ansatz} d={depth}: rho={rho:.2f} (p={p:.1e}), rel rho={rho_rel:.2f} (p={p_rel:.1e}), "
              f"#Delta>0 {int((d > 0).sum())}/{len(d)}, range [{d.min():.3f}, {d.max():.3f}]")
        for lo, hi in ((0, 1.0), (1.0, 2.0), (2.0, 99)):
            m = (x >= lo) & (x < hi)
            if m.any():
                print(f"   pre RMSE [{lo},{hi}): n={m.sum()}, Delta range [{d[m].min():.3f}, {d[m].max():.3f}], "
                      f"median {np.median(d[m]):.3f}, x range [{x[m].min():.2f}, {x[m].max():.2f}]")


if __name__ == "__main__":
    main()
