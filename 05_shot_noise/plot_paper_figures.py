"""The shot-noise figures of Appendix C (RMSE vs. number of shots per circuit S).

    python plot_paper_figures.py energy    # ANI model of the main text   -> appendix_shot_energy_paper.png
    python plot_paper_figures.py ef        # ANI-1x E+F model, energy and force -> appendix_shot_energy_force_ef.png

Reads results/shot_noise/{summary_*,*_exact,*_classic,sstar}.csv (analyze.py, precompute.py) and writes
results/paper_figures/. Markers: mean RMSE over 5 seeds x 20 noise draws; band: min-max of the 100 draws;
solid horizontal line: classical model (band: min-max over its 5 seeds); dotted line: exact RzRy model
(S = infinity); vertical line: S*.
"""
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

import models as M  # noqa: E402

sns.set_theme(style="darkgrid", font="Arial", font_scale=1.1)
plt.rcParams.update({
    "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold",
    "figure.facecolor": "white", "savefig.facecolor": "white",
    "axes.titlelocation": "left", "axes.titleweight": "regular", "lines.solid_capstyle": "round",
    "legend.frameon": False,
})
deep = sns.color_palette()
RZRY, CLASSIC = deep[2], deep[0]          # as in the bar charts: classical blue, R_z R_y green
SURFACE, INK, MUTED = "#EAEAF2", "black", "0.45"
OUT = pathlib.Path(M.RESULTS_DIR) / "paper_figures"


def fmt_shots(s):
    e = int(np.floor(np.log10(s)))
    c = s / 10 ** e
    return f"{c:.3g}×10$^{{{e}}}$" if c != 1 else f"10$^{{{e}}}$"


def rmse_panel(ax, name, family, m, unit, title):
    """RMSE vs. DFT of the shot-noise RzRy model (S = shots per circuit) against the classical model."""
    t = pd.read_csv(M.OUT_DIR / f"summary_{name}.csv")
    exact = pd.read_csv(M.OUT_DIR / f"{family}_exact.csv")[f"{m}_rmse"]
    classic = pd.read_csv(M.OUT_DIR / f"{family}_classic.csv")[f"{m}_rmse"]
    st = pd.read_csv(M.OUT_DIR / "sstar.csv")
    s_star = st[(st.quantity == name) & (st.criterion == "stable")].S_star.iloc[0]

    s = t.shots.values
    ax.fill_between(s, t.rmse_min, t.rmse_max, color=RZRY, alpha=0.15, lw=0, label="_range")
    ax.plot(s, t.rmse_mean, "o-", color=RZRY, ms=5.5, mec=SURFACE, mew=1.2, lw=1.2,
            label="RzRy, shot noise (5 seeds × 20 draws)")
    ax.axhline(exact.mean(), color=RZRY, lw=1.4, ls=(0, (1, 2)))
    ax.axhline(classic.mean(), color=CLASSIC, lw=2.0)
    ax.axhspan(classic.min(), classic.max(), color=CLASSIC, alpha=0.15, lw=0)
    x_lo, x_hi = s.min() * 0.7, s.max() * 1.6
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(x_lo, x_hi)
    ax.set_ylim(min(exact.mean(), classic.mean()) * 0.82, max(classic.mean() * 6, 12))
    box = dict(facecolor=SURFACE, edgecolor="none", pad=1.5, alpha=0.9)
    ax.text(x_hi / 1.15, classic.mean() * 1.05, f"Classical  {classic.mean():#.3g}", color=INK, ha="right",
            va="bottom", fontsize=9.5, bbox=box)
    ax.text(x_hi / 1.15, exact.mean() * 0.97, f"RzRy, exact (S = ∞)  {exact.mean():#.3g}", color=INK, ha="right",
            va="top", fontsize=9.5, bbox=box)
    if np.isfinite(s_star):
        ax.axvline(s_star, color=RZRY, lw=1.0)
        y_text = classic.mean() * 3.2
        label = f"S* = {fmt_shots(s_star)}"
        if s_star < 10 ** 6.5:
            ax.text(s_star * 1.08, y_text, label, color=INK, ha="left", va="center", fontsize=9, bbox=box)
        else:
            ax.text(s_star / 1.08, y_text, label, color=INK, ha="right", va="center", fontsize=9, bbox=box)
    ax.set_xlabel("shots per circuit, S")
    ax.set_ylabel(f"RMSE vs. DFT ({unit})")
    ax.set_title(title)
    ax.grid(which="minor", visible=False)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT / name)


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "energy"
    if which == "energy":
        fig, ax = plt.subplots(figsize=(7.2, 4.6))
        rmse_panel(ax, "E_paper", "paper", "e", "kcal/mol", "")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=1, fontsize=10)
        fig.tight_layout()
        save(fig, "appendix_shot_energy_paper.png")
    elif which == "ef":
        fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.6))
        rmse_panel(axes[0], "E_ef", "ef", "e", "kcal/mol", "(a) Energy")
        rmse_panel(axes[1], "F_ef", "ef", "f", "kcal/mol/Å", "(b) Force")
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=10)
        fig.tight_layout(rect=(0, 0.07, 1, 1))
        save(fig, "appendix_shot_energy_force_ef.png")
    else:
        sys.exit("usage: python plot_paper_figures.py [energy|ef]")


if __name__ == "__main__":
    main()
