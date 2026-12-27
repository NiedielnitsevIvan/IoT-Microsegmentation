"""
Figures 1-4 of the clustering-layer study (paper 2), drawn from the result tables.

Usage (from the repository root):
    python src/paper2_figures.py          # all four figures
    python src/paper2_figures.py 1 3      # only Figures 1 and 3

Reads   reports/comparison/results.csv, spectra.csv, resolution_sweep.csv
Writes  reports/paper2_figures/ (PDF with embedded fonts, PNG at 300 dpi):
    fig1_trajectories   mean FBR against mean wLMI reduction, one path per variant over sigma = 1..5
    fig2_fbr_vs_ari     FBR against zone-ARI per topology, with Pearson's r per scale
    fig3_spectra        leading eigenvalues of the normalized Laplacian per scale and noise level
    fig4_granularity    the resolution sweep of the modularity methods at operating noise

Encoding, the same in Figures 1, 2 and 4: color is the clustering family
(blue = spectral, orange = modularity, gray = no clustering layer), the marker
is the variant, and a dashed line marks the two single-layer variants
(spectral-only, pruning-only). Figure 3 uses a one-hue ramp for the ordered
noise levels, with the noiseless case in gray.
Both palettes pass the color-vision checks they were chosen with (all pairs
for the two family hues, the ordinal checks for the ramp).

The numbers behind every mark come from the functions trajectories(),
ari_points(), mean_spectra() and sweep_points(); the drawing code adds nothing.
The axis limits of Figures 1, 2 and 4 are fixed so that the panels compare; a
point that would fall outside them stops the script instead of being cut off.
"""

import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))

from compare_methods import OUT_DIR  # noqa: E402
from make_tables import add_exact_rates, fmt  # noqa: E402

FIG_DIR = OUT_DIR.parent / "paper2_figures"
SCALES = ["small", "medium", "large"]
OP_SCALES = ["medium", "large"]
OP_SIGMAS = [2.0, 3.0]
PARTITION_VARIANTS = ["hybrid_eigengap", "hybrid", "louvain", "greedy", "leiden"]      # five distinct partitions
MODULARITY = ["louvain", "greedy", "leiden"]

# ink and chrome
INK, INK_2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
# families (categorical; validated for all pairs on a white surface)
BLUE, ORANGE, GRAY = "#2a78d6", "#eb6834", "#898781"
# noise levels 1..5 (ordinal, one hue, light to dark); the noiseless case is gray
SIGMA_COLOR = {0: MUTED, 1: "#86b6ef", 2: "#5598e7", 3: "#2a78d6", 4: "#1c5cab", 5: "#104281"}

DASH = (0, (4, 2))
# variant: label, color, marker, line style, line width, marker size
STYLE = {
    "hybrid_eigengap": ("spectral (eigengap $k$)", BLUE, "o", "-", 2.2, 6.5),
    "hybrid": ("spectral (oracle $k$)", BLUE, "s", "-", 1.2, 5.5),
    "spectral_only": ("spectral-only", BLUE, "^", DASH, 1.0, 6.0),
    "louvain": ("Louvain", ORANGE, "D", "-", 1.2, 5.0),
    "greedy": ("CNM", ORANGE, "v", "-", 1.2, 6.0),
    "leiden": ("Leiden", ORANGE, "P", "-", 1.2, 6.5),
    "pruning_only": ("pruning-only", GRAY, "X", DASH, 1.0, 6.5),
}
VARIANT_ORDER = ["hybrid_eigengap", "hybrid", "spectral_only", "louvain", "greedy", "leiden", "pruning_only"]
MATCHED = ("spectral at Louvain's $k$", BLUE, "*", 10.0)          # the matched-granularity control of Figure 4
DEFAULT_GAMMA = 1.0                                                # the resolution of the main tables


# ----------------------------------------------------------------------------- the numbers
def per_scale(frame, column):
    """{scale: value} of an integer column that describes the scale itself (device count, zone count,
    search bound); a value that varies within a scale is an error, not something to average."""
    span = frame.groupby("scale")[column].agg(["min", "max"])
    if not (span["min"] == span["max"]).all():
        raise ValueError(f"{column} is not constant within a scale")
    return {scale: int(value) for scale, value in span["min"].items()}


def trajectories(results):
    """Figure 1: mean FBR and mean wLMI reduction per (scale, variant, noise), noise >= 1.
    FBR is the exact rate FB / |E_GT| (results must come from make_tables.add_exact_rates)."""
    noisy = results[results.noise >= 1]
    out = (noisy.groupby(["scale", "variant", "noise"], as_index=False)
           .agg(FBR=("FBR_x", "mean"), wLMI_reduction=("wLMI_reduction", "mean"), n=("seed", "size")))
    return out.sort_values(["scale", "variant", "noise"]).reset_index(drop=True)


def ari_points(results):
    """Figure 2: one point per noisy topology and distinct partition (zone-ARI, FBR), and Pearson's r
    per scale and over all scales (key "all")."""
    pts = results[(results.noise >= 1) & results.variant.isin(PARTITION_VARIANTS)]
    pts = pts[["scale", "seed", "noise", "variant", "ARI", "FBR_x"]].rename(columns={"FBR_x": "FBR"}).reset_index(drop=True)
    r = {scale: float(np.corrcoef(g.ARI, g.FBR)[0, 1]) for scale, g in pts.groupby("scale")}
    r["all"] = float(np.corrcoef(pts.ARI, pts.FBR)[0, 1])
    return pts, r


def mean_spectra(spectra):
    """Figure 3: mean leading eigenvalues over the seeds, long format (scale, noise, k, eigenvalue),
    and the zone count and search bound of each scale."""
    lam = [c for c in spectra.columns if c.startswith("lam")]
    mean = spectra.groupby(["scale", "noise"], as_index=False)[lam].mean()
    long = mean.melt(id_vars=["scale", "noise"], value_vars=lam, var_name="k", value_name="eigenvalue")
    long["k"] = long["k"].str[3:].astype(int)                  # lam10 follows lam9, not lam1
    long = long.sort_values(["scale", "noise", "k"]).reset_index(drop=True)
    k_true, k_max = per_scale(spectra, "k_true"), per_scale(spectra, "k_max")
    return long, {scale: (k_true[scale], k_max[scale]) for scale in k_true}


def sweep_points(sweep, results):
    """Figure 4, operating noise of the medium and large scales: the mean (FBR, wLMI reduction) of every
    modularity method at every resolution, and of the three reference points - the automatic spectral
    variant, spectral clustering at Louvain's community count, and pruning-only."""
    op = sweep[sweep.noise.isin(OP_SIGMAS) & sweep.scale.isin(OP_SCALES)]
    paths = (op[op.method.isin(MODULARITY)].groupby(["scale", "method", "gamma"], as_index=False)
             .agg(FBR=("FBR", "mean"), wLMI_reduction=("wLMI_reduction", "mean"), communities=("k_nonsingleton", "mean")))
    matched = op[op.method == "spectral_matched"].groupby("scale").agg(FBR=("FBR", "mean"), wLMI_reduction=("wLMI_reduction", "mean"))
    res = results[results.noise.isin(OP_SIGMAS) & results.scale.isin(OP_SCALES)]
    ref = res[res.variant.isin(["hybrid_eigengap", "pruning_only"])].groupby(["scale", "variant"]).agg(
        FBR=("FBR_x", "mean"), wLMI_reduction=("wLMI_reduction", "mean"))
    points = {scale: {"hybrid_eigengap": tuple(ref.loc[(scale, "hybrid_eigengap")]), "pruning_only": tuple(ref.loc[(scale, "pruning_only")]),
                      "spectral_matched": tuple(matched.loc[scale])} for scale in OP_SCALES}
    return paths.sort_values(["scale", "method", "gamma"]).reset_index(drop=True), points


# ----------------------------------------------------------------------------- drawing
def apply_style():
    matplotlib.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "font.size": 8.5, "mathtext.fontset": "dejavusans",
        "axes.labelsize": 8.5, "axes.titlesize": 8.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 8,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "axes.labelcolor": INK, "axes.titlecolor": INK_2, "text.color": INK,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK_2, "ytick.labelcolor": INK_2,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "grid.linestyle": "-", "axes.axisbelow": True,
        "axes.spines.top": False, "axes.spines.right": False, "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300,
    })


def rate(x, _pos=None):
    """Tick label in the paper's style: no leading zero, 0 as it is. Ticks are set explicitly, so no rounding hides here."""
    if abs(x) < 5e-10:
        return "0"
    text = f"{x:.3f}".rstrip("0").rstrip(".")
    return text.replace("0.", ".", 1) if abs(x) < 1 else text


def hidden_points(fig):
    """Data points outside the limits of their panel: [(panel title, x, y), ...]. Lines drawn in other
    coordinates (the vertical markers of Figure 3) are not data and are left out."""
    out = []
    for ax in fig.axes:
        (x0, x1), (y0, y1) = sorted(ax.get_xlim()), sorted(ax.get_ylim())
        ex, ey = 1e-9 * (x1 - x0), 1e-9 * (y1 - y0)
        for line in ax.lines:
            if line.get_transform() is not ax.transData:
                continue
            for x, y in zip(np.asarray(line.get_xdata(), dtype=float), np.asarray(line.get_ydata(), dtype=float)):
                if not (x0 - ex <= x <= x1 + ex and y0 - ey <= y <= y1 + ey):
                    out.append((ax.get_title(loc="left"), float(x), float(y)))
    return out


def finish(fig, handles, ncol, xlabel=None, legend_rows=1, panel_xlabels=False, top=0.9, **legend_kw):
    """Margins, one x label for panels that share the axis, and the legend under it.
    The vertical layout is fixed in inches from the bottom edge: legend rows, the shared x label, tick labels.
    Called last: it also refuses to finish a figure whose limits hide data."""
    hidden = hidden_points(fig)
    if hidden:
        panel, x, y = hidden[0]
        raise ValueError(f"{len(hidden)} point(s) outside the axes, the first in panel '{panel}' at ({x:.4g}, {y:.4g}); widen the limits")
    height = fig.get_size_inches()[1]
    legend_top = 0.04 + 0.19 * legend_rows                      # inches
    label_band = 0.2 if xlabel else 0.0
    ticks_band = 0.24 + (0.19 if panel_xlabels else 0.0)
    fig.subplots_adjust(left=0.085, right=0.995, top=top, bottom=(legend_top + label_band + ticks_band) / height)
    if xlabel:
        fig.supxlabel(xlabel, y=(legend_top + 0.03) / height, va="bottom", fontsize=matplotlib.rcParams["axes.labelsize"])
    fig.legend(handles=handles, loc="lower center", ncol=ncol, frameon=False, bbox_to_anchor=(0.54, 0.0), borderaxespad=0.1, **legend_kw)


def handle(variant, with_line=True):
    label, color, marker, ls, lw, ms = STYLE[variant]
    return Line2D([], [], color=color, marker=marker, linestyle=ls if with_line else "none", linewidth=lw, markersize=ms,
                  markeredgecolor="white", markeredgewidth=0.7, label=label)


def panel_title(ax, scale, n_devices, pad=4):
    ax.set_title(f"{scale} ($n$ = {n_devices})", loc="left", pad=pad)


def save(fig, name, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [out_dir / f"{name}.pdf", out_dir / f"{name}.png"]
    for path in paths:
        fig.savefig(path, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    return paths


def figure1(results, out_dir=FIG_DIR):
    """Safety-utility trajectories: one path per variant over the noise levels >= 1, the larger marker at the last one."""
    paths, n = trajectories(results), per_scale(results, "N_devices")
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 3.3), sharex=True, sharey=True)
    for ax, scale in zip(axes, SCALES):
        for variant in VARIANT_ORDER[::-1]:                    # the subject of the paper is drawn last, on top
            g = paths[(paths.scale == scale) & (paths.variant == variant)].sort_values("noise")
            if g.empty:
                continue
            _, color, marker, ls, lw, ms = STYLE[variant]
            ax.plot(g.FBR, g.wLMI_reduction, color=color, linestyle=ls, linewidth=lw, marker=marker, markersize=ms * 0.72,
                    markeredgecolor="white", markeredgewidth=0.6, clip_on=False, zorder=3 if variant == "hybrid_eigengap" else 2)
            end = g.iloc[-1]
            ax.plot([end.FBR], [end.wLMI_reduction], color=color, linestyle="none", marker=marker, markersize=ms * 1.35,
                    markeredgecolor="white", markeredgewidth=0.8, clip_on=False, zorder=4)
        panel_title(ax, scale, n[scale])
        ax.xaxis.set_major_formatter(rate)
        ax.yaxis.set_major_formatter(rate)
    axes[0].set_ylabel(r"lateral-movement reduction, $\Delta$wLMI")
    axes[0].set_xlim(-0.012, 0.40)
    axes[0].set_ylim(0, 1.0)
    axes[0].set_xticks([0, 0.1, 0.2, 0.3, 0.4])
    axes[0].set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    # the legend fills column by column: spectral variants in the first row, modularity in the second
    order = ["hybrid_eigengap", "louvain", "hybrid", "greedy", "spectral_only", "leiden", "pruning_only"]
    drawn = set(paths.variant)                                 # without Leiden installed there is no Leiden path to name
    fig.subplots_adjust(wspace=0.08)
    finish(fig, [handle(v) for v in order if v in drawn], ncol=4, xlabel="false block rate", legend_rows=2, handlelength=2.6, columnspacing=1.6)
    return save(fig, "fig1_trajectories", out_dir)


def figure2(results, out_dir=FIG_DIR):
    """FBR against zone-ARI per noisy topology, the five distinct partitions, Pearson's r per scale."""
    (pts, r), n = ari_points(results), per_scale(results, "N_devices")
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.9), sharex=True, sharey=True)
    for ax, scale in zip(axes, SCALES):
        for variant in PARTITION_VARIANTS[::-1]:
            g = pts[(pts.scale == scale) & (pts.variant == variant)]
            if g.empty:
                continue
            _, color, marker, _, _, ms = STYLE[variant]
            ax.plot(g.ARI, g.FBR, color=color, linestyle="none", marker=marker, markersize=ms * 0.85, markeredgecolor="white",
                    markeredgewidth=0.6, alpha=0.9, clip_on=False, zorder=3 if variant == "hybrid_eigengap" else 2)
        panel_title(ax, scale, n[scale])
        sign = "+" if r[scale] > 0 else "−"
        ax.text(0.97, 0.95, f"$r$ = {sign}{fmt(abs(r[scale]), 2)}", transform=ax.transAxes, ha="right", va="top", color=INK)
        ax.xaxis.set_major_formatter(rate)
        ax.yaxis.set_major_formatter(rate)
    axes[0].set_ylabel("false block rate")
    axes[0].set_xlim(-0.1, 0.52)
    axes[0].set_ylim(-0.012, 0.45)
    axes[0].set_xticks([0, 0.1, 0.2, 0.3, 0.4, 0.5])
    axes[0].set_yticks([0, 0.1, 0.2, 0.3, 0.4])
    fig.subplots_adjust(wspace=0.08)
    drawn = set(pts.variant)
    finish(fig, [handle(v, with_line=False) for v in PARTITION_VARIANTS if v in drawn], ncol=5,
           xlabel="agreement with the administrative zones (ARI)", handletextpad=0.2, columnspacing=1.6)
    return save(fig, "fig2_fbr_vs_ari", out_dir)


def figure3(spectra, out_dir=FIG_DIR):
    """Leading eigenvalues per scale and noise level, up to two past the search bound."""
    (long, marks), n = mean_spectra(spectra), per_scale(spectra, "n_devices")
    sigmas = sorted(float(s) for s in long.noise.unique())
    unknown = [s for s in sigmas if s not in SIGMA_COLOR]         # 2.0 == 2 finds its colour; 2.5 has none
    if unknown:
        raise ValueError(f"no colour for the noise level(s) {unknown}")
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.9))
    for ax, scale in zip(axes, SCALES):
        k_true, k_max = marks[scale]
        shown = min(int(long.k.max()), k_max + 2)
        top = 0.0
        for sigma in sigmas:
            g = long[(long.scale == scale) & (long.noise == sigma) & (long.k <= shown)].sort_values("k")
            ax.plot(g.k, g.eigenvalue, color=SIGMA_COLOR[sigma], linewidth=1.3, marker="o", markersize=2.4, markeredgewidth=0,
                    zorder=2 + sigma / 10)
            top = max(top, float(g.eigenvalue.max()))
        ax.set_ylim(-0.03 * top, 1.06 * top)
        for k, style, text in ((k_true, (0, (4, 2)), r"$k_{\mathrm{true}}$"), (k_max, (0, (1, 1.6)), r"$k_{\max}$")):
            ax.axvline(k, color=INK_2, linewidth=0.9, linestyle=style, zorder=1)
            ax.annotate(text, xy=(k, 1.0), xycoords=("data", "axes fraction"), xytext=(0, 2), textcoords="offset points",
                        ha="center", va="bottom", color=INK_2, fontsize=7.5, annotation_clip=False)
        panel_title(ax, scale, n[scale], pad=15)                # room for the two marker labels above the axes
        ax.set_xlabel("index $k$")
        ax.set_xlim(0.5, shown + 0.5)
        step = 1 if shown <= 10 else 5
        ax.set_xticks([1] + list(range(step if step > 1 else 2, shown + 1, step)))
        ax.yaxis.set_major_formatter(rate)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel(r"eigenvalue $\lambda_k$ of $L_{\mathrm{sym}}$")
    handles = [Line2D([], [], color=SIGMA_COLOR[s], linewidth=1.6, label=rf"$\sigma$ = {s:g}") for s in sigmas]
    fig.subplots_adjust(wspace=0.3)
    finish(fig, handles, ncol=6, panel_xlabels=True, top=0.84, handlelength=1.6, columnspacing=1.4)
    return save(fig, "fig3_spectra", out_dir)


def figure4(sweep, results, out_dir=FIG_DIR):
    """Granularity-safety trade-off at operating noise: the modularity methods over the resolution, with the
    default resolution enlarged, and three reference points."""
    (paths, points), n = sweep_points(sweep, results), per_scale(results, "N_devices")
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.1), sharex=True, sharey=True)
    for ax, scale in zip(axes, OP_SCALES):
        for method in MODULARITY[::-1]:
            g = paths[(paths.scale == scale) & (paths.method == method)].sort_values("gamma")
            if g.empty:
                continue
            _, color, marker, ls, lw, ms = STYLE[method]
            ax.plot(g.FBR, g.wLMI_reduction, color=color, linestyle=ls, linewidth=lw, marker=marker, markersize=ms * 0.72,
                    markeredgecolor="white", markeredgewidth=0.6, zorder=2)
            default = g[np.isclose(g.gamma, DEFAULT_GAMMA)]     # the regime of the main tables
            if len(default) != 1:
                raise ValueError(f"the sweep of {method} on the {scale} scale has no row at gamma = {DEFAULT_GAMMA:g}")
            ax.plot(default.FBR, default.wLMI_reduction, color=color, linestyle="none", marker=marker, markersize=ms * 1.35,
                    markeredgecolor="white", markeredgewidth=0.8, zorder=3)
        x, y = points[scale]["pruning_only"]
        ax.plot([x], [y], color=GRAY, linestyle="none", marker=STYLE["pruning_only"][2], markersize=8, markeredgecolor="white",
                markeredgewidth=0.8, clip_on=False, zorder=4)
        x, y = points[scale]["spectral_matched"]
        ax.plot([x], [y], color=BLUE, linestyle="none", marker=MATCHED[2], markersize=MATCHED[3], markeredgecolor="white",
                markeredgewidth=0.7, zorder=5)
        x, y = points[scale]["hybrid_eigengap"]
        ax.plot([x], [y], color=BLUE, linestyle="none", marker="o", markersize=8.5, markeredgecolor="white", markeredgewidth=0.8, zorder=6)
        panel_title(ax, scale, n[scale])
        ax.xaxis.set_major_formatter(rate)
        ax.yaxis.set_major_formatter(rate)
    # the direction of the sweep, labeled once: Louvain's two ends on the medium scale
    g = paths[(paths.scale == OP_SCALES[0]) & (paths.method == "louvain")].sort_values("gamma")
    for end, offset, align in ((g.iloc[-1], (0, 8), "center"), (g.iloc[0], (9, -9), "left")):
        axes[0].annotate(rf"$\gamma$ = {end.gamma:g}", xy=(end.FBR, end.wLMI_reduction), xytext=offset, textcoords="offset points",
                         ha=align, va="center", color=INK_2, fontsize=7.5)
    axes[0].set_ylabel(r"lateral-movement reduction, $\Delta$wLMI")
    axes[0].set_xlim(-0.006, 0.18)
    axes[0].set_ylim(0.3, 0.8)
    axes[0].set_xticks([0, 0.05, 0.10, 0.15])
    axes[0].set_yticks([0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
    handles = [handle(m) for m in MODULARITY if m in set(paths.method)] + [
        Line2D([], [], color=BLUE, marker="o", linestyle="none", markersize=7, markeredgecolor="white", markeredgewidth=0.7,
               label=STYLE["hybrid_eigengap"][0]),
        Line2D([], [], color=BLUE, marker=MATCHED[2], linestyle="none", markersize=9, markeredgecolor="white", markeredgewidth=0.7, label=MATCHED[0]),
        Line2D([], [], color=GRAY, marker=STYLE["pruning_only"][2], linestyle="none", markersize=7, markeredgecolor="white", markeredgewidth=0.7,
               label=STYLE["pruning_only"][0])]
    fig.subplots_adjust(wspace=0.08)
    finish(fig, handles, ncol=6, xlabel="false block rate", handlelength=2.2, handletextpad=0.4, columnspacing=1.0)
    return save(fig, "fig4_granularity", out_dir)


def main(which=(1, 2, 3, 4), out_dir=FIG_DIR):
    apply_style()
    written = []
    results = add_exact_rates(pd.read_csv(OUT_DIR / "results.csv"))
    if 1 in which:
        written += figure1(results, out_dir)
    if 2 in which:
        written += figure2(results, out_dir)
    if 3 in which:
        written += figure3(pd.read_csv(OUT_DIR / "spectra.csv"), out_dir)
    if 4 in which:
        written += figure4(pd.read_csv(OUT_DIR / "resolution_sweep.csv"), results, out_dir)
    for path in written:
        print(f"[figure] {path}")
    return written


if __name__ == "__main__":
    numbers = [int(a) for a in sys.argv[1:]]
    if any(n not in (1, 2, 3, 4) for n in numbers):
        sys.exit(__doc__)
    main(tuple(numbers) or (1, 2, 3, 4))
