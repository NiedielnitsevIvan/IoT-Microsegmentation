"""
Functional tests for src/paper2_figures.py: the numbers behind Figures 1-4
(trajectories, FBR against zone-ARI, mean spectra, the resolution sweep), the
artists each figure draws, the guard against points outside the fixed axes and
the files main() and the command line write.

Figures are checked through the artists matplotlib keeps - positions, markers,
colours, legend entries - never through rendered pixels. save() is replaced so
that a figure stays open for inspection; the end-to-end tests use the real one.

Run: python -m pytest tests/test_paper2_figures.py
"""

import math
import re
import runpy
import sys

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import compare_methods as cm
import make_tables as mt
import paper2_figures as pf

PNG = b"\x89PNG\r\n\x1a\n"
PDF = b"%PDF"
GT = 100                                              # ground-truth flows of a synthetic (scale, seed): FBR = FB / 100
N = {"small": 31, "medium": 327, "large": 951}
VARIANTS = list(pf.STYLE)
SEEDS = (100, 200)
GAMMAS = [0.1, 0.5, 1.0]
K = {"small": (2, 3), "medium": (4, 6), "large": (5, 11)}             # (k_true, k_max) of the synthetic spectra
TITLES = ["small ($n$ = 31)", "medium ($n$ = 327)", "large ($n$ = 951)"]


@pytest.fixture(autouse=True)
def paper_style():
    with plt.rc_context():                            # keeps the paper's rcParams out of the other test modules
        pf.apply_style()
        yield
    plt.close("all")


@pytest.fixture
def drawn(monkeypatch):
    """{file stem: figure} of everything handed to save(); nothing is written and the figures stay open."""
    kept = {}
    monkeypatch.setattr(pf, "save", lambda fig, name, out_dir: kept.update({name: fig}) or [])
    return kept


# ----------------------------------------------------------------------------- synthetic tables
def row(scale, variant, noise, fb, reduction, seed=100, ari=0.0, gt=GT):
    return {"scale": scale, "seed": seed, "noise": float(noise), "variant": variant, "N_devices": N[scale],
            "FB": fb, "FBR": round(fb / gt, 4), "E_policy": 300, "E_total": 400, "wLMI_reduction": reduction, "ARI": ari}


def cell(scale, variant, noise, seed):
    """(false blocks, reduction, ARI) of one synthetic run; every (scale, variant, noise) has its own values."""
    si, vi = pf.SCALES.index(scale), VARIANTS.index(variant)
    fb = 0 if variant == "pruning_only" or noise == 0 else noise * (vi + 1) + si + (seed == 200)
    return fb, round(0.25 + 0.1 * noise + 0.01 * vi + 0.001 * si, 3), round(0.04 * vi + 0.01 * noise + 0.05 * si, 3)


def grid(variants=VARIANTS, noises=range(6)):
    rows = []
    for scale in pf.SCALES:
        for variant in variants:
            for seed in SEEDS:
                for noise in noises:
                    fb, reduction, ari = cell(scale, variant, noise, seed)
                    rows.append(row(scale, variant, noise, fb, reduction, seed, ari))
    return pd.DataFrame(rows)


def mean_point(scale, variant, noise):
    """What Figure 1 must show for a cell of grid(): the mean exact FBR and the mean reduction of its two seeds."""
    cells = [cell(scale, variant, noise, seed) for seed in SEEDS]
    return sum(c[0] for c in cells) / len(cells) / GT, sum(c[1] for c in cells) / len(cells)


def sweep_cell(scale, method, gamma, noise, seed):
    """(FBR, reduction, communities) of one synthetic sweep run; the runs outside the operating noise are
    shifted far away, so a mean that lets them in is visibly wrong."""
    si, mi = pf.SCALES.index(scale), pf.MODULARITY.index(method)
    off = noise not in (2, 3)
    return (0.01 * noise * gamma * (mi + 1) + 0.001 * si + 0.002 * (seed == 200) + 0.05 * off,
            0.4 + 0.1 * gamma + 0.01 * mi + 0.001 * si + 0.2 * off, round(10 * gamma) + mi + si + noise)


def sweep(methods=pf.MODULARITY, gammas=GAMMAS, noises=(1, 2, 3, 4)):
    rows = []
    for si, scale in enumerate(pf.SCALES):
        for seed in SEEDS:
            for noise in noises:
                for method in methods:
                    for gamma in gammas:
                        fbr, reduction, k = sweep_cell(scale, method, gamma, noise, seed)
                        rows.append({"scale": scale, "seed": seed, "noise": float(noise), "method": method, "gamma": gamma,
                                     "k_nonsingleton": k, "FBR": fbr, "wLMI_reduction": reduction})
                off = noise not in (2, 3)
                rows.append({"scale": scale, "seed": seed, "noise": float(noise), "method": "spectral_matched", "gamma": 1.0,
                             "k_nonsingleton": 9, "FBR": 0.02 + 0.001 * si + 0.002 * (seed == 200) + 0.05 * off,
                             "wLMI_reduction": 0.6 + 0.01 * si + 0.2 * off})
    return pd.DataFrame(rows)


def sweep_mean(scale, method, gamma):
    cells = [sweep_cell(scale, method, gamma, noise, seed) for noise in (2, 3) for seed in SEEDS]
    return tuple(sum(c[i] for c in cells) / len(cells) for i in range(3))


def spectra(n_lam=12, noises=range(6)):
    rows = []
    for si, scale in enumerate(pf.SCALES):
        for seed in SEEDS:
            for noise in noises:
                r = {"scale": scale, "seed": seed, "noise": float(noise), "n_devices": N[scale], "k_true": K[scale][0],
                     "k_auto": 2, "k_max": K[scale][1], "gap": 0.1}
                r.update({f"lam{k}": 0.01 * k * (noise + 1) + 0.1 * si + 0.02 * (seed == 200) for k in range(1, n_lam + 1)})
                rows.append(r)
    return pd.DataFrame(rows)


def mean_eigenvalue(scale, noise, k):
    return 0.01 * k * (noise + 1) + 0.1 * pf.SCALES.index(scale) + 0.01


def three_point_scales():
    """One Louvain point per noise level 1..3 on every scale, with correlations that can be checked by hand."""
    false_blocks = {"small": [0, 0, 3], "medium": [3, 0, 0], "large": [2, 3, 1]}
    rows = [row(scale, "louvain", noise, fb, 0.5, ari=0.1 * (noise - 1))
            for scale, fbs in false_blocks.items() for noise, fb in zip((1, 2, 3), fbs)]
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- reading a figure back
def by_marker(ax):
    """{marker: [lines]} of the lines drawn in data coordinates, in drawing order."""
    out = {}
    for line in ax.lines:
        if line.get_transform() is ax.transData:
            out.setdefault(line.get_marker(), []).append(line)
    return out


def xy(line):
    return np.column_stack([np.asarray(line.get_xdata(), dtype=float), np.asarray(line.get_ydata(), dtype=float)])


def dash_length(line):
    """The length of a dash, in line widths (matplotlib keeps the pattern in an attribute without a getter)."""
    return line._unscaled_dash_pattern[1][0]


def legend_labels(fig):
    legend, = fig.legends
    return [text.get_text() for text in legend.get_texts()]


# ----------------------------------------------------------------------------- the numbers
def test_per_scale_reads_a_constant_and_refuses_a_varying_one():
    frame = pd.DataFrame({"scale": ["small", "small", "large"], "n": [31, 31, 951], "k": [2, 3, 12]})
    assert pf.per_scale(frame, "n") == {"small": 31, "large": 951}
    assert all(type(v) is int for v in pf.per_scale(frame, "n").values())
    with pytest.raises(ValueError, match="k is not constant within a scale"):
        pf.per_scale(frame, "k")


def test_trajectories_average_the_exact_rates_over_the_seeds_and_drop_the_noiseless_level():
    # |E_GT| = 287: the stored rates .1010 and .1254 average to .1132, the exact ones to 65 / 574 = .11324
    rows = [row("medium", "louvain", 1, 29, 0.40, seed=100, gt=287), row("medium", "louvain", 1, 36, 0.50, seed=200, gt=287),
            row("medium", "louvain", 2, 36, 0.60, seed=100, gt=287), row("medium", "louvain", 2, 36, 0.70, seed=200, gt=287),
            row("medium", "louvain", 0, 0, 0.0, seed=100, gt=287), row("medium", "louvain", 0, 0, 0.0, seed=200, gt=287),
            row("medium", "pruning_only", 1, 0, 0.10, seed=100, gt=287), row("large", "louvain", 1, 5, 0.9, gt=50)]
    out = pf.trajectories(mt.add_exact_rates(pd.DataFrame(rows)))
    assert list(out.columns) == ["scale", "variant", "noise", "FBR", "wLMI_reduction", "n"]
    assert out[["scale", "variant", "noise", "n"]].values.tolist() == [
        ["large", "louvain", 1.0, 1], ["medium", "louvain", 1.0, 2], ["medium", "louvain", 2.0, 2], ["medium", "pruning_only", 1.0, 1]]
    assert out.FBR.tolist() == pytest.approx([0.1, 65 / 574, 36 / 287, 0.0], abs=1e-12)
    assert abs(out.FBR[1] - (0.1010 + 0.1254) / 2) > 3e-5                       # not the mean of the stored four-decimal rates
    assert out.wLMI_reduction.tolist() == pytest.approx([0.9, 0.45, 0.65, 0.10])


def test_ari_points_keep_the_distinct_partitions_and_correlate_within_each_scale():
    results = mt.add_exact_rates(three_point_scales())
    pts, r = pf.ari_points(results)
    assert list(pts.columns) == ["scale", "seed", "noise", "variant", "ARI", "FBR"] and len(pts) == 9
    assert pts[pts.scale == "large"].FBR.tolist() == [0.02, 0.03, 0.01]
    # small: x - mean = (-.1, 0, .1), y - mean = (-1, -1, 2)/100 -> r = .3 / sqrt(.02 * 6) = sqrt(3)/2; medium mirrors it;
    # large: y - mean = (0, 1, -1)/100 -> r = -.1 / sqrt(.02 * 2) = -1/2; pooled: -.1 / sqrt(.06 * 16) = -1/sqrt(96)
    assert r == pytest.approx({"small": math.sqrt(3) / 2, "medium": -math.sqrt(3) / 2, "large": -0.5, "all": -1 / math.sqrt(96)})

    full = mt.add_exact_rates(grid())
    pts, _ = pf.ari_points(full)
    assert sorted(pts.variant.unique()) == sorted(pf.PARTITION_VARIANTS)        # no spectral-only (the oracle partition again),
    assert pts.noise.min() == 1.0 and len(pts) == 3 * 5 * 2 * 5                 # no pruning-only, no noiseless topologies


def test_mean_spectra_average_the_seeds_and_order_the_eigenvalues_by_index():
    frame = spectra()
    shuffled = frame[sorted(frame.columns)]                                     # lam1, lam10, lam11, lam12, lam2, ...
    long, marks = pf.mean_spectra(shuffled)
    assert marks == K
    assert list(long.columns) == ["scale", "noise", "k", "eigenvalue"] and len(long) == 3 * 6 * 12
    for (scale, noise), g in long.groupby(["scale", "noise"]):
        assert g.k.tolist() == list(range(1, 13))
        assert g.eigenvalue.tolist() == pytest.approx([mean_eigenvalue(scale, noise, k) for k in range(1, 13)])


@pytest.mark.parametrize("column", ["k_true", "k_max"])
def test_mean_spectra_refuse_a_zone_count_or_a_search_bound_that_varies_within_a_scale(column):
    frame = spectra()
    frame.loc[frame.index[-1], column] += 1
    with pytest.raises(ValueError, match=f"{column} is not constant within a scale"):
        pf.mean_spectra(frame)


def test_sweep_points_average_the_operating_noise_of_the_two_larger_scales():
    paths, points = pf.sweep_points(sweep(), mt.add_exact_rates(grid()))
    assert list(paths.columns) == ["scale", "method", "gamma", "FBR", "wLMI_reduction", "communities"]
    assert sorted(paths.scale.unique()) == ["large", "medium"] and len(paths) == 2 * 3 * 3
    for r in paths.itertuples():
        assert (r.FBR, r.wLMI_reduction, r.communities) == pytest.approx(sweep_mean(r.scale, r.method, r.gamma))
    assert paths[(paths.scale == "medium") & (paths.method == "louvain")].gamma.tolist() == GAMMAS      # ascending
    assert set(points) == {"medium", "large"}
    for si, scale in ((1, "medium"), (2, "large")):
        assert points[scale]["spectral_matched"] == pytest.approx((0.021 + 0.001 * si, 0.6 + 0.01 * si))
        # eigengap: FB = sigma + si (+1 for the second seed) over sigma = 2, 3 -> (2.5 + si + .5) / 100
        assert points[scale]["hybrid_eigengap"] == pytest.approx(((3.0 + si) / GT, 0.5 + 0.001 * si))
        assert points[scale]["pruning_only"] == pytest.approx((0.0, 0.56 + 0.001 * si))


def test_sweep_points_take_the_reference_points_from_the_exact_rates():
    rows = [row(scale, variant, noise, fb, 0.5, gt=287)
            for scale in ("medium", "large") for variant, fbs in (("hybrid_eigengap", (29, 36)), ("pruning_only", (0, 0)))
            for noise, fb in zip((2, 3), fbs)]
    _, points = pf.sweep_points(sweep(), mt.add_exact_rates(pd.DataFrame(rows)))
    assert points["medium"]["hybrid_eigengap"][0] == pytest.approx(65 / 574, abs=1e-12)
    assert abs(points["medium"]["hybrid_eigengap"][0] - 0.1132) > 3e-5


def test_rate_prints_tick_labels_without_a_leading_zero():
    assert [pf.rate(x) for x in (0, 0.05, 0.1, 0.15, 0.4, 1.0, 0.025, -0.1, 1.5, 12.0)] == [
        "0", ".05", ".1", ".15", ".4", "1", ".025", "-.1", "1.5", "12"]
    assert pf.rate(1e-12) == "0" and pf.rate(-0.0) == "0" and pf.rate(0.30000000000000004, 3) == ".3"


# ----------------------------------------------------------------------------- Figure 1
def test_figure1_draws_one_path_per_variant_and_enlarges_its_last_noise_level(drawn):
    assert pf.figure1(mt.add_exact_rates(grid()), "unused") == []
    fig = drawn["fig1_trajectories"]
    assert [ax.get_title(loc="left") for ax in fig.axes] == TITLES
    for ax, scale in zip(fig.axes, pf.SCALES):
        lines = by_marker(ax)
        assert len(ax.lines) == 14 and len(lines) == 7
        for variant, (_, color, marker, _, width, size) in pf.STYLE.items():
            path, end = lines[marker]
            expected = np.array([mean_point(scale, variant, noise) for noise in range(1, 6)])
            np.testing.assert_allclose(xy(path), expected, atol=1e-12)          # sigma = 1..5 in order, no noiseless point
            np.testing.assert_allclose(xy(end), expected[-1:], atol=1e-12)
            assert end.get_markersize() > 1.5 * path.get_markersize() and end.get_linestyle() == "None"
            assert mcolors.same_color(path.get_color(), color) and mcolors.same_color(end.get_color(), color)
            assert path.is_dashed() == (variant in ("spectral_only", "pruning_only"))
            assert path.get_linewidth() == width
    # the subject of the paper is the heaviest line and lies on top of the others
    eigengap = by_marker(fig.axes[1])["o"][0]
    assert all(eigengap.get_linewidth() > line.get_linewidth() and eigengap.get_zorder() >= line.get_zorder()
               for marker, (line, _) in by_marker(fig.axes[1]).items() if marker != "o")
    assert legend_labels(fig) == ["spectral (eigengap $k$)", "Louvain", "spectral (oracle $k$)", "CNM", "spectral-only", "Leiden",
                                  "pruning-only"]
    assert fig.get_supxlabel() == "false block rate"
    assert [ax.get_ylabel() for ax in fig.axes] == [r"lateral-movement reduction, $\Delta$wLMI", "", ""]
    assert fig.axes[0].get_xlim() == fig.axes[2].get_xlim() and fig.axes[0].get_ylim() == fig.axes[2].get_ylim()


def test_figure1_colours_follow_the_family_and_markers_the_variant():
    family = {"hybrid_eigengap": pf.BLUE, "hybrid": pf.BLUE, "spectral_only": pf.BLUE, "louvain": pf.ORANGE, "greedy": pf.ORANGE,
              "leiden": pf.ORANGE, "pruning_only": pf.GRAY}
    assert {variant: style[1] for variant, style in pf.STYLE.items()} == family
    assert len({style[2] for style in pf.STYLE.values()}) == len(pf.STYLE)      # identity never rests on colour alone
    assert len({style[0] for style in pf.STYLE.values()}) == len(pf.STYLE)
    assert pf.MATCHED[2] not in {style[2] for style in pf.STYLE.values()}


def test_figures_name_only_the_variants_they_draw(drawn):
    """A table from a machine without igraph/leidenalg has no Leiden rows: no path, no legend entry."""
    without = [v for v in VARIANTS if v != "leiden"]
    results = mt.add_exact_rates(grid(variants=without))
    pf.figure1(results, "unused")
    pf.figure2(results, "unused")
    pf.figure4(sweep(methods=["louvain", "greedy"]), results, "unused")
    for name, panels in (("fig1_trajectories", 3), ("fig2_fbr_vs_ari", 3), ("fig4_granularity", 2)):
        fig = drawn[name]
        assert len(fig.axes) == panels and "Leiden" not in legend_labels(fig)
        assert all("P" not in by_marker(ax) for ax in fig.axes)
    assert legend_labels(drawn["fig1_trajectories"]) == ["spectral (eigengap $k$)", "Louvain", "spectral (oracle $k$)", "CNM",
                                                         "spectral-only", "pruning-only"]
    assert legend_labels(drawn["fig2_fbr_vs_ari"]) == ["spectral (eigengap $k$)", "spectral (oracle $k$)", "Louvain", "CNM"]
    assert legend_labels(drawn["fig4_granularity"]) == ["Louvain", "CNM", "spectral (eigengap $k$)", "spectral at Louvain's $k$",
                                                        "pruning-only"]


# ----------------------------------------------------------------------------- Figure 2
def test_figure2_plots_every_noisy_topology_of_the_five_partitions(drawn):
    pf.figure2(mt.add_exact_rates(grid()), "unused")
    fig = drawn["fig2_fbr_vs_ari"]
    assert [ax.get_title(loc="left") for ax in fig.axes] == TITLES
    for ax, scale in zip(fig.axes, pf.SCALES):
        lines = by_marker(ax)
        assert sorted(lines) == sorted(pf.STYLE[v][2] for v in pf.PARTITION_VARIANTS)
        for variant in pf.PARTITION_VARIANTS:
            cloud, = lines[pf.STYLE[variant][2]]
            cells = [cell(scale, variant, noise, seed) for seed in SEEDS for noise in range(1, 6)]
            assert sorted(map(tuple, xy(cloud).round(9))) == sorted((ari, fb / GT) for fb, _, ari in cells)
            assert cloud.get_linestyle() == "None" and mcolors.same_color(cloud.get_color(), pf.STYLE[variant][1])
    assert legend_labels(fig) == ["spectral (eigengap $k$)", "spectral (oracle $k$)", "Louvain", "CNM", "Leiden"]
    assert fig.get_supxlabel() == "agreement with the administrative zones (ARI)"
    assert fig.axes[0].get_ylabel() == "false block rate"


def test_figure2_prints_the_correlation_of_each_panel_with_its_sign(drawn):
    pf.figure2(mt.add_exact_rates(three_point_scales()), "unused")
    fig = drawn["fig2_fbr_vs_ari"]
    assert [[t.get_text() for t in ax.texts] for ax in fig.axes] == [["$r$ = +.87"], ["$r$ = −.87"], ["$r$ = −.50"]]
    assert legend_labels(fig) == ["Louvain"]


# ----------------------------------------------------------------------------- Figure 3
def test_figure3_draws_the_mean_spectrum_of_every_noise_level_up_to_two_past_the_bound(drawn):
    pf.figure3(spectra(), "unused")
    fig = drawn["fig3_spectra"]
    assert [ax.get_title(loc="left") for ax in fig.axes] == TITLES
    for ax, scale in zip(fig.axes, pf.SCALES):
        k_true, k_max = K[scale]
        shown = min(12, k_max + 2)                                              # 5, 8 and - all that is stored - 12
        curves, = by_marker(ax).values()
        assert len(curves) == 6
        for noise, curve in enumerate(curves):
            assert mcolors.same_color(curve.get_color(), pf.SIGMA_COLOR[noise])
            expected = [(k, mean_eigenvalue(scale, noise, k)) for k in range(1, shown + 1)]
            np.testing.assert_allclose(xy(curve), expected, atol=1e-12)
        low, high = ax.get_ylim()
        assert low < 0 and high > mean_eigenvalue(scale, 5, shown)              # the noisiest curve ends inside the panel
        true_line, max_line = [line for line in ax.lines if line.get_transform() is not ax.transData]
        assert list(true_line.get_xdata()) == [k_true, k_true] and list(max_line.get_xdata()) == [k_max, k_max]
        assert true_line.is_dashed() and max_line.is_dashed()
        assert dash_length(true_line) == 4 * dash_length(max_line)              # dashed at k_true, dotted at the bound
        assert [(t.get_text(), t.xy[0]) for t in ax.texts] == [(r"$k_{\mathrm{true}}$", k_true), (r"$k_{\max}$", k_max)]
        assert ax.get_xlabel() == "index $k$" and ax.get_xlim() == (0.5, shown + 0.5)
    assert list(fig.axes[0].get_xticks()) == [1, 2, 3, 4, 5] and list(fig.axes[2].get_xticks()) == [1, 5, 10]
    assert fig.axes[0].get_ylabel() == r"eigenvalue $\lambda_k$ of $L_{\mathrm{sym}}$"
    assert legend_labels(fig) == [rf"$\sigma$ = {s}" for s in range(6)]


def test_figure3_names_the_noise_levels_it_has_and_refuses_one_without_a_colour(drawn):
    pf.figure3(spectra(noises=(0, 2, 3)), "unused")
    assert legend_labels(drawn["fig3_spectra"]) == [r"$\sigma$ = 0", r"$\sigma$ = 2", r"$\sigma$ = 3"]
    frame = spectra()
    frame.loc[frame.noise == 2.0, "noise"] = 2.5
    with pytest.raises(ValueError, match=r"no colour for the noise level\(s\) \[2\.5\]"):
        pf.figure3(frame, "unused")


def test_the_noise_ramp_runs_from_light_to_dark_with_the_noiseless_case_in_gray():
    def lightness(color):
        r, g, b = mcolors.to_rgb(color)
        return 0.2126 * r + 0.7152 * g + 0.0722 * b
    ramp = [lightness(pf.SIGMA_COLOR[s]) for s in range(1, 6)]
    assert ramp == sorted(ramp, reverse=True) and len(set(ramp)) == 5
    r, g, b = mcolors.to_rgb(pf.SIGMA_COLOR[0])
    assert max(r, g, b) - min(r, g, b) < 0.05 and sorted(pf.SIGMA_COLOR) == [0, 1, 2, 3, 4, 5]


# ----------------------------------------------------------------------------- Figure 4
def test_figure4_draws_the_sweep_paths_and_the_three_reference_points(drawn):
    pf.figure4(sweep(), mt.add_exact_rates(grid()), "unused")
    fig = drawn["fig4_granularity"]
    assert [ax.get_title(loc="left") for ax in fig.axes] == TITLES[1:]
    for ax, scale in zip(fig.axes, pf.OP_SCALES):
        si, lines = pf.SCALES.index(scale), by_marker(ax)
        assert len(ax.lines) == 9
        for method in pf.MODULARITY:
            path, default = lines[pf.STYLE[method][2]]
            expected = np.array([sweep_mean(scale, method, gamma)[:2] for gamma in GAMMAS])
            np.testing.assert_allclose(xy(path), expected, atol=1e-12)          # gamma ascending: coarse to default
            np.testing.assert_allclose(xy(default), expected[-1:], atol=1e-12)
            assert default.get_markersize() > 1.5 * path.get_markersize()
            assert mcolors.same_color(path.get_color(), pf.ORANGE) and not path.is_dashed()
        anchor, = lines["X"]
        matched, = lines["*"]
        eigengap, = lines["o"]
        np.testing.assert_allclose(xy(anchor), [(0.0, 0.56 + 0.001 * si)], atol=1e-12)
        np.testing.assert_allclose(xy(matched), [(0.021 + 0.001 * si, 0.6 + 0.01 * si)], atol=1e-12)
        np.testing.assert_allclose(xy(eigengap), [((3.0 + si) / GT, 0.5 + 0.001 * si)], atol=1e-12)
        assert mcolors.same_color(anchor.get_color(), pf.GRAY)
        assert mcolors.same_color(matched.get_color(), pf.BLUE) and mcolors.same_color(eigengap.get_color(), pf.BLUE)
    # the direction of the sweep is labelled once, on Louvain's two ends in the first panel
    ends = {t.get_text(): t.xy for t in fig.axes[0].texts}
    assert list(ends) == [r"$\gamma$ = 1", r"$\gamma$ = 0.1"] and list(fig.axes[1].texts) == []
    assert ends[r"$\gamma$ = 1"] == pytest.approx(sweep_mean("medium", "louvain", 1.0)[:2])
    assert ends[r"$\gamma$ = 0.1"] == pytest.approx(sweep_mean("medium", "louvain", 0.1)[:2])
    assert legend_labels(fig) == ["Louvain", "CNM", "Leiden", "spectral (eigengap $k$)", "spectral at Louvain's $k$", "pruning-only"]
    assert fig.get_supxlabel() == "false block rate"
    assert fig.axes[0].get_ylabel() == r"lateral-movement reduction, $\Delta$wLMI"


def test_figure4_enlarges_the_default_resolution_wherever_the_sweep_ends(drawn):
    pf.figure4(sweep(gammas=[0.1, 1.0, 2.0]), mt.add_exact_rates(grid()), "unused")
    ax = drawn["fig4_granularity"].axes[0]
    path, default = by_marker(ax)["D"]
    assert len(path.get_xdata()) == 3
    np.testing.assert_allclose(xy(default), [sweep_mean("medium", "louvain", 1.0)[:2]], atol=1e-12)
    assert [t.get_text() for t in ax.texts] == [r"$\gamma$ = 2", r"$\gamma$ = 0.1"]      # the ends are named as they are


def test_figure4_refuses_a_sweep_without_the_default_resolution():
    with pytest.raises(ValueError, match="the sweep of leiden on the medium scale has no row at gamma = 1"):
        pf.figure4(sweep(gammas=[0.1, 0.5]), mt.add_exact_rates(grid()), "unused")


# ----------------------------------------------------------------------------- the guard, the files
def test_hidden_points_lists_data_outside_the_panel_and_ignores_reference_lines():
    fig, ax = plt.subplots()
    ax.set_title("panel", loc="left")
    ax.plot([0.0, 0.5, 1.0], [1.0, 0.5, 0.0])                                   # the corners are inside
    ax.plot([0.5, 1.2], [0.5, 0.5])
    ax.plot([0.5], [-0.1], marker="o")
    ax.axvline(5.0)                                                             # axes coordinates along y: not data
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    assert pf.hidden_points(fig) == [("panel", 1.2, 0.5), ("panel", 0.5, -0.1)]
    ax.set_xlim(0, 1.2)
    ax.set_ylim(-0.1, 1)
    assert pf.hidden_points(fig) == []


@pytest.mark.parametrize("figure", ["figure1", "figure2"])
def test_a_point_outside_the_fixed_axes_stops_the_figure(figure, drawn):
    frame = grid()
    frame.loc[(frame.scale == "medium") & (frame.variant == "louvain") & (frame.noise == 5.0), ["FB", "FBR"]] = [50, 0.5]
    _, reduction, ari = cell("medium", "louvain", 5, 100)
    # Figure 1 loses the mean point twice (the path and its enlarged end), Figure 2 the point of either seed
    point = f"(0.5, {reduction:.4g})" if figure == "figure1" else f"({ari:.4g}, 0.5)"
    message = f"2 point(s) outside the axes, the first in panel 'medium ($n$ = 327)' at {point}; widen the limits"
    with pytest.raises(ValueError, match=re.escape(message)):
        getattr(pf, figure)(mt.add_exact_rates(frame), "unused")
    assert drawn == {}                                                          # nothing reaches save()


def test_figure4_stops_when_a_path_leaves_the_axes(drawn):
    frame = sweep()
    frame.loc[(frame.scale == "large") & (frame.method == "greedy") & (frame.gamma == 0.1), "wLMI_reduction"] = 0.25
    fbr = sweep_mean("large", "greedy", 0.1)[0]
    message = f"1 point(s) outside the axes, the first in panel 'large ($n$ = 951)' at ({fbr:.4g}, 0.25); widen the limits"
    with pytest.raises(ValueError, match=re.escape(message)):
        pf.figure4(frame, mt.add_exact_rates(grid()), "unused")                 # the coarsest CNM point lies below the panel
    assert drawn == {}


def write_tables(out_dir, names=("results", "spectra", "resolution_sweep")):
    out_dir.mkdir(parents=True)
    frames = {"results": grid(), "spectra": spectra(), "resolution_sweep": sweep()}
    for name in names:
        frames[name].to_csv(out_dir / f"{name}.csv", index=False)


@pytest.mark.slow
def test_main_reads_the_three_tables_and_writes_four_figures_twice(tmp_path, monkeypatch, capsys):
    write_tables(tmp_path / "comparison")
    monkeypatch.setattr(pf, "OUT_DIR", tmp_path / "comparison")
    written = pf.main(out_dir=tmp_path / "figures")
    stems = ["fig1_trajectories", "fig2_fbr_vs_ari", "fig3_spectra", "fig4_granularity"]
    assert [p.name for p in written] == [f"{stem}{ext}" for stem in stems for ext in (".pdf", ".png")]
    assert sorted(p.name for p in (tmp_path / "figures").iterdir()) == sorted(p.name for p in written)
    for path in written:
        assert path.read_bytes().startswith(PDF if path.suffix == ".pdf" else PNG) and path.stat().st_size > 5000
    assert capsys.readouterr().out.splitlines() == [f"[figure] {path}" for path in written]
    assert plt.get_fignums() == []                                              # save() closes what it wrote
    # PDF text stays text (TrueType, not outlines of Type 3 glyphs): the publisher can restyle and search it
    assert b"/FontFile2" in written[0].read_bytes() and b"/Type3" not in written[0].read_bytes()


@pytest.mark.slow
def test_main_draws_a_subset_from_the_tables_that_subset_needs(tmp_path, monkeypatch):
    write_tables(tmp_path / "comparison", names=["results"])                    # no spectra, no sweep
    monkeypatch.setattr(pf, "OUT_DIR", tmp_path / "comparison")
    written = pf.main((2,), out_dir=tmp_path / "figures")
    assert [p.name for p in written] == ["fig2_fbr_vs_ari.pdf", "fig2_fbr_vs_ari.png"]
    with pytest.raises(FileNotFoundError):
        pf.main((3,), out_dir=tmp_path / "figures")


@pytest.mark.slow
def test_command_line_draws_the_figures_it_is_asked_for_next_to_the_tables(tmp_path, monkeypatch, src_dir, capsys):
    write_tables(tmp_path / "reports" / "comparison")
    monkeypatch.setattr(cm, "OUT_DIR", tmp_path / "reports" / "comparison")    # the script reads the location from there
    monkeypatch.setattr(sys, "argv", ["paper2_figures.py", "3", "1"])
    runpy.run_path(str(src_dir / "paper2_figures.py"), run_name="__main__")
    figures = tmp_path / "reports" / "paper2_figures"
    assert sorted(p.name for p in figures.iterdir()) == ["fig1_trajectories.pdf", "fig1_trajectories.png", "fig3_spectra.pdf",
                                                         "fig3_spectra.png"]
    assert len(capsys.readouterr().out.splitlines()) == 4


@pytest.mark.parametrize("argument", ["5", "0"])
def test_command_line_rejects_a_figure_that_does_not_exist(argument, tmp_path, monkeypatch, src_dir):
    monkeypatch.setattr(cm, "OUT_DIR", tmp_path / "reports" / "comparison")
    monkeypatch.setattr(sys, "argv", ["paper2_figures.py", "1", argument])
    with pytest.raises(SystemExit) as stop:
        runpy.run_path(str(src_dir / "paper2_figures.py"), run_name="__main__")
    assert "Usage (from the repository root)" in str(stop.value) and not (tmp_path / "reports").exists()
