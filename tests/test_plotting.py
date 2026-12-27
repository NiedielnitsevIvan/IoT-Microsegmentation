"""
Functional tests for the plotting modules: plot_topology.TopologyVisualizer
(zones, orbital layout, zone circles, allowed/blocked edges, labels, legend,
saved figure), plot_metrics.generate_report_graph, the per-seed analytics plots
and scientific_plotting (loading, derived columns, aggregate table, figures).

Figures are checked through the artists matplotlib keeps (figures made inside a
plot function are captured with the "figure.hooks" rcParam), the text and
geometry of an SVG export, the files written and the columns each plot reads -
never through rendered pixels (seaborn bootstraps its CI bands with seed=None).

Run: python -m pytest tests/test_plotting.py
"""

import json
import math
import re
import runpy

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import analytics
import scientific_plotting as sp
from plot_metrics import generate_report_graph
from plot_topology import TopologyVisualizer
from policy_synthesizer import PolicySynthesizer

PNG = b"\x89PNG\r\n\x1a\n"
PDF = b"%PDF"
SEEDS = [100, 200, 300]
SCALES = ["small", "medium", "large"]
NOISES = [0.0, 1.0]
SMALL_CONFIG = {"node_size": 450, "font_size": 9, "edge_width": 1.5, "edge_alpha": 0.6,
                "layout_scale": 8.0, "smart_labeling": False}
MEDIUM_CONFIG = {"node_size": 300, "font_size": 6, "edge_width": 1.0, "edge_alpha": 0.5,
                 "layout_scale": 14.0, "smart_labeling": False}
DENSE_CONFIG = {"node_size": 120, "font_size": 4, "edge_width": 0.6, "edge_alpha": 0.4,
                "layout_scale": 16.0, "smart_labeling": True}
LEVEL = {"Sensor": 1, "Camera": 1, "Actuator": 1, "Hub": 2, "Nvr": 2, "Controller": 2,
         "Gateway": 3, "Cloud": 4}


FIGURES = []


@pytest.fixture(autouse=True)
def close_figures():
    # running a module as __main__ re-applies its seaborn theme; keep that out of later tests
    with plt.rc_context():
        yield
    plt.close("all")


@pytest.fixture
def figures(monkeypatch):
    """Every figure pyplot creates during the test; it stays inspectable after plt.close()."""
    FIGURES.clear()
    monkeypatch.setitem(plt.rcParams, "figure.hooks", [f"{__name__}:FIGURES.append"])
    return FIGURES


def plotted(ax, legend=None):
    """{legend entry: [(x, y), ...]} of the line drawn in that entry's colour."""
    legend = legend or ax.get_legend()
    lines = {}
    for text, handle in zip(legend.get_texts(), legend.legend_handles):
        line, = [ln for ln in ax.lines if len(ln.get_xdata())
                 and mcolors.same_color(ln.get_color(), handle.get_color())]
        lines[text.get_text()] = np.column_stack([line.get_xdata(), line.get_ydata()])
    return lines


def node(node_id, role, zone):
    return {"id": node_id, "role": role, "zone": zone}


def edge(src, dst, proto="MQTT", port=1883):
    return {"src": src, "dst": dst, "proto": proto, "port": port}


# Zone 1: S1, S2 -> H1; Zone 2: C1 -> N1; Core: G1 (zone 1 gateway) -> CL1.
# S1 -> S2 and S1 -> H1 over HTTP:80 are not in the policy.
HOME_NODES = [node("S1", "sensor", 1), node("S2", "sensor", 1), node("H1", "hub", 1),
              node("G1", "gateway", 1), node("C1", "camera", 2), node("N1", "nvr", 2),
              node("CL1", "cloud", 0)]
ALLOWED = [edge("S1", "H1"), edge("S2", "H1"), edge("C1", "N1", "RTSP", 554), edge("H1", "G1"),
           edge("G1", "CL1", "HTTPS", 443)]
BLOCKED = [edge("S1", "S2"), edge("S1", "H1", "HTTP", 80)]


def visualizer(tmp_path, nodes=HOME_NODES, edges=ALLOWED + BLOCKED, policy=None, seed=1):
    topo_path, policy_path = tmp_path / "topology.json", tmp_path / "policy.csv"
    topo_path.write_text(json.dumps({"nodes": nodes, "edges": edges}))
    if policy is not None:
        pd.DataFrame(policy, columns=["src", "dst", "proto", "port"]).to_csv(policy_path, index=False)
    return TopologyVisualizer(str(topo_path), str(policy_path), seed)


def home(tmp_path):
    return visualizer(tmp_path, policy=ALLOWED + [ALLOWED[1]])


def axes():
    return plt.figure().gca()


def drawn_edges(viz, pos):
    """(arrows, dashed LineCollections) that _draw_edges adds to a fresh axes."""
    ax = axes()
    viz._draw_edges(pos)
    return list(ax.patches), list(ax.collections)


def segment_pairs(collection, pos):
    def name(point):
        return next(n for n, p in pos.items() if np.allclose(p, point))
    return sorted((name(a), name(b)) for a, b in collection.get_segments())


def rule(e):
    return e["src"], e["dst"], e["proto"], int(e["port"])


def svg_comments(path):
    return re.findall(r"<!-- (.*?) -->", path.read_text())


def test_loads_topology_as_multigraph_policy_and_devices(tmp_path):
    viz = home(tmp_path)
    assert sorted(viz.graph.nodes) == sorted(n["id"] for n in HOME_NODES)
    assert viz.graph.number_of_edges() == 7 and viz.graph.number_of_edges("S1", "H1") == 2
    assert viz.graph.nodes["C1"] == {"id": "C1", "role": "camera", "zone": 2}
    assert len(viz.policy) == 6 and list(viz.policy.columns) == ["src", "dst", "proto", "port"]
    devices = viz._device_map
    assert {n: (d.role, d.zone) for n, d in devices.items()} == {
        n["id"]: (n["role"], n["zone"]) for n in HOME_NODES}
    assert viz.seed == 1 and viz.plot_config == SMALL_CONFIG


@pytest.mark.parametrize("n, config", [(50, SMALL_CONFIG), (51, MEDIUM_CONFIG),
                                       (150, MEDIUM_CONFIG), (151, DENSE_CONFIG)])
def test_plot_config_adapts_to_node_count(tmp_path, n, config):
    viz = visualizer(tmp_path, nodes=[node(f"S{i}", "sensor", 1) for i in range(n)], edges=[])
    assert viz.plot_config == config


def test_zones_group_core_roles_and_unzoned_devices(tmp_path):
    nodes = [node("S1", "sensor", 2), node("G1", "gateway", 3), node("X1", "actuator", None),
             node("CL1", "cloud", 0), node("H1", "hub", 1), node("S2", "sensor", 2),
             node("A0", "actuator", 0)]
    zones = visualizer(tmp_path, nodes=nodes, edges=[])._get_zones_with_nodes()
    assert dict(zones) == {"Zone 2": ["S1", "S2"], "Core": ["G1", "CL1"],
                           "Infrastructure": ["X1"], "Zone 1": ["H1"], "Zone 0": ["A0"]}


def test_layout_puts_core_at_origin_and_zones_on_a_ring(tmp_path):
    viz = home(tmp_path)
    pos, centres = viz._compute_zoned_layout()
    assert list(centres) == ["Core", "Zone 1", "Zone 2"]
    assert np.allclose(list(centres.values()), [[0, 0], [8, 0], [-8, 0]])
    assert sorted(pos) == sorted(viz.graph.nodes)
    # spring_layout rescales each zone to mean 0 and max |coordinate| 1 before scaling
    for zone, members, scale in [("Core", ["G1", "CL1"], 1.8),
                                 ("Zone 1", ["S1", "S2", "H1"], 8 * 0.35 + 0.4 * math.sqrt(3)),
                                 ("Zone 2", ["C1", "N1"], 8 * 0.35 + 0.4 * math.sqrt(2))]:
        offsets = np.array([pos[n] for n in members]) - centres[zone]
        assert np.allclose(offsets.mean(axis=0), 0)
        assert np.abs(offsets).max() == pytest.approx(scale)
    again, _ = viz._compute_zoned_layout()
    assert all(np.array_equal(pos[n], again[n]) for n in pos)
    # the ring is ordered by zone name, not by the order devices appear in the file
    _, reordered = visualizer(tmp_path, nodes=HOME_NODES[::-1])._compute_zoned_layout()
    assert {z: tuple(c) for z, c in reordered.items()} == {z: tuple(c) for z, c in centres.items()}


def test_single_outer_zone_shares_the_origin_with_core(tmp_path):
    nodes = [node("S1", "sensor", 1), node("S2", "sensor", 1), node("G1", "gateway", 1)]
    pos, centres = visualizer(tmp_path, nodes=nodes, edges=[edge("S1", "S2")])._compute_zoned_layout()
    assert np.allclose(list(centres.values()), [[0, 0], [0, 0]])
    assert np.array_equal(pos["G1"], [0, 0])  # a lone device sits on its zone centre
    offsets = np.array([pos["S1"], pos["S2"]])
    assert np.abs(offsets).max() == pytest.approx(3.0 + 0.4 * math.sqrt(2))


def test_high_level_devices_form_the_zone_nucleus(tmp_path):
    # no edges, so only the nucleus/orbit shells (not spring attraction) can centre the hub
    nodes = [node("H1", "hub", 1)] + [node(f"S{i}", "sensor", 1) for i in range(1, 5)] + [
        node("C1", "camera", 2)]
    pos, centres = visualizer(tmp_path, nodes=nodes, edges=[])._compute_zoned_layout()
    dist = {n: np.linalg.norm(pos[n] - centres["Zone 1"]) for n in ["H1", "S1", "S2", "S3", "S4"]}
    assert dist["H1"] < 0.1 * min(dist[f"S{i}"] for i in range(1, 5))
    assert np.allclose(pos["C1"], centres["Zone 2"])


def test_zone_circles_radius_colour_and_title(tmp_path):
    # cutoff = 0.6 * layout_scale = 4.8: a node counts for every centre it is that close to
    centres = {"Core": np.array([0.0, 0.0]), "Zone 1": np.array([8.0, 0.0]),
               "Zone 2": np.array([-8.0, 0.0])}
    pos = {"a": (1, 0), "b": (0, 2), "e": (0, 4), "c": (8, 3), "d": (20, 0)}
    ax = axes()
    home(tmp_path)._draw_zones(ax, centres, pos)
    circles = list(ax.patches)
    assert [c.get_radius() for c in circles] == [3.0, 3.5, 2.0]  # Core: 4 + 0.5 capped at 3
    assert [tuple(c.center) for c in circles] == [(0, 0), (8, 0), (-8, 0)]
    expected = ["#EEEEEE", mcolors.hsv_to_rgb([0.618, 0.25, 0.9]),
                mcolors.hsv_to_rgb([1.236 % 1, 0.25, 0.9])]
    assert [c.get_zorder() for c in circles] == [0, 0, 0]
    for circle, colour in zip(circles, expected):
        assert np.allclose(circle.get_facecolor(), mcolors.to_rgba(colour, 0.4))
    assert [t.get_text() for t in ax.texts] == ["Core", "Zone 1", "Zone 2"]
    assert np.allclose([t.get_position() for t in ax.texts], [(0, 3.2), (8, 3.7), (-8, 2.2)])
    ax = axes()
    home(tmp_path)._draw_zones(ax, {"Core": np.zeros(2)}, {"a": (1, 0)})
    assert ax.patches[0].get_radius() == 1.5  # below the cap the Core keeps its own radius


def test_policy_splits_edges_into_allowed_arrows_and_blocked_dashes(tmp_path):
    viz = home(tmp_path)
    pos, _ = viz._compute_zoned_layout()
    arrows, lines = drawn_edges(viz, pos)
    # the duplicated policy row is one rule; S1 -> H1 over HTTP:80 differs only by proto/port
    assert len(arrows) == 5
    assert all(np.allclose(a.get_edgecolor(), mcolors.to_rgba("tab:green", 0.6)) for a in arrows)
    assert len(lines) == 1
    assert segment_pairs(lines[0], pos) == [("S1", "H1"), ("S1", "S2")]
    assert np.allclose(lines[0].get_edgecolor(), [mcolors.to_rgba("tab:red", 0.24)])
    assert lines[0].get_linestyle()[0][1] is not None  # dashed
    assert lines[0].get_linewidth()[0] == pytest.approx(1.2)


def test_a_rule_allows_only_its_own_protocol_and_port(tmp_path):
    variants = [edge("S1", "H1", "CoAP", 1883), edge("S1", "H1", "MQTT", 8883)]
    viz = visualizer(tmp_path, edges=ALLOWED + variants, policy=ALLOWED)
    pos, _ = viz._compute_zoned_layout()
    arrows, lines = drawn_edges(viz, pos)
    assert len(arrows) == 5 and segment_pairs(lines[0], pos) == [("S1", "H1"), ("S1", "H1")]


def test_missing_policy_file_blocks_every_edge(tmp_path):
    viz = visualizer(tmp_path)
    assert viz.policy.empty
    pos, _ = viz._compute_zoned_layout()
    arrows, lines = drawn_edges(viz, pos)
    assert arrows == [] and len(lines) == 1 and len(lines[0].get_segments()) == 7


def test_policy_covering_the_topology_blocks_nothing(tmp_path):
    viz = visualizer(tmp_path, edges=ALLOWED, policy=ALLOWED)
    arrows, lines = drawn_edges(viz, viz._compute_zoned_layout()[0])
    assert len(arrows) == 5 and lines == []


def test_nodes_are_drawn_per_device_class(tmp_path):
    viz = home(tmp_path)
    ax = axes()
    viz._draw_nodes(viz._compute_zoned_layout()[0])
    drawn = {c.get_label(): c for c in ax.collections}
    assert {label: len(c.get_offsets()) for label, c in drawn.items()} == {
        "Sensor": 2, "Hub": 1, "Gateway": 1, "Camera": 1, "Nvr": 1, "Cloud": 1}
    for label, colour in [("Sensor", "tab:blue"), ("Hub", "tab:red"), ("Cloud", "tab:gray")]:
        assert np.allclose(drawn[label].get_facecolor(), [mcolors.to_rgba(colour, 0.9)])
    assert all(list(c.get_sizes()) == [450] for c in drawn.values())


def test_sparse_graph_labels_every_device(tmp_path):
    viz = home(tmp_path)
    ax = axes()
    viz._draw_smart_labels(viz._compute_zoned_layout()[0])
    assert sorted(t.get_text() for t in ax.texts) == sorted(n["id"] for n in HOME_NODES)
    assert {t.get_fontsize() for t in ax.texts} == {9}


DENSE_UPPER = [node("H1", "hub", 1), node("N1", "nvr", 2), node("K1", "controller", 1),
               node("G1", "gateway", 1), node("CL1", "cloud", 0)]
DENSE_NODES = DENSE_UPPER + [node(f"S{i}", "sensor", 1 + i % 3) for i in range(146)]  # 151


def test_dense_graph_labels_only_aggregation_level_and_above(tmp_path):
    viz = visualizer(tmp_path, nodes=DENSE_NODES, edges=[])
    ax = axes()
    viz._draw_smart_labels({n["id"]: np.array([i, 0.0]) for i, n in enumerate(DENSE_NODES)})
    assert sorted(t.get_text() for t in ax.texts) == sorted(n["id"] for n in DENSE_UPPER)
    assert {t.get_fontsize() for t in ax.texts} == {4}


def test_dense_graph_draws_with_its_own_ring_node_and_edge_sizes(tmp_path):
    rules = [edge("S0", "H1"), edge("S1", "H1")]
    viz = visualizer(tmp_path, nodes=DENSE_NODES, edges=rules + [edge("S0", "S3")], policy=rules)
    pos, centres = viz._compute_zoned_layout()
    r = 16 * math.sqrt(3) / 2  # three outer zones 120 degrees apart on a ring of radius 16
    assert np.allclose(list(centres.values()), [[0, 0], [16, 0], [-8, r], [-8, -r]])
    arrows, lines = drawn_edges(viz, pos)
    assert [(a.get_linewidth(), a.get_edgecolor()[3]) for a in arrows] == [(0.6, 0.4)] * 2
    assert lines[0].get_linewidth()[0] == pytest.approx(0.48)
    assert lines[0].get_edgecolor()[0][3] == pytest.approx(0.16)
    ax = axes()
    viz._draw_nodes(pos)
    assert {size for c in ax.collections for size in c.get_sizes()} == {120}


def test_legend_lists_flow_styles_then_present_roles_by_level(tmp_path):
    ax = axes()
    home(tmp_path)._create_legend(ax)
    legend = ax.get_legend()
    labels = [t.get_text() for t in legend.get_texts()]
    assert labels[:4] == ["Allowed Flow", "Blocked", "Zone", ""]
    assert sorted(labels[4:]) == ["Camera", "Cloud", "Gateway", "Hub", "Nvr", "Sensor"]
    assert [LEVEL[r] for r in labels[4:]] == sorted(LEVEL[r] for r in labels[4:])
    assert legend.get_title().get_text() == "Legend"
    allowed, blocked = legend.legend_handles[:2]
    assert (allowed.get_color(), allowed.get_linestyle()) == ("tab:green", "-")
    assert (blocked.get_color(), blocked.get_linestyle()) == ("tab:red", "--")


def test_create_plot_writes_png_and_closes_figure(tmp_path, capsys):
    out = tmp_path / "nested" / "dir" / "topology.png"
    home(tmp_path).create_plot(str(out), width=300, height=200)
    assert out.read_bytes().startswith(PNG)
    assert plt.get_fignums() == []
    assert f"Visualization saved to {out}" in capsys.readouterr().out


@pytest.mark.parametrize("with_labels", [True, False])
def test_create_plot_draws_title_zones_legend_and_optional_labels(tmp_path, with_labels):
    out = tmp_path / "topology.svg"
    viz = visualizer(tmp_path, edges=ALLOWED, policy=ALLOWED)  # 7 devices, 5 rules
    viz.create_plot(str(out), width=300, height=200, with_labels=with_labels)
    texts = svg_comments(out)
    assert 'id="xtick_' not in out.read_text()  # axes hidden
    assert "IoT Topology Audit (nodes_count=7)" in texts
    assert {"Core", "Zone 1", "Zone 2", "Legend", "Allowed Flow", "Blocked", "Nvr"} <= set(texts)
    ids = {n["id"] for n in HOME_NODES}
    assert ids & set(texts) == (ids if with_labels else set())


def test_generated_topology_with_synthesized_policy(tmp_path, make_topology):
    topo, topo_path = make_topology("small", 100, 1.0)
    policy_path = tmp_path / "policy.csv"
    policy = PolicySynthesizer(str(policy_path), topo_json=topo, seed=100, noise_scale=1.0,
                               n_clusters=2).synthesize()
    viz = TopologyVisualizer(str(topo_path), str(policy_path), 100)
    pos, centres = viz._compute_zoned_layout()
    assert sorted(pos) == sorted(n["id"] for n in topo["nodes"])
    assert set(centres) == {"Core"} | {f"Zone {n['zone']}" for n in topo["nodes"]
                                       if n["role"] not in ("gateway", "cloud")}
    kept, all_edges = {rule(e) for e in policy}, {rule(e) for e in topo["edges"]}
    arrows, lines = drawn_edges(viz, pos)
    blocked = sum(len(c.get_segments()) for c in lines)
    assert (len(arrows), blocked) == (len(kept), len(all_edges - kept))
    assert 0 < len(kept) < len(all_edges) and kept <= all_edges
    out = tmp_path / "topology.png"
    viz.create_plot(str(out), width=400, height=300)
    assert out.read_bytes().startswith(PNG)


@pytest.mark.xfail(strict=True, raises=pd.errors.EmptyDataError,
                   reason="BUG: an empty policy is saved as a header-less CSV "
                          "that TopologyVisualizer._load_policy cannot parse (EmptyDataError)")
def test_empty_policy_written_by_synthesizer_blocks_every_edge(tmp_path):
    nodes = [node("S1", "sensor", 1), node("S2", "sensor", 1), node("H1", "hub", 1)]
    topo = {"nodes": nodes, "edges": [edge("S1", "S2")]}
    policy_path = tmp_path / "policy.csv"
    # the only rule is sensor-to-sensor, so horizontal pruning empties the policy
    assert PolicySynthesizer(str(policy_path), topo_json=topo, seed=0, noise_scale=0.0,
                             n_clusters=1).synthesize() == []
    viz = visualizer(tmp_path, nodes=nodes, edges=topo["edges"])  # reads that policy.csv
    arrows, lines = drawn_edges(viz, viz._compute_zoned_layout()[0])
    assert arrows == [] and len(lines[0].get_segments()) == 1


REPORT = {"ASR": 0.2, "wASR": 0.4, "LMI_reduction": 0.6, "FBR": 0.8}


def test_report_graph_writes_png_and_closes_figure(tmp_path, capsys):
    out = tmp_path / "reports" / "7" / "metrics_plot.png"
    generate_report_graph(REPORT, seed=7, noise_scale=2.5, out_path=str(out))
    assert out.read_bytes().startswith(PNG)
    assert plt.get_fignums() == []
    assert f"Metrics graph saved: {out}" in capsys.readouterr().out


def test_report_graph_bars_follow_metric_order_on_unit_axis(tmp_path):
    out = tmp_path / "metrics_plot.svg"
    generate_report_graph(REPORT, seed=7, noise_scale=2.5, out_path=out)
    svg = out.read_text()
    texts = svg_comments(out)
    assert texts[:4] == ["ASR", "Weighted ASR", "LMI Reduction", "Heuristic FBR"]
    assert texts[4:10] == ["0.0", "0.2", "0.4", "0.6", "0.8", "1.0"]  # ylim(0, 1)
    assert "ASR &amp; LMI reduction (seed=7, noise=2.5)" in texts
    heights = []
    for path in re.findall(r'<g id="patch_\d+">\s*<path d="([^"]+)"', svg):
        ys = [float(v) for v in re.findall(r"-?[\d.]+", path)][1::2]
        heights.append(max(ys) - min(ys))
    # patch 1 is the figure, patch 2 the axes background spanning y = 0..1
    assert np.allclose([h / heights[1] for h in heights[2:6]], [0.2, 0.4, 0.6, 0.8])


def test_report_graph_needs_every_metric(tmp_path):
    with pytest.raises(KeyError, match="FBR"):
        generate_report_graph({k: v for k, v in REPORT.items() if k != "FBR"}, 7, 2.5,
                              str(tmp_path / "plot.png"))
    assert not (tmp_path / "plot.png").exists()


def merged_row(seed, scale, noise):
    """One scale_merged_metrics row; values vary with the seed (so means/stds are easy)
    and with the scale (so a plot showing the wrong scale's data is caught)."""
    k, i = SEEDS.index(seed), SCALES.index(scale)
    e_total, e_policy, w_policy = int(10 * (i + 1) + 10 * noise), 5 + k, 0.1 * (k + 1)
    w_full = 0.5 * (i + 1)
    return {"scale": scale, "noise_scale": noise, "E_total": e_total, "E_policy": e_policy,
            "ASR": 0.1 * (k + 1), "wASR": 0.2 + 0.1 * k + 0.2 * i, "LMI_full": 0.4,
            "LMI_policy": 0.2, "wLMI_full": w_full, "wLMI_policy": w_policy,
            "LMI_reduction": 0.5, "wLMI_reduction": 1 - w_policy / w_full, "FB": k,
            "FBR": 0.01 * (k + 1) * noise + 0.1 * i, "PC": e_policy, "PCR": e_policy / e_total,
            "N_devices": 30 * (i + 1)}


def merged_path(root, seed, scale):
    return root / "reports" / str(seed) / f"scale_merged_metrics({scale}).csv"


def write_merged(root, seeds=SEEDS, keep=None, drop=()):
    for seed in seeds:
        for scale in SCALES:
            df = pd.DataFrame([merged_row(seed, scale, noise) for noise in NOISES])
            df = df[[c for c in df.columns if keep is None or c in keep]].drop(columns=list(drop))
            path = merged_path(root, seed, scale)
            path.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(path, index=False)


ANALYTICS_PLOTS = {
    "plot_noise_fbr": ("noise_fbr.png", {"noise_scale", "FBR"}),
    "plot_noise_w_asr": ("noise_w_asr.png", {"noise_scale", "wASR"}),
    "plot_noise_lmi_reduction": ("noise_lmi_reduction.png", {"noise_scale", "wLMI_reduction"}),
    "plot_fbr_vs_asr": ("fbr_vs_asr.png", {"noise_scale", "wASR", "FBR", "N_devices"}),
    "plot_scale_false_block_rate": ("scale_fbr.png", {"noise_scale", "E_total", "FBR", "N_devices"}),
    "plot_scale_weighted_asr": ("scale_weighted_asr.png",
                                {"noise_scale", "E_total", "wASR", "N_devices"}),
    "plot_scale_weighted_lmi_reduction": ("scale_weighted_lmi_reduction.png",
                                          {"noise_scale", "E_total", "wLMI_reduction", "N_devices"}),
}


def test_analytics_constants_match_the_experiment_grid():
    assert analytics.SEEDS == SEEDS and [s.lower() for s in analytics.SCALES] == SCALES


def test_analytics_load_data_reads_csv_or_explains_what_is_missing(tmp_path):
    write_merged(tmp_path, seeds=[100])
    path = merged_path(tmp_path, 100, "medium")
    assert analytics.load_data(path).equals(pd.read_csv(path))
    with pytest.raises(FileNotFoundError, match=r"nope\.csv\. Run src/run_experiment\.py first"):
        analytics.load_data(tmp_path / "nope.csv")


@pytest.mark.parametrize("name", ANALYTICS_PLOTS)
def test_analytics_plot_writes_one_png_per_seed_from_its_columns(tmp_path, monkeypatch, name):
    filename, columns = ANALYTICS_PLOTS[name]
    write_merged(tmp_path, keep=columns)
    monkeypatch.chdir(tmp_path)
    getattr(analytics, name)()
    for seed in SEEDS:
        assert (tmp_path / "reports" / str(seed) / filename).read_bytes().startswith(PNG)
    assert len(list(tmp_path.rglob("*.png"))) == 3
    assert plt.get_fignums() == []


@pytest.mark.parametrize("name, column", [(n, c) for n, (_, cols) in ANALYTICS_PLOTS.items()
                                          for c in sorted(cols)])
def test_analytics_plot_fails_without_a_column_it_plots(tmp_path, monkeypatch, name, column):
    write_merged(tmp_path, drop=[column])
    monkeypatch.chdir(tmp_path)
    with pytest.raises((KeyError, ValueError)):
        getattr(analytics, name)()
    assert list(tmp_path.rglob("*.png")) == []


def test_analytics_plot_stops_at_the_first_seed_without_data(tmp_path, monkeypatch):
    write_merged(tmp_path, seeds=[100, 300])
    monkeypatch.chdir(tmp_path)
    with pytest.raises(FileNotFoundError, match=r"reports/200/scale_merged_metrics\(small\)\.csv"):
        analytics.plot_noise_fbr()
    assert [p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*.png")] == [
        "reports/100/noise_fbr.png"]


@pytest.mark.parametrize("name, column", [("plot_noise_fbr", "FBR"), ("plot_noise_w_asr", "wASR"),
                                          ("plot_noise_lmi_reduction", "wLMI_reduction")])
def test_analytics_noise_plot_draws_a_line_per_scale_of_its_seed(tmp_path, monkeypatch, figures,
                                                                 name, column):
    write_merged(tmp_path)
    monkeypatch.chdir(tmp_path)
    getattr(analytics, name)()
    assert len(figures) == len(SEEDS)
    for seed, fig in zip(SEEDS, figures):
        ax, = fig.axes
        assert ax.get_title().endswith(f"(Seed={seed})")
        assert ax.get_legend().get_title().get_text() == "Scale of the Network"
        lines = plotted(ax)
        assert list(lines) == ["Small", "Medium", "Large"]
        for scale in SCALES:
            expected = [(n, merged_row(seed, scale, n)[column]) for n in NOISES]
            assert np.allclose(lines[scale.capitalize()], expected)


def scale_panels(fig, seed):
    """(axes, the two merged rows it plots) for each scale panel, checking the shared titles."""
    assert fig.get_suptitle().endswith(f"(Seed={seed})")
    for ax, scale in zip(fig.axes, SCALES, strict=True):
        rows = [merged_row(seed, scale, n) for n in NOISES]
        assert ax.get_title() == f"{scale.capitalize()} Network ({rows[0]['N_devices']} devices)"
        assert ax.get_legend().get_title().get_text() == "Noise scale"
        yield ax, rows


def test_analytics_trade_off_plot_scatters_wasr_against_fbr(tmp_path, monkeypatch, figures):
    write_merged(tmp_path)
    monkeypatch.chdir(tmp_path)
    analytics.plot_fbr_vs_asr()
    assert len(figures) == len(SEEDS)
    for seed, fig in zip(SEEDS, figures):
        for ax, rows in scale_panels(fig, seed):
            assert np.allclose(ax.collections[0].get_offsets(), [(r["wASR"], r["FBR"]) for r in rows])


@pytest.mark.parametrize("name, column", [("plot_scale_false_block_rate", "FBR"),
                                          ("plot_scale_weighted_asr", "wASR"),
                                          ("plot_scale_weighted_lmi_reduction", "wLMI_reduction")])
def test_analytics_scale_plot_draws_a_bar_per_run_over_its_edge_count(tmp_path, monkeypatch,
                                                                      figures, name, column):
    write_merged(tmp_path)
    monkeypatch.chdir(tmp_path)
    getattr(analytics, name)()
    assert len(figures) == len(SEEDS)
    for seed, fig in zip(SEEDS, figures):
        for ax, rows in scale_panels(fig, seed):
            assert [t.get_text() for t in ax.get_xticklabels()] == [str(r["E_total"]) for r in rows]
            assert np.allclose([[b.get_height() for b in c] for c in ax.containers],
                               [[r[column]] for r in rows])  # one hue (noise level) per run


def test_barplot_helper_labels_bars_per_hue_and_fixes_ticks():
    df = pd.DataFrame({"E_total": [10, 10, 20, 20], "noise_scale": [0.0, 1.0, 0.0, 1.0],
                       "FBR": [0.1, 0.2, 0.3, 0.4]})
    ax = axes()
    analytics._create_barplot(df, ax, x_metric="E_total", y_metric="FBR", hue="noise_scale")
    assert [[b.get_height() for b in c] for c in ax.containers] == [[0.1, 0.3], [0.2, 0.4]]
    assert [t.get_text() for t in ax.texts] == ["0.1", "0.3", "0.2", "0.4"]
    assert np.allclose(ax.get_yticks(), [0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45,
                                         0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    assert ax.get_xlabel() == "E_total" and ax.get_ylabel() == "FBR"


@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_barplot_helper_without_hue_averages_each_x():
    df = pd.DataFrame({"E_total": [10, 10, 20, 20], "FBR": [0.1, 0.2, 0.3, 0.4]})
    ax = axes()
    analytics._create_barplot(df, ax, x_metric="E_total", y_metric="FBR")
    assert np.allclose([b.get_height() for c in ax.containers for b in c], [0.15, 0.35])
    assert [t.get_text() for t in ax.texts] == ["0.15", "0.35"]


def test_analytics_main_writes_every_figure_for_every_seed(tmp_path, monkeypatch, src_dir):
    write_merged(tmp_path)
    monkeypatch.chdir(tmp_path)
    runpy.run_path(str(src_dir / "analytics.py"), run_name="__main__")
    written = sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*.png"))
    assert written == sorted(f"reports/{seed}/{name}" for seed in SEEDS
                             for name, _ in ANALYTICS_PLOTS.values())
    assert plt.get_fignums() == []


@pytest.fixture
def paper_dirs(tmp_path, monkeypatch):
    monkeypatch.setattr(sp, "BASE_DIR", str(tmp_path / "reports"))
    monkeypatch.setattr(sp, "OUTPUT_DIR", str(tmp_path / "out" / "figures"))
    return tmp_path


def test_scientific_constants_match_the_experiment_grid():
    assert sp.SEEDS == SEEDS and sp.SCALES == SCALES
    assert sp.SCALE_ORDER == [sp.SCALE_LABELS[s] for s in SCALES]


def test_load_all_data_tags_rows_and_derives_missing_ratios(paper_dirs):
    write_merged(paper_dirs, drop=["PCR", "wLMI_reduction"])
    df = sp.load_all_data()
    assert len(df) == 18
    assert list(df["Seed"]) == [s for s in SEEDS for _ in SCALES for _ in (0, 1)]
    assert list(df["scale_key"]) == [s for _ in SEEDS for s in SCALES for _ in (0, 1)]
    assert list(df["Scale"]) == [sp.SCALE_LABELS[s] for s in df["scale_key"]]
    row = df[(df["Seed"] == 300) & (df["scale_key"] == "medium") & (df["noise_scale"] == 1.0)].iloc[0]
    assert row["PCR"] == pytest.approx(7 / 30)
    assert row["wLMI_reduction"] == pytest.approx(1 - 0.3 / 1.0)


def test_load_all_data_keeps_ratios_already_in_the_csv(paper_dirs):
    write_merged(paper_dirs)
    path = merged_path(paper_dirs, 200, "large")
    df = pd.read_csv(path).assign(PCR=0.123, wLMI_reduction=0.456)
    df.to_csv(path, index=False)
    loaded = sp.load_all_data()
    row = loaded[(loaded["Seed"] == 200) & (loaded["scale_key"] == "large")]
    assert list(row["PCR"]) == [0.123, 0.123] and list(row["wLMI_reduction"]) == [0.456, 0.456]


def test_derived_wlmi_reduction_is_zero_without_baseline_lateral_movement(paper_dirs):
    write_merged(paper_dirs, drop=["wLMI_reduction"])
    path = merged_path(paper_dirs, 100, "small")
    pd.read_csv(path).assign(wLMI_full=0.0, wLMI_policy=[0.0, 0.3]).to_csv(path, index=False)
    df = sp.load_all_data()
    assert list(df["wLMI_reduction"][:2]) == [0.0, 0.0]  # 0/0 and x/0
    assert df["wLMI_reduction"].notna().all()


def test_load_all_data_requires_every_seed_and_scale(paper_dirs, capsys):
    write_merged(paper_dirs)
    missing = merged_path(paper_dirs, 300, "medium")
    missing.unlink()
    with pytest.raises(FileNotFoundError, match=r"Expected 9 merged CSV files .* found 8"):
        sp.load_all_data()
    assert f"Warning: Missing file {missing}" in capsys.readouterr().out


def test_export_aggregated_table_mean_and_std_across_seeds(paper_dirs):
    write_merged(paper_dirs, drop=["PCR", "wLMI_reduction"])
    sp.export_aggregated_table(sp.load_all_data())
    table = pd.read_csv(paper_dirs / "out" / "figures" / "aggregated_metrics_mean_std.csv")
    metrics = ["E_total", "E_policy", "ASR", "wASR", "LMI_full", "LMI_policy", "wLMI_full",
               "wLMI_policy", "LMI_reduction", "wLMI_reduction", "FB", "FBR", "PCR"]
    assert list(table.columns) == ["scale_key", "noise_scale"] + [
        f"{m}_{stat}" for m in metrics for stat in ("mean", "std")]
    assert list(zip(table["scale_key"], table["noise_scale"])) == [
        (s, n) for s in sorted(SCALES) for n in (0.0, 1.0)]
    small = table[(table["scale_key"] == "small") & (table["noise_scale"] == 0.0)].iloc[0]
    expected = {"E_total_mean": 10, "E_total_std": 0, "E_policy_mean": 6, "E_policy_std": 1,
                "ASR_mean": 0.2, "ASR_std": 0.1, "wLMI_reduction_mean": 0.6,
                "wLMI_reduction_std": 0.2, "FB_mean": 1, "FB_std": 1, "PCR_mean": 0.6,
                "PCR_std": 0.1, "FBR_mean": 0, "FBR_std": 0}
    assert {k: small[k] for k in expected} == pytest.approx(expected)
    large = table[(table["scale_key"] == "large") & (table["noise_scale"] == 1.0)].iloc[0]
    # PCR = 5/40, 6/40, 7/40; FBR = 0.21, 0.22, 0.23; std rounded to 4 places
    assert (large["PCR_mean"], large["PCR_std"]) == (0.15, 0.025)
    assert (large["FBR_mean"], large["FBR_std"]) == (0.22, 0.01)
    large0 = table[(table["scale_key"] == "large") & (table["noise_scale"] == 0.0)].iloc[0]
    assert (large0["PCR_mean"], large0["PCR_std"]) == (0.2, 0.0333)


PAPER_FIGURES = {
    "plot_wasr": ("fig1_wasr_vs_noise", ["noise_scale", "wASR", "Scale"]),
    "plot_fbr": ("fig2_fbr_vs_noise", ["noise_scale", "FBR", "Scale"]),
    "plot_wlmi_before_after": ("fig3_wlmi_before_after",
                               ["noise_scale", "Seed", "scale_key", "wLMI_full", "wLMI_policy"]),
    "plot_pcr": ("fig4_pcr_vs_noise", ["noise_scale", "PCR", "Scale"]),
}


@pytest.fixture
def paper_data(paper_dirs):
    write_merged(paper_dirs)
    return sp.load_all_data()


@pytest.mark.parametrize("with_titles", [False, True])
@pytest.mark.parametrize("name", PAPER_FIGURES)
def test_paper_figure_written_as_png_and_pdf_from_its_columns(paper_dirs, paper_data, monkeypatch,
                                                              figures, name, with_titles):
    stem, columns = PAPER_FIGURES[name]
    monkeypatch.setattr(sp, "WITH_TITLES", with_titles)
    getattr(sp, name)(paper_data[columns])
    out = paper_dirs / "out" / "figures"
    assert sorted(p.name for p in out.iterdir()) == [f"{stem}.pdf", f"{stem}.png"]
    assert (out / f"{stem}.png").read_bytes().startswith(PNG)
    assert (out / f"{stem}.pdf").read_bytes().startswith(PDF)
    assert plt.get_fignums() == []
    fig, = figures
    title = fig.get_suptitle() if name == "plot_wlmi_before_after" else fig.axes[0].get_title()
    assert (title != "") == with_titles


@pytest.mark.parametrize("name, column", [("plot_wasr", "wASR"), ("plot_fbr", "FBR"),
                                          ("plot_pcr", "PCR")])
def test_paper_line_figure_plots_the_seed_mean_of_each_scale(paper_data, figures, name, column):
    getattr(sp, name)(paper_data)
    ax, = figures[0].axes
    lines = plotted(ax)
    assert list(lines)[:3] == [sp.SCALE_LABELS[s] for s in SCALES]
    for scale in SCALES:
        expected = [(n, np.mean([merged_row(s, scale, n)[column] for s in SEEDS])) for n in NOISES]
        assert np.allclose(lines[sp.SCALE_LABELS[scale]], expected)
    assert ax.get_legend().get_title().get_text() == sp.LEGEND_TITLE
    assert (ax.get_xlabel(), ax.get_xlim()) == (sp.X_LABEL, (0, 5))


def test_fbr_figure_marks_the_five_percent_threshold(paper_data, figures):
    sp.plot_fbr(paper_data)
    lines = plotted(figures[0].axes[0])
    assert list(lines)[3:] == ["Поріг прийнятності (5%)"]
    assert np.allclose(lines["Поріг прийнятності (5%)"][:, 1], 0.05)


def test_wlmi_figure_compares_before_and_after_for_each_scale(paper_data, figures):
    sp.plot_wlmi_before_after(paper_data)
    axes_ = figures[0].axes
    assert [ax.get_title() for ax in axes_] == [sp.SCALE_TITLES[s] for s in SCALES]
    assert [ax.get_legend() is not None for ax in axes_] == [False, False, True]
    assert [ax.get_ylabel() != "" for ax in axes_] == [True, False, False]
    legend = axes_[2].get_legend()
    assert legend.get_title().get_text() == "Стан"
    for ax, scale in zip(axes_, SCALES):
        assert ax.get_xlim() == (0, 5)
        lines = plotted(ax, legend)
        for state, column in [("До сегментації", "wLMI_full"), ("Після сегментації", "wLMI_policy")]:
            expected = [(n, np.mean([merged_row(s, scale, n)[column] for s in SEEDS])) for n in NOISES]
            assert np.allclose(lines[state], expected)


@pytest.mark.parametrize("name, column", [(n, c) for n, (_, cols) in PAPER_FIGURES.items()
                                          for c in cols])
def test_paper_figure_fails_without_a_column_it_plots(paper_dirs, paper_data, name, column):
    with pytest.raises((KeyError, ValueError)):
        getattr(sp, name)(paper_data.drop(columns=[column]))
    assert not (paper_dirs / "out").exists()


@pytest.mark.filterwarnings("ignore:Ignoring `palette` because no `hue`")
def test_wlmi_figure_tolerates_a_scale_without_rows(paper_dirs, paper_data, figures):
    sp.plot_wlmi_before_after(paper_data[paper_data["scale_key"] != "large"])
    out = paper_dirs / "out" / "figures"
    assert sorted(p.name for p in out.iterdir()) == ["fig3_wlmi_before_after.pdf",
                                                     "fig3_wlmi_before_after.png"]
    empty = figures[0].axes[2]
    assert empty.get_legend() is None and not empty.lines


def test_scientific_main_writes_all_figures_and_table(tmp_path, monkeypatch, src_dir, capsys):
    write_merged(tmp_path)
    monkeypatch.chdir(tmp_path)
    runpy.run_path(str(src_dir / "scientific_plotting.py"), run_name="__main__")
    out = tmp_path / "reports" / "paper_figures"
    stems = [stem for stem, _ in PAPER_FIGURES.values()]
    assert sorted(p.name for p in out.iterdir()) == sorted(
        ["aggregated_metrics_mean_std.csv"] + [f"{s}.{ext}" for s in stems for ext in ("png", "pdf")])
    assert len(pd.read_csv(out / "aggregated_metrics_mean_std.csv")) == 6
    assert "All figures generated" in capsys.readouterr().out
    assert plt.get_fignums() == []
