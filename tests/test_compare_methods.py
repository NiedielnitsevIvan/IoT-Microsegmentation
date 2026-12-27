"""
Functional tests for compare_methods: the candidate/pruning helpers, the fast
reachability metrics (checked against MetricsAnalyzer and networkx), the
per-topology experiment, the resumable grid runner, aggregate/validate and
the CLI. Grid tests run on a tiny small-scale grid redirected to tmp_path.

Run: python -m pytest tests/test_compare_methods.py
"""

import json
import os
import random
import shutil
import subprocess
import sys
import tempfile

import networkx as nx
import numpy as np
import pandas as pd
import pytest

import compare_methods as cm
from cluster_selection import eigengap_select_k, spectral_labels
from metrics import MetricsAnalyzer
from policy_synthesizer import PolicySynthesizer
from run_experiment import SCALES

needs_leiden = pytest.mark.skipif(not cm.HAVE_LEIDEN, reason="igraph/leidenalg not installed")

COLUMNS = ["scale", "seed", "noise", "variant", "n_clusters", "k_true", "cluster_time_s",
           "E_total", "N_devices", "LMI_full", "wLMI_full", "E_policy", "ASR", "wASR",
           "LMI_policy", "wLMI_policy", "LMI_reduction", "wLMI_reduction", "FB", "FBR", "PCR",
           "ARI", "NMI", "ARI_core", "gt_cut_rate", "GT7", "FBR_gt7", "cut_gt7",
           "wLMI_reduction_bidir", "bidir_ceiling"]
GRID_SEEDS, GRID_NOISES = [100, 200], [0.0, 1.0]
GRID_KEYS = {("small", s, n) for s in GRID_SEEDS for n in GRID_NOISES}


def node(nid, role, zone=1):
    return {"id": nid, "role": role, "zone": zone}


def edge(src, dst, proto="MQTT", port=1883, **extra):
    return {"src": src, "dst": dst, "proto": proto, "port": port, **extra}


def pairs(edges):
    return [(e["src"], e["dst"]) for e in edges]


def topo_file(data, scale, seed, noise):
    return data / str(seed) / scale / ("topology_" + f"{noise:.2f}".replace(".", "_") + ".json")


def place(make_topology, data, scale, seed, noise):
    topo, path = make_topology(scale, seed, noise)
    dst = topo_file(data, scale, seed, noise)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(path, dst)
    return topo, dst


def metric_inputs(topo):
    """What process_topology derives from a topology before scoring policies."""
    node_index = {n["id"]: i for i, n in enumerate(topo["nodes"])}
    crit = np.array([cm.DeviceFactory.create(role=n["role"], node_id=n["id"]).criticality
                     for n in topo["nodes"]])
    topo_set = {cm.edge_key(e) for e in topo["edges"]}
    gt_set = {cm.edge_key(e) for e in topo["edges"] if e.get("extra", 0) != 1}
    lmi, wlmi = cm.lmi_pair(len(node_index), {(node_index[s], node_index[d])
                                              for s, d, _, _ in topo_set}, crit)
    full = {"w_total": sum(crit[node_index[d]] for _, d, _, _ in topo_set),
            "lmi_full": lmi, "wlmi_full": wlmi}
    return node_index, crit, topo_set, gt_set, full


def analyzer_metrics(tmp_path, topo_path, edges):
    policy = tmp_path / "policy.csv"
    pd.DataFrame(edges).to_csv(policy, index=False)
    return MetricsAnalyzer(str(topo_path), str(policy)).compute_all_metrics()


@pytest.fixture
def grid(tmp_path, monkeypatch, make_topology):
    """Small-scale grid of 2 seeds x 2 noise levels; returns the output dir."""
    data, out = tmp_path / "data", tmp_path / "out"
    for seed in GRID_SEEDS:
        for noise in GRID_NOISES:
            place(make_topology, data, "small", seed, noise)
    for name, value in {"DATA": data, "OUT_DIR": out, "RESULTS": out / "results.csv",
                        "SPECTRA": out / "spectra.csv", "AGGREGATED": out / "aggregated.csv",
                        "EXP_SCALES": {"small": SCALES["small"]}, "SEEDS": GRID_SEEDS,
                        "NOISE_SCALES": GRID_NOISES}.items():
        monkeypatch.setattr(cm, name, value)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    return out


def keys_of(df):
    return {(r.scale, int(r.seed), float(r.noise)) for r in df.itertuples()}


# ---------------------------------------------------------------- helpers

def test_edge_key_normalises_port_and_proto():
    assert cm.edge_key(edge("a", "b", "HTTP", "80")) == ("a", "b", "HTTP", 80)
    assert cm.edge_key(edge("a", "b", "HTTP", 80.0)) == ("a", "b", "HTTP", 80)
    assert cm.edge_key(edge("a", "b", port=None)) == ("a", "b", "MQTT", 0)
    assert cm.edge_key({"src": "a", "dst": "b"}) == ("a", "b", None, 0)


def test_candidates_keep_intra_cluster_and_whitelisted_edges():
    topo = {"nodes": [node("S1", "sensor"), node("H1", "hub"), node("S3", "sensor", 2),
                      node("H2", "hub", 2), node("G1", "gateway", 0)],
            "edges": [edge("S1", "H1"), edge("S1", "H1"), edge("S1", "H1", "HTTP", 80),
                      edge("S3", "H1"), edge("H2", "G1"), edge("G1", "S3", "HTTP", 80),
                      {"src": "S3", "dst": "H2"}]}
    labels = {"S1": 0, "H1": 0, "S3": 1, "H2": 1, "G1": 1}
    assert cm.candidates_from_labels(topo, labels) == [
        {"src": "S1", "dst": "H1", "proto": "MQTT", "port": 1883, "required": 1},
        {"src": "S1", "dst": "H1", "proto": "HTTP", "port": 80, "required": 1},
        {"src": "H2", "dst": "G1", "proto": "MQTT", "port": 1883, "required": 1},
        {"src": "G1", "dst": "S3", "proto": "HTTP", "port": 80, "required": 1},
        {"src": "S3", "dst": "H2", "proto": None, "port": 0, "required": 1},
    ]
    # the gateway in another cluster than both ends still whitelists the edge
    assert ("H2", "G1") in pairs(cm.candidates_from_labels(topo, {**labels, "G1": 7}))
    assert ("G1", "S3") in pairs(cm.candidates_from_labels(topo, {**labels, "G1": 7}))
    # the cloud is whitelisted too (generated topologies only link it to the gateway)
    topo["nodes"].append(node("CL1", "cloud", 0))
    topo["edges"] = [edge("S1", "CL1"), edge("CL1", "S3")]
    assert pairs(cm.candidates_from_labels(topo, {**labels, "CL1": 7})) == [("S1", "CL1"), ("CL1", "S3")]


def test_candidates_without_labels_keep_every_distinct_edge():
    topo = {"nodes": [node("S1", "sensor"), node("S2", "sensor", 2)],
            "edges": [edge("S1", "S2"), edge("S1", "S2", port="1883"), edge("S2", "S1")]}
    assert pairs(cm.candidates_from_labels(topo, None)) == [("S1", "S2"), ("S2", "S1")]


def test_candidates_and_pruning_reproduce_policy_synthesizer(tmp_path, make_topology):
    # medium/200/1.0 has 2 linked components < k=4, so its spectral labels are stable
    topo, _ = make_topology("medium", 200, 1.0)
    ps = PolicySynthesizer(str(tmp_path / "policy.csv"), topo_json=topo, seed=200,
                           noise_scale=1.0, n_clusters=4)
    candidates = cm.candidates_from_labels(topo, spectral_labels(topo, 200, 4))
    assert candidates == ps.generate_spectral_candidates()
    policy = cm.prune_chain(ps, candidates)
    assert 0 < len(policy) < len(candidates)
    assert policy == ps.synthesize()


def test_prune_chain_applies_all_four_rules():
    topo = {"nodes": [node("S1", "sensor"), node("S2", "sensor"), node("A1", "actuator"),
                      node("H1", "hub"), node("H2", "hub"), node("K1", "controller"),
                      node("G1", "gateway"), node("CL1", "cloud", 0)], "edges": []}
    ps = PolicySynthesizer("unused.csv", topo_json=topo, seed=0, noise_scale=0.0, n_clusters=2)
    candidates = [edge(u, v) for u, v in [
        ("S1", "S2"),   # horizontal sensor peer
        ("H1", "CL1"),  # level-2 device straight to the cloud
        ("S1", "H1"), ("H1", "G1"),
        ("S1", "G1"),   # shortcut over S1 -> H1 -> G1
        ("G1", "CL1"),
        ("G1", "S1"),   # command to a read-only sensor
        ("K1", "A1"), ("H1", "H2"),
    ]]
    assert pairs(cm.prune_chain(ps, candidates)) == [
        ("S1", "H1"), ("H1", "G1"), ("G1", "CL1"), ("K1", "A1"), ("H1", "H2")]


def test_community_labels_number_communities_in_order():
    assert cm.community_labels([{"a", "b"}, {"c"}, {"d", "e"}]) == {
        "a": 0, "b": 0, "c": 1, "d": 2, "e": 2}
    assert cm.community_labels([]) == {}


def test_undirected_graph_keeps_isolated_nodes_and_merges_directions():
    topo = {"nodes": [node(x, "sensor") for x in ("a", "b", "c", "z")],
            "edges": [edge("a", "b"), edge("b", "a"), edge("a", "b", "HTTP", 80), edge("b", "c")]}
    g = cm.undirected_graph(topo)
    assert not g.is_directed()
    assert set(g.nodes) == {"a", "b", "c", "z"}
    assert {frozenset(e) for e in g.edges} == {frozenset("ab"), frozenset("bc")}


def partition(labels):
    groups = {}
    for n, c in labels.items():
        groups.setdefault(c, set()).add(n)
    return {frozenset(g) for g in groups.values()}


@needs_leiden
def test_leiden_finds_bridged_triangles_and_isolated_singleton():
    # the self-loop on pendant x would pull it out of {a, b, c} if it reached igraph
    names = "a b c d e f x z".split()
    links = [("a", "b"), ("b", "c"), ("c", "a"), ("d", "e"), ("e", "f"), ("f", "d"),
             ("c", "d"), ("c", "x"), ("x", "x"), ("b", "a")]
    topo = {"nodes": [node(x, "sensor") for x in names],
            "edges": [edge(u, v) for u, v in links]}
    labels = cm.leiden_labels(topo, seed=1)
    assert set(labels) == set(names) and all(type(v) is int for v in labels.values())
    assert partition(labels) == {frozenset("abcx"), frozenset("def"), frozenset("z")}
    assert labels == cm.leiden_labels(topo, seed=1)


@needs_leiden
def test_leiden_counts_reciprocal_links_once_like_louvain():
    # x has 3 links into block a and 2 into block b: counting b's links in both
    # directions would pull x over to b
    blocks = [[f"{p}{i}" for i in range(5)] for p in "ab"]
    links = [(u, v) for b in blocks for i, u in enumerate(b) for v in b[i + 1:]]
    links += [("x", "a0"), ("x", "a1"), ("x", "a2"), ("x", "b0"), ("x", "b1"), ("b0", "x"), ("b1", "x")]
    topo = {"nodes": [node(n, "sensor") for n in blocks[0] + blocks[1] + ["x"]],
            "edges": [edge(u, v) for u, v in links]}
    want = {frozenset(blocks[0] + ["x"]), frozenset(blocks[1])}
    louvain = nx.community.louvain_communities(cm.undirected_graph(topo), seed=0)
    assert partition(cm.community_labels(louvain)) == want
    for seed in (0, 1):
        assert partition(cm.leiden_labels(topo, seed)) == want


@needs_leiden
def test_leiden_on_generated_topology_isolates_unlinked_devices(make_topology):
    topo, _ = make_topology("small", 100, 0.0)
    labels = cm.leiden_labels(topo, 100)
    g = cm.undirected_graph(topo)
    isolated = [n for n in g if g.degree(n) == 0]
    assert len(isolated) == 2 and set(labels) == set(g)
    for n in isolated:
        assert [m for m, c in labels.items() if c == labels[n]] == [n]
    # the seed reaches leidenalg: here it only picks the community numbering
    runs = [cm.leiden_labels(topo, s) for s in range(6)]
    assert runs == [cm.leiden_labels(topo, s) for s in range(6)]
    assert len({tuple(sorted(r.items())) for r in runs}) > 1
    assert {frozenset(partition(r)) for r in runs} == {frozenset(partition(labels))}


# ---------------------------------------------------------------- metrics

def test_reach_closure_matches_networkx_descendants():
    rng = random.Random(7)
    for _ in range(60):
        n = rng.randint(1, 12)
        links = {(rng.randrange(n), rng.randrange(n)) for _ in range(rng.randint(0, 2 * n))}
        g = nx.DiGraph()
        g.add_nodes_from(range(n))
        g.add_edges_from(links)
        want = np.zeros((n, n), dtype=bool)
        for i in range(n):
            want[i, list(nx.descendants(g, i))] = True
        assert (cm.reach_closure(n, links) == want).all()


def test_reach_closure_follows_long_chains_and_drops_cycles_to_self():
    chain = cm.reach_closure(6, {(i, i + 1) for i in range(5)})
    assert chain.sum() == 15 and chain[0, 5] and not chain[5, 0]
    ring = cm.reach_closure(3, {(0, 1), (1, 2), (2, 0), (1, 1)})
    assert (ring == ~np.eye(3, dtype=bool)).all()


def test_reach_closure_with_256_parallel_paths():
    # 256 two-step paths between one pair: a uint8 product would wrap around to 0
    middle = range(1, 257)
    reach = cm.reach_closure(258, {(0, m) for m in middle} | {(m, 257) for m in middle})
    assert reach[0, 257]


def closure_with_integer_product(n, links):
    """Reference closure: the same repeated squaring with an exact int64 product."""
    reach = np.zeros((n, n), dtype=bool)
    for u, v in links:
        reach[u, v] = True
    while True:
        step = reach | ((reach.astype(np.int64) @ reach.astype(np.int64)) > 0)
        if (step == reach).all():
            break
        reach = step
    np.fill_diagonal(reach, False)
    return reach


def test_reach_closure_float_product_is_exact(make_topology):
    rng = random.Random(11)
    cases = [(n, {(rng.randrange(n), rng.randrange(n)) for _ in range(rng.randint(0, 6 * n))})
             for n in (1, 2, 17, 60, 150) for _ in range(4)]
    # a dense layered graph: every pair of the outer layers is joined by 300 two-step paths
    layers = [range(0, 40), range(40, 340), range(340, 380)]
    cases.append((380, {(a, b) for x, y in zip(layers, layers[1:]) for a in x for b in y}))
    topo, _ = make_topology("medium", 100, 3.0)
    index = {n["id"]: i for i, n in enumerate(topo["nodes"])}
    links = {(index[e["src"]], index[e["dst"]]) for e in topo["edges"]}
    cases += [(len(index), links), (len(index), links | {(b, a) for a, b in links})]
    for n, links in cases:
        got = cm.reach_closure(n, links)
        assert got.dtype == bool and (got == closure_with_integer_product(n, links)).all()
    with pytest.raises(ValueError, match="exact only below"):
        cm.reach_closure(2 ** 24, set())


def test_lmi_pair_hand_computed():
    # S1 -> H1 -> G1 -> CL1 plus the shortcut S1 -> G1; criticalities as in iot_models
    crit = np.array([0.4, 0.7, 0.95, 0.9])
    lmi, wlmi = cm.lmi_pair(4, {(0, 1), (1, 2), (2, 3), (0, 2)}, crit)
    assert lmi == pytest.approx(6 / 12)
    assert wlmi == pytest.approx((2.55 / 2.55 + 1.85 / 2.25 + 0.9 / 2.0 + 0) / 4)
    assert cm.lmi_pair(4, set(), crit) == (0.0, 0.0)


def hand_topology():
    return {"nodes": [node("S1", "sensor"), node("H1", "hub"), node("G1", "gateway"),
                      node("CL1", "cloud", 0)],
            "edges": [edge("S1", "H1"), edge("H1", "G1"), edge("G1", "CL1", "HTTPS", 443),
                      edge("S1", "G1", extra=1)]}


def test_compute_metrics_hand_computed():
    node_index, crit, topo_set, gt_set, full = metric_inputs(hand_topology())
    assert full["w_total"] == pytest.approx(3.5) and full["lmi_full"] == pytest.approx(0.5)
    policy = [edge("S1", "H1"), edge("H1", "G1"), edge("S1", "H1", port="1883")]
    m = cm.compute_metrics(policy, node_index, crit, topo_set, gt_set, full)
    wlmi = (1.65 / 2.55 + 0.95 / 2.25) / 4
    assert m == pytest.approx({
        "E_policy": 2, "ASR": 0.5, "wASR": 1 - 1.65 / 3.5, "LMI_policy": 0.25,
        "wLMI_policy": wlmi, "LMI_reduction": 0.5, "wLMI_reduction": 1 - wlmi / full["wlmi_full"],
        "FB": 1, "FBR": 1 / 3, "PCR": 0.5})


def test_compute_metrics_degenerate_denominators():
    node_index, crit, topo_set, _, _ = metric_inputs(hand_topology())
    zero = {"w_total": 0, "lmi_full": 0.0, "wlmi_full": 0.0}
    m = cm.compute_metrics([edge("S1", "H1")], node_index, crit, topo_set, set(), zero)
    assert (m["wASR"], m["LMI_reduction"], m["wLMI_reduction"], m["FB"], m["FBR"]) == (0.0, 0.0, 0.0, 0, 0.0)


def test_compute_metrics_matches_metrics_analyzer(tmp_path, make_topology):
    rng = random.Random(3)
    checked = ["E_policy", "ASR", "wASR", "LMI_policy", "wLMI_policy", "LMI_reduction",
               "wLMI_reduction", "FB", "FBR", "PCR"]
    for seed, noise in [(100, 0.0), (100, 1.0), (200, 5.0), (300, 3.0)]:
        topo, path = make_topology("small", seed, noise)
        node_index, crit, topo_set, gt_set, full = metric_inputs(topo)
        everything = cm.candidates_from_labels(topo, None)
        for policy in (everything, rng.sample(everything, len(everything) // 2), everything[:1]):
            ref = analyzer_metrics(tmp_path, path, policy)
            m = cm.compute_metrics(policy, node_index, crit, topo_set, gt_set, full)
            assert full["lmi_full"] == pytest.approx(ref["LMI_full"], abs=1e-4)
            assert full["wlmi_full"] == pytest.approx(ref["wLMI_full"], abs=1e-4)
            for c in checked:
                assert m[c] == pytest.approx(ref[c], abs=1e-4), (seed, noise, c)


def alignment_topology():
    return {"nodes": [node("S1", "sensor", 1), node("S2", "sensor", 1), node("S3", "sensor", 2),
                      node("S4", "sensor", 2), node("G1", "gateway", None)], "edges": []}


GT = {("S1", "S2", "MQTT", 1883), ("S2", "S3", "MQTT", 1883), ("S3", "G1", "MQTT", 1883),
      ("S4", "S3", "MQTT", 1883)}


def zone_part(a):
    """alignment() minus ARI_core, which is NaN unless core labels are passed."""
    assert list(a) == ["ARI", "NMI", "ARI_core", "gt_cut_rate"] and np.isnan(a["ARI_core"])
    return {k: v for k, v in a.items() if k != "ARI_core"}


def test_alignment_perfect_and_permuted_partitions():
    topo = alignment_topology()
    for labels in ({"S1": 0, "S2": 0, "S3": 1, "S4": 1, "G1": 5},
                   {"S1": 9, "S2": 9, "S3": 3, "S4": 3, "G1": 9}):
        assert zone_part(cm.alignment(topo, labels, GT)) == {"ARI": 1.0, "NMI": 1.0, "gt_cut_rate": 0.25}
    one_cluster = dict.fromkeys(["S1", "S2", "S3", "S4", "G1"], 0)
    assert zone_part(cm.alignment(topo, one_cluster, GT)) == {"ARI": 0.0, "NMI": 0.0, "gt_cut_rate": 0.0}


def test_alignment_core_agreement_uses_the_core_components():
    topo = alignment_topology()
    gt = {("S1", "S2", "MQTT", 1883), ("S4", "S3", "MQTT", 1883)}
    core = cm.core_component_labels(topo, gt)  # {S1, S2}, {S3, S4} and the singleton G1
    assert set(core) == {"S1", "S2", "S3", "S4", "G1"} and len(set(core.values())) == 3
    assert core["S1"] == core["S2"] and core["S3"] == core["S4"] and core["S2"] != core["S3"]
    split = {"S1": 0, "S2": 0, "S3": 1, "S4": 1, "G1": 2}
    assert cm.alignment(topo, split, gt, core)["ARI_core"] == 1.0
    assert cm.alignment(topo, dict.fromkeys(split, 0), gt, core)["ARI_core"] == 0.0
    # zones put S1, S2 / S3, S4 together as well, but leave G1 unzoned
    assert cm.alignment(topo, split, gt, core)["ARI"] == 1.0
    assert np.isnan(cm.alignment(topo, None, gt, core)["ARI_core"])


def test_gt7_adds_only_the_two_catalogue_patterns_emitted_as_noise():
    topo = {"nodes": [node("S1", "sensor"), node("H1", "hub"), node("K1", "controller"),
                      node("G1", "gateway"), node("CL1", "cloud")],
            "edges": [edge("S1", "H1"), edge("H1", "G1"),
                      edge("S1", "G1", extra=1),                           # sensor -> gateway, MQTT/1883
                      edge("K1", "CL1", "HTTPS", 443, extra=1),            # controller -> cloud
                      edge("S1", "G1", "HTTP", 80, extra=1),               # same roles, other protocol
                      edge("K1", "G1", "HTTPS", 443, extra=1)]}            # other role pair
    gt = {cm.edge_key(e) for e in topo["edges"] if e.get("extra", 0) != 1}
    assert cm.gt7_set(topo, gt) == gt | {("S1", "G1", "MQTT", 1883), ("K1", "CL1", "HTTPS", 443)}
    assert cm.gt7_set(topo, set()) == {("S1", "G1", "MQTT", 1883), ("K1", "CL1", "HTTPS", 443)}


def test_alignment_unlabelled_nodes_rounding_and_empty_ground_truth():
    topo = alignment_topology()
    labels = {"S1": 0, "S2": 0, "S3": 1, "G1": 1}  # S4 missing -> its own cluster -1
    a = cm.alignment(topo, labels, GT - {("S4", "S3", "MQTT", 1883)})
    assert a["ARI"] == 0.5714 and 0 < a["NMI"] < 1 and a["gt_cut_rate"] == 0.3333
    assert cm.alignment(topo, labels, set())["gt_cut_rate"] == 0.0
    none = cm.alignment(topo, None, GT)
    assert np.isnan(none["ARI"]) and np.isnan(none["NMI"]) and none["gt_cut_rate"] == 0.0
    assert np.isnan(none["ARI_core"])


# ---------------------------------------------------------------- experiment

def test_expected_variants_follow_leiden_availability(monkeypatch):
    base = {"hybrid", "hybrid_eigengap", "spectral_only", "pruning_only", "louvain", "greedy"}
    monkeypatch.setattr(cm, "HAVE_LEIDEN", False)
    assert cm.expected_variants() == base
    monkeypatch.setattr(cm, "HAVE_LEIDEN", True)
    assert cm.expected_variants() == base | {"leiden"}


def test_process_topology_rows(grid):
    topo = json.loads(topo_file(cm.DATA, "small", 100, 1.0).read_text())
    rows, spectrum = cm.process_topology("small", 100, 1.0)
    by = {r["variant"]: r for r in rows}
    assert set(by) == cm.expected_variants() and len(rows) == len(by)
    assert all(list(r) == COLUMNS for r in rows)
    g = cm.undirected_graph(topo)
    for r in rows:
        assert (r["scale"], r["seed"], r["noise"], r["k_true"]) == ("small", 100, 1.0, 2)
        assert (r["E_total"], r["N_devices"]) == (len(topo["edges"]), len(topo["nodes"]))
        assert r["ASR"] == pytest.approx(1 - r["PCR"], abs=2e-4)
        assert 0 <= r["FBR"] <= 1 and 0 <= r["wLMI_reduction"] <= 1 and r["E_policy"] <= r["E_total"]
        assert all(r[c] == round(r[c], 4) for c in ("wASR", "FBR", "PCR", "LMI_full", "cluster_time_s"))
    assert by["hybrid"]["n_clusters"] == by["spectral_only"]["n_clusters"] == 2
    assert by["hybrid_eigengap"]["n_clusters"] == spectrum["k_auto"]
    # community counts are reported net of the isolated devices (singleton communities)
    n_isolated = sum(1 for v in g.nodes if g.degree(v) == 0)
    assert n_isolated > 0
    louvain = cm.community_labels(nx.community.louvain_communities(g, seed=100))
    assert by["louvain"]["n_clusters"] == len(set(louvain.values())) - n_isolated
    # scored against the ground-truth edges only: on all edges the cut rate is 0.0909
    gt = {cm.edge_key(e) for e in topo["edges"] if e.get("extra", 0) != 1}
    core = cm.core_component_labels(topo, gt)
    assert {c: by["louvain"][c] for c in ("ARI", "NMI", "ARI_core", "gt_cut_rate")} == cm.alignment(topo, louvain, gt, core)
    assert by["louvain"]["gt_cut_rate"] == 0.08
    assert by["greedy"]["n_clusters"] == len(nx.community.greedy_modularity_communities(g)) - n_isolated
    if cm.HAVE_LEIDEN:
        assert by["leiden"]["n_clusters"] == len(set(cm.leiden_labels(topo, 100).values())) - n_isolated
    po = by["pruning_only"]
    assert (po["n_clusters"], po["cluster_time_s"], po["gt_cut_rate"], po["cut_gt7"]) == (0, 0.0, 0.0, 0.0)
    assert np.isnan(po["ARI"]) and np.isnan(po["NMI"]) and np.isnan(po["ARI_core"])
    # seven-pattern ground truth and the symmetrized threat model
    gt7 = cm.gt7_set(topo, gt)
    assert len({r["bidir_ceiling"] for r in rows}) == 1 and 0 < rows[0]["bidir_ceiling"] < 1
    for r in rows:
        assert r["GT7"] == len(gt7) > len(gt)
        assert 0 <= r["cut_gt7"] <= r["FBR_gt7"] <= 1 and r["wLMI_reduction_bidir"] <= 1
        # the two extra patterns touch the exempt backbone, so only pruning can remove them
        if r["variant"] == "spectral_only":
            assert r["FBR_gt7"] == r["cut_gt7"]
    assert po["FBR"] == 0.0 and po["FBR_gt7"] > 0
    assert by["spectral_only"]["E_policy"] >= by["hybrid"]["E_policy"]
    ps = PolicySynthesizer("unused.csv", topo_json=topo, seed=100, noise_scale=1.0)
    assert po["E_policy"] == len(cm.prune_chain(ps, cm.candidates_from_labels(topo, None)))


def test_process_topology_hybrid_row_is_the_paper_pipeline(tmp_path, monkeypatch, make_topology):
    topo, path = place(make_topology, tmp_path / "data", "medium", 200, 1.0)
    monkeypatch.setattr(cm, "DATA", tmp_path / "data")
    rows, _ = cm.process_topology("medium", 200, 1.0, only_variants={"hybrid"})
    [row] = rows
    policy = PolicySynthesizer(str(tmp_path / "paper.csv"), topo_json=topo, seed=200,
                               noise_scale=1.0, n_clusters=4).synthesize()
    ref = analyzer_metrics(tmp_path, path, policy)
    for c in ("E_total", "N_devices", "E_policy", "ASR", "wASR", "LMI_full", "wLMI_full",
              "LMI_policy", "wLMI_policy", "LMI_reduction", "wLMI_reduction", "FB", "FBR", "PCR"):
        assert row[c] == pytest.approx(ref[c], abs=1e-4), c
    gt = {cm.edge_key(e) for e in topo["edges"] if e.get("extra", 0) != 1}
    assert (row["n_clusters"], row["k_true"]) == (4, 4)
    labels = spectral_labels(topo, 200, 4)
    assert {c: row[c] for c in ("ARI", "NMI", "gt_cut_rate")} == zone_part(cm.alignment(topo, labels, gt))


def two_zone_topology():
    """Two 4-hub cliques (zones 1, 2) joined by a real link A1 -> B1 and a noise
    link A2 -> B2. Hub-to-hub links survive every pruning rule."""
    blocks = {p: [f"{p}{i}" for i in range(1, 5)] for p in "AB"}
    nodes = [node(n, "hub", zone) for zone, p in enumerate("AB", 1) for n in blocks[p]]
    edges = [edge(u, v) for p in "AB" for i, u in enumerate(blocks[p]) for v in blocks[p][i + 1:]]
    return {"nodes": nodes, "edges": edges + [edge("A1", "B1"), edge("A2", "B2", extra=1)]}


def test_process_topology_on_two_hand_built_zones(tmp_path, monkeypatch):
    path = topo_file(tmp_path, "small", 100, 0.0)
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(two_zone_topology()))
    monkeypatch.setattr(cm, "DATA", tmp_path)
    rows, spectrum = cm.process_topology("small", 100, 0.0)
    assert {r["variant"] for r in rows} == cm.expected_variants()
    assert (spectrum["k_auto"], spectrum["k_max"], spectrum["n_devices"]) == (2, 3, 8)
    assert cm.spectrum_row_only("small", 100, 0.0) == pytest.approx(spectrum, nan_ok=True)
    # A1 reaches A2-A4 and B1-B4, A2 reaches A3, A4, B2-B4, A3 reaches A4, same inside B
    lmi_full = (7 + 5 + 1 + 3 + 2 + 1) / 56
    for r in rows:
        assert (r["E_total"], r["N_devices"], r["LMI_full"]) == (14, 8, round(lmi_full, 4))
        if r["variant"] == "pruning_only":
            assert (r["n_clusters"], r["E_policy"], r["FB"], r["LMI_reduction"]) == (0, 14, 0, 0.0)
        else:  # every clustering finds the two zones and drops both bridges
            assert (r["n_clusters"], r["ARI"], r["NMI"], r["gt_cut_rate"]) == (2, 1.0, 1.0, round(1 / 13, 4))
            assert (r["E_policy"], r["FB"], r["FBR"]) == (12, 1, round(1 / 13, 4))
            assert (r["PCR"], r["LMI_policy"]) == (round(12 / 14, 4), round(12 / 56, 4))


def without_time(rows):
    return {r["variant"]: {k: v for k, v in r.items() if k != "cluster_time_s"} for r in rows}


def test_process_topology_only_variants_subset(grid):
    rows, spectrum = cm.process_topology("small", 200, 1.0)
    full = without_time(rows)
    for subset in ({"louvain"}, {"spectral_only"}, {"hybrid_eigengap", "pruning_only"}, {"greedy"}):
        sub_rows, sub_spectrum = cm.process_topology("small", 200, 1.0, only_variants=subset)
        assert set(without_time(sub_rows)) == subset
        assert all(without_time(sub_rows)[v] == pytest.approx(full[v], nan_ok=True) for v in subset)
        assert sub_spectrum == spectrum


def test_process_topology_without_leidenalg(grid, monkeypatch):
    monkeypatch.setattr(cm, "HAVE_LEIDEN", False)
    rows, spectrum = cm.process_topology("small", 100, 0.0)
    assert {r["variant"] for r in rows} == set(cm.BASE_VARIANTS)
    rows, spectrum_again = cm.process_topology("small", 100, 0.0, only_variants={"leiden"})
    assert rows == [] and spectrum_again == spectrum


def test_spectrum_row(grid):
    _, spectrum = cm.process_topology("small", 100, 0.0)
    assert cm.spectrum_row_only("small", 100, 0.0) == spectrum
    lams = [spectrum[f"lam{i}"] for i in range(1, cm.N_SPECTRUM_STORED + 1)]
    assert list(spectrum)[:8] == ["scale", "seed", "noise", "n_devices", "k_true", "k_auto", "k_max", "gap"]
    assert len(spectrum) == 8 + cm.N_SPECTRUM_STORED
    assert (spectrum["n_devices"], spectrum["k_true"]) == (31, 2)
    assert lams == sorted(lams) and lams[0] == pytest.approx(0, abs=1e-6)
    k = spectrum["k_auto"]
    assert 2 <= k <= spectrum["k_max"]
    assert spectrum["gap"] == pytest.approx(lams[k] - lams[k - 1], abs=1e-4)
    # the eigengap heuristic with its default search range, stored rounded
    topo = json.loads(topo_file(cm.DATA, "small", 100, 0.0).read_text())
    k_auto, info = eigengap_select_k(topo, n_spectrum=cm.N_SPECTRUM_STORED)
    assert (k, spectrum["k_max"], spectrum["gap"]) == (k_auto, info["k_max"], round(info["gap"], 4))
    assert lams == [round(v, 6) for v in info["spectrum"]]


# ---------------------------------------------------------------- grid runner

def test_run_computes_every_topology_and_variant(grid, monkeypatch, capsys):
    monkeypatch.setattr(cm, "EXP_SCALES", {"small": SCALES["small"], "medium": SCALES["medium"]})
    cm.run(["small"])  # medium has no data: it must not be touched
    results = pd.read_csv(grid / "results.csv")
    spectra = pd.read_csv(grid / "spectra.csv")
    assert list(results.columns) == COLUMNS
    assert len(results) == len(GRID_KEYS) * len(cm.expected_variants())
    assert results.groupby(["scale", "seed", "noise"])["variant"].apply(set).map(
        lambda v: v == cm.expected_variants()).all()
    assert keys_of(results) == keys_of(spectra) == GRID_KEYS and len(spectra) == len(GRID_KEYS)
    out = capsys.readouterr().out
    assert out.count(", full, ") == len(GRID_KEYS) and "[resume]" not in out


def test_run_resume_skips_finished_topologies(grid, capsys):
    cm.run([])
    before = {f: (grid / f).read_bytes() for f in ("results.csv", "spectra.csv")}
    capsys.readouterr()
    cm.run([])
    assert {f: (grid / f).read_bytes() for f in before} == before
    out = capsys.readouterr().out
    assert f"[resume] {len(GRID_KEYS)} topologies already in results.csv" in out
    assert "k_auto=" not in out


def test_run_recomputes_only_the_deleted_variant(grid, capsys):
    cm.run([])
    results = pd.read_csv(grid / "results.csv")
    gone = (results.seed == 200) & (results.noise == 0.0) & results.variant.isin(["louvain", "greedy"])
    results[~gone].to_csv(grid / "results.csv", index=False)
    capsys.readouterr()
    cm.run([])
    assert "small/200/0.0: k_auto=" in capsys.readouterr().out
    repaired = pd.read_csv(grid / "results.csv")
    assert len(repaired) == len(results)
    assert repaired.iloc[:len(results) - 2].equals(results[~gone].reset_index(drop=True))
    cols = [c for c in COLUMNS if c != "cluster_time_s"]
    pd.testing.assert_frame_equal(repaired.iloc[-2:][cols].sort_values("variant").reset_index(drop=True),
                                  results[gone][cols].sort_values("variant").reset_index(drop=True))


@needs_leiden
def test_run_adds_leiden_to_results_computed_without_it(grid, monkeypatch, capsys):
    monkeypatch.setattr(cm, "HAVE_LEIDEN", False)
    cm.run([])
    base = pd.read_csv(grid / "results.csv")
    spectra = (grid / "spectra.csv").read_bytes()
    assert "leiden" not in set(base.variant)
    assert "[leiden] skipped" in capsys.readouterr().out
    monkeypatch.setattr(cm, "HAVE_LEIDEN", True)
    cm.run([])
    assert capsys.readouterr().out.count("variants: leiden") == len(GRID_KEYS)
    results = pd.read_csv(grid / "results.csv")
    assert results.iloc[:len(base)].equals(base)
    added = results.iloc[len(base):]
    assert set(added.variant) == {"leiden"} and keys_of(added) == GRID_KEYS and len(added) == len(GRID_KEYS)
    assert (grid / "spectra.csv").read_bytes() == spectra


def test_run_rebuilds_unreadable_spectra(grid, capsys):
    cm.run([])
    good = pd.read_csv(grid / "spectra.csv")
    results = (grid / "results.csv").read_bytes()
    (grid / "spectra.csv").write_text("scale,seed,noise\nsmall,100,0.0\nsmall,100,1.0,7,8\n")
    capsys.readouterr()
    cm.run([])
    out = capsys.readouterr().out
    assert "spectra.csv unreadable" in out and out.count("spectrum only") == len(GRID_KEYS)
    rebuilt = pd.read_csv(grid / "spectra.csv")
    pd.testing.assert_frame_equal(rebuilt.sort_values(["seed", "noise"]).reset_index(drop=True),
                                  good.sort_values(["seed", "noise"]).reset_index(drop=True))
    assert (grid / "results.csv").read_bytes() == results


def test_run_restores_a_missing_spectrum_row(grid, capsys):
    cm.run([])
    spectra = pd.read_csv(grid / "spectra.csv")
    results = (grid / "results.csv").read_bytes()
    lost = (spectra.seed == 100) & (spectra.noise == 1.0)
    spectra[~lost].to_csv(grid / "spectra.csv", index=False)
    capsys.readouterr()
    cm.run([])
    assert "small/100/1.0: k_auto=" in capsys.readouterr().out
    restored = pd.read_csv(grid / "spectra.csv")
    pd.testing.assert_frame_equal(restored.iloc[[-1]].reset_index(drop=True),
                                  spectra[lost].reset_index(drop=True))
    assert (grid / "results.csv").read_bytes() == results


def test_aggregate_means_stds_and_scale_order(tmp_path, monkeypatch):
    rows = []
    for scale in ("large", "small", "medium"):
        for noise in (1.0, 0.0):
            for variant in ("pruning_only", "hybrid"):
                for seed, x in ((100, 0.2), (200, 0.4), (300, 0.9)):
                    rows.append({"scale": scale, "seed": seed, "noise": noise, "variant": variant,
                                 "n_clusters": seed // 100, "wASR": x, "wLMI_reduction": x / 2,
                                 "FBR": x / 4, "PCR": 1 - x, "gt_cut_rate": x / 10,
                                 "ARI": np.nan if variant == "pruning_only" else x,
                                 "NMI": np.nan if variant == "pruning_only" else 1 - x,
                                 "ARI_core": np.nan if variant == "pruning_only" else x / 2,
                                 "FBR_gt7": x / 5, "cut_gt7": x / 20,
                                 "wLMI_reduction_bidir": x / 3, "bidir_ceiling": 0.6})
    monkeypatch.setattr(cm, "RESULTS", tmp_path / "results.csv")
    monkeypatch.setattr(cm, "AGGREGATED", tmp_path / "aggregated.csv")
    pd.DataFrame(rows).to_csv(cm.RESULTS, index=False)
    cm.aggregate()
    agg = pd.read_csv(tmp_path / "aggregated.csv")
    assert list(agg.columns) == ["scale", "noise", "variant", "n_clusters", "wASR", "wASR_std",
                                 "wLMI_reduction", "wLMI_reduction_std", "FBR", "FBR_std",
                                 "PCR", "PCR_std", "ARI", "NMI", "ARI_core", "gt_cut_rate",
                                 "FBR_gt7", "cut_gt7", "wLMI_reduction_bidir", "bidir_ceiling"]
    assert list(zip(agg.scale, agg.noise, agg.variant))[:5] == [
        ("small", 0.0, "hybrid"), ("small", 0.0, "pruning_only"), ("small", 1.0, "hybrid"),
        ("small", 1.0, "pruning_only"), ("medium", 0.0, "hybrid")]
    assert list(agg.scale.drop_duplicates()) == ["small", "medium", "large"] and len(agg) == 12
    std = round(float(np.std([0.2, 0.4, 0.9], ddof=1)), 4)
    first = agg.iloc[0]
    assert (first.n_clusters, first.wASR, first.wASR_std) == (2.0, 0.5, std)
    assert (first.PCR, first.PCR_std, first.FBR, first.gt_cut_rate) == (0.5, std, 0.125, 0.05)
    assert (first.ARI, first.NMI, first.wLMI_reduction) == (0.5, 0.5, 0.25)
    assert (first.wLMI_reduction_std, first.FBR_std) == (round(std / 2, 4), round(std / 4, 4))
    assert (first.ARI_core, first.FBR_gt7, first.cut_gt7) == (0.25, 0.1, 0.025)
    assert (first.wLMI_reduction_bidir, first.bidir_ceiling) == (round(0.5 / 3, 4), 0.6)
    assert agg[agg.variant == "pruning_only"][["ARI", "NMI", "ARI_core"]].isna().all().all()


# ---------------------------------------------------------------- schema extensions

def test_append_rows_migrates_an_older_file_in_place(tmp_path, capsys):
    path = tmp_path / "results.csv"
    cm.append_rows(path, [{"a": 1, "b": 2}])
    assert path.read_text() == "a,b\n1,2\n" and capsys.readouterr().out == ""
    cm.append_rows(path, [{"b": 4, "a": 3}])             # other key order: aligned to the header
    assert path.read_text() == "a,b\n1,2\n3,4\n"
    cm.append_rows(path, [{"a": 5, "c": 7, "b": 6}])     # a new column lands after the old ones
    assert "[schema] results.csv: added column(s) c" in capsys.readouterr().out
    df = pd.read_csv(path)
    assert list(df.columns) == ["a", "b", "c"] and df.a.tolist() == [1, 3, 5] and df.b.tolist() == [2, 4, 6]
    assert df.c.isna().tolist() == [True, True, False] and df.c[2] == 7
    cm.append_rows(path, [{"a": 8, "b": 9}])             # an older-style row leaves the new column empty
    assert pd.read_csv(path).c.isna().tolist() == [True, True, False, True]
    assert capsys.readouterr().out == ""


def test_backfill_propagates_the_ceiling_within_a_topology(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cm, "RESULTS", tmp_path / "results.csv")
    cm.backfill_topology_constants()                      # no file: nothing to do
    rows = [{"scale": "small", "seed": 100, "noise": 1.0, "variant": v, "bidir_ceiling": c}
            for v, c in (("hybrid", np.nan), ("louvain", 0.42), ("greedy", np.nan))]
    rows += [{"scale": "small", "seed": 200, "noise": 1.0, "variant": "hybrid", "bidir_ceiling": np.nan}]
    pd.DataFrame(rows).to_csv(cm.RESULTS, index=False)
    cm.backfill_topology_constants()
    df = pd.read_csv(cm.RESULTS)
    assert df[df.seed == 100].bidir_ceiling.tolist() == [0.42, 0.42, 0.42]
    assert df[df.seed == 200].bidir_ceiling.isna().all()   # never revisited: stays empty
    assert "(1 rows still empty - topologies not revisited)" in capsys.readouterr().out
    before = cm.RESULTS.read_bytes()
    df.fillna(0.5).to_csv(cm.RESULTS, index=False)
    complete = cm.RESULTS.read_bytes()
    cm.backfill_topology_constants()                      # nothing empty: the file is left alone
    assert cm.RESULTS.read_bytes() == complete != before and capsys.readouterr().out == ""


def test_run_refuses_results_of_the_older_schema(grid, capsys):
    cm.run([])
    results = pd.read_csv(grid / "results.csv")
    results.drop(columns=["FBR_gt7", "ARI_core"]).to_csv(grid / "results.csv", index=False)
    old = (grid / "results.csv").read_bytes()
    capsys.readouterr()
    with pytest.raises(SystemExit) as stop:
        cm.run([])
    assert stop.value.code == 1
    out = capsys.readouterr().out
    assert "schema-v1 file (missing ['ARI_core', 'FBR_gt7'])" in out and "diff_runs.py" in out
    assert (grid / "results.csv").read_bytes() == old


# ---------------------------------------------------------------- validate

def test_validate_confirms_every_fast_metric(grid, capsys):
    cm.run([])
    n_rows = len(pd.read_csv(grid / "results.csv"))
    capsys.readouterr()
    cm.validate(1000)
    lines = capsys.readouterr().out.splitlines()
    assert sum(line.endswith(" OK") for line in lines[:-1]) == 6 * n_rows == len(lines) - 1
    assert lines[-1] == "[validate] ALL OK"


def test_validate_reports_tampered_rows(grid, capsys):
    cm.run([])
    results = pd.read_csv(grid / "results.csv")
    results.loc[results.variant == "hybrid_eigengap", "FBR"] += 0.01
    results.to_csv(grid / "results.csv", index=False)
    capsys.readouterr()
    cm.validate(1000)
    out = capsys.readouterr().out
    assert out.count("FBR: fast=") == len(results) and out.count("MISMATCH\n") == len(GRID_KEYS)
    assert out.rstrip().endswith(f"[validate] {len(GRID_KEYS)} MISMATCHES")
    cm.validate(3)
    sample = capsys.readouterr().out
    assert sample.count("fast=") == 3 * 6
    cm.validate(3)
    assert capsys.readouterr().out == sample  # a fixed sample, not a new draw per call


@needs_leiden
def test_validate_skips_leiden_rows_without_leidenalg(grid, monkeypatch, capsys):
    cm.run([])
    monkeypatch.setattr(cm, "HAVE_LEIDEN", False)
    capsys.readouterr()
    cm.validate(1000)
    out = capsys.readouterr().out
    assert out.count("/leiden: leidenalg not installed") == len(GRID_KEYS)
    assert "/leiden wASR" not in out and out.rstrip().endswith("[validate] ALL OK")


@pytest.mark.xfail(strict=True, reason="BUG: validate() writes a NamedTemporaryFile(delete=False) "
                                       "per checked row and never removes it")
def test_validate_leaves_no_temporary_files(grid, tmp_path, monkeypatch):
    cm.run([])
    scratch = tmp_path / "tmpdir"
    scratch.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))
    cm.validate(2)
    assert list(scratch.iterdir()) == []


# ---------------------------------------------------------------- CLI

def cli(src_dir, cwd, *args, env=None):
    return subprocess.run([sys.executable, str(src_dir / "compare_methods.py"), *args], cwd=cwd,
                          capture_output=True, text=True, env=env, timeout=120)


@pytest.fixture
def repo_copy(tmp_path, src_dir):
    """The CLI resolves data/ and reports/ next to its own file: run a copy."""
    shutil.copytree(src_dir, tmp_path / "src", ignore=shutil.ignore_patterns("__pycache__"))
    return tmp_path


def test_cli_rejects_unknown_scale(repo_copy):
    res = cli(repo_copy / "src", repo_copy, "small", "huge")
    assert res.returncode == 2
    assert "unknown scale(s) ['huge']" in res.stderr
    assert not (repo_copy / "reports").exists()


def test_cli_aggregate_only(repo_copy):
    out = repo_copy / "reports" / "comparison"
    out.mkdir(parents=True)
    pd.DataFrame([{"scale": "small", "seed": s, "noise": 0.0, "variant": "hybrid", "n_clusters": 2,
                   "wASR": w, "wLMI_reduction": 0.5, "FBR": 0.1, "PCR": 0.3, "ARI": 1.0, "NMI": 1.0,
                   "ARI_core": 1.0, "gt_cut_rate": 0.0, "FBR_gt7": 0.2, "cut_gt7": 0.0,
                   "wLMI_reduction_bidir": 0.4, "bidir_ceiling": 0.6}
                  for s, w in ((100, 0.2), (200, 0.4))]).to_csv(out / "results.csv", index=False)
    res = cli(repo_copy / "src", repo_copy, "--aggregate")
    assert res.returncode == 0, res.stderr
    agg = pd.read_csv(out / "aggregated.csv")
    assert len(agg) == 1 and agg.wASR[0] == 0.3 and "[aggregate]" in res.stdout
    assert not (out / "spectra.csv").exists()


@pytest.mark.slow
def test_cli_runs_the_grid_then_aggregates_and_validates(repo_copy, make_topology):
    for seed in cm.SEEDS:
        for noise in cm.NOISE_SCALES:
            place(make_topology, repo_copy / "data", "small", seed, noise)
    res = cli(repo_copy / "src", repo_copy, "small")
    assert res.returncode == 0, res.stderr
    out = repo_copy / "reports" / "comparison"
    n_topos = len(cm.SEEDS) * len(cm.NOISE_SCALES)
    assert len(pd.read_csv(out / "results.csv")) == n_topos * len(cm.expected_variants())
    assert len(pd.read_csv(out / "spectra.csv")) == n_topos
    assert len(pd.read_csv(out / "aggregated.csv")) == len(cm.NOISE_SCALES) * len(cm.expected_variants())
    scratch = repo_copy / "tmpdir"
    scratch.mkdir()
    res = cli(repo_copy / "src", repo_copy, "--validate", "3", env={**os.environ, "TMPDIR": str(scratch)})
    assert res.returncode == 0, res.stderr
    assert res.stdout.count("fast=") == 18 and res.stdout.rstrip().endswith("[validate] ALL OK")
    # --redo drops the named variants' rows of the named scales and recomputes exactly those
    first = pd.read_csv(out / "results.csv")
    res = cli(repo_copy / "src", repo_copy, "small", "--redo", "louvain", "greedy")
    assert res.returncode == 0, res.stderr
    assert f"[redo] dropped {2 * n_topos} rows (louvain, greedy; scales small); recomputing them" in res.stdout
    assert res.stdout.count("variants: greedy, louvain") == n_topos
    again = pd.read_csv(out / "results.csv")
    assert list(again.columns) == COLUMNS and len(again) == len(first)
    key = ["scale", "seed", "noise", "variant"]
    cols = [c for c in COLUMNS if c != "cluster_time_s"]
    pd.testing.assert_frame_equal(again.sort_values(key)[cols].reset_index(drop=True),
                                  first.sort_values(key)[cols].reset_index(drop=True))
    assert set(again.tail(2 * n_topos).variant) == {"louvain", "greedy"}
    res = cli(repo_copy / "src", repo_copy, "small", "--redo", "kmeans")
    assert res.returncode == 2 and "unknown variant(s) ['kmeans']" in res.stderr
    assert len(pd.read_csv(out / "results.csv")) == len(first)


@pytest.mark.xfail(strict=True, reason="BUG: `if args.validate:` treats --validate 0 as absent "
                                       "and starts the full experiment grid instead")
def test_cli_validate_zero_does_not_start_the_experiment(repo_copy):
    out = repo_copy / "reports" / "comparison"
    out.mkdir(parents=True)
    pd.DataFrame([{c: 0 for c in COLUMNS}]).to_csv(out / "results.csv", index=False)
    res = cli(repo_copy / "src", repo_copy, "--validate", "0")
    assert "[leiden]" not in res.stdout  # run() announces itself with this line
    assert res.returncode == 2 or res.stdout.rstrip().endswith("[validate] ALL OK")
