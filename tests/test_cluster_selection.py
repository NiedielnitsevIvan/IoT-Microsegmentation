"""
Functional tests for cluster_selection: adjacency construction, spectral
labels, the normalized Laplacian spectrum and the eigengap choice of k, on
hand-built graphs with known answers and on generated topologies.

The first four are regression checks for spectral_labels / eigengap_select_k
on graphs with isolated nodes. The two topologies are the small-scale graphs
for seed 200 / noise 0.0 (isolated A3, A6) and seed 100 / noise 1.0 (isolated
A1), inlined because data/ is not tracked.

Run: python -m pytest tests/test_cluster_selection.py
"""

from itertools import combinations

import numpy as np
import pytest
from sklearn.metrics import adjusted_rand_score

from cluster_selection import (
    K_MIN, build_symmetric_adjacency, connected_adjacency, default_k_max, eigengap_select_k,
    normalized_laplacian_spectrum, spectral_labels,
)

NODES = ("S1 S2 S3 S4 S5 S6 S7 S8 S9 S10 S11 S12 C1 C2 C3 C4 C5 C6 "
         "A1 A2 A3 A4 A5 A6 H1 H2 K1 K2 N1 G1 CL1").split()

SMALL_200_NOISE_0 = [
    ("A1", "K2"), ("A2", "K1"), ("A4", "K1"), ("A5", "K2"), ("C1", "N1"), ("C2", "N1"), ("C3", "N1"),
    ("C4", "N1"), ("C5", "N1"), ("C6", "N1"), ("CL1", "G1"), ("G1", "H1"), ("G1", "H2"), ("H1", "S10"),
    ("H1", "S12"), ("H1", "S2"), ("H1", "S4"), ("H1", "S7"), ("H1", "S9"), ("H2", "S1"), ("H2", "S11"),
    ("H2", "S3"), ("H2", "S5"), ("H2", "S6"), ("H2", "S8"),
]
SMALL_100_NOISE_1 = [
    ("A2", "G1"), ("A2", "K1"), ("A2", "S7"), ("A3", "K2"), ("A4", "K2"), ("A5", "K2"), ("A6", "K1"),
    ("C1", "C5"), ("C1", "N1"), ("C2", "N1"), ("C3", "N1"), ("C4", "N1"), ("C5", "N1"), ("C6", "N1"),
    ("CL1", "G1"), ("G1", "H1"), ("G1", "H2"), ("G1", "K1"), ("G1", "S9"), ("H1", "S3"), ("H1", "S5"),
    ("H1", "S6"), ("H1", "S7"), ("H1", "S8"), ("H2", "S1"), ("H2", "S10"), ("H2", "S11"), ("H2", "S12"),
    ("H2", "S2"), ("H2", "S3"), ("H2", "S4"), ("H2", "S9"),
]


def topology(pairs, nodes=NODES):
    return {"nodes": [{"id": n} for n in nodes],
            "edges": [{"src": u, "dst": v} for u, v in pairs]}


def test_isolated_nodes_get_singleton_labels():
    # sklearn raised LinAlgError on both: an isolated node's embedding row was
    # exactly 0 (a self-loop is no link - sklearn's Laplacian ignores the diagonal)
    for pairs in (SMALL_200_NOISE_0, SMALL_200_NOISE_0 + [("A3", "A3"), ("A6", "A6")]):
        labels = spectral_labels(topology(pairs), seed=200, n_clusters=2)
        connected = {labels[n] for n in NODES if n not in ("A3", "A6")}
        assert connected == {0, 1}
        assert labels["A3"] != labels["A6"] and not connected & {labels["A3"], labels["A6"]}


def test_isolated_nodes_do_not_shift_partition():
    connected = [n for n in NODES if n != "A1"]
    full = spectral_labels(topology(SMALL_100_NOISE_1), seed=100, n_clusters=2)
    pruned = spectral_labels(topology(SMALL_100_NOISE_1, connected), seed=100, n_clusters=2)
    assert adjusted_rand_score([full[n] for n in connected], [pruned[n] for n in connected]) == 1.0


def test_eigengap_ignores_isolated_nodes():
    # explicit k_max: the default bound deliberately follows the full device count
    connected = [n for n in NODES if n not in ("A3", "A6")]
    k_full, info_full = eigengap_select_k(topology(SMALL_200_NOISE_0), k_max=25)
    k_pruned, info_pruned = eigengap_select_k(topology(SMALL_200_NOISE_0, connected), k_max=25)
    assert k_full == k_pruned
    assert np.allclose(info_full["spectrum"], info_pruned["spectrum"])


def test_eigengap_with_too_few_linked_devices():
    k, info = eigengap_select_k(topology([("A1", "K1")]), n_spectrum=4)
    assert k == K_MIN and len(info["spectrum"]) == 4


def graph(pairs, extra=()):
    """Topology over the nodes the edges mention plus `extra` isolated ones."""
    return topology(pairs, sorted({n for e in pairs for n in e} | set(extra)))


def clique(prefix, size):
    return [(f"{prefix}{i}", f"{prefix}{j}") for i, j in combinations(range(size), 2)]


def chained_cliques(n_blocks, size=6):
    """Blocks B, C, D... of `size` nodes, consecutive blocks joined by one edge."""
    names = [chr(ord("B") + b) for b in range(n_blocks)]
    pairs = [e for name in names for e in clique(name, size)]
    return pairs + [(f"{a}0", f"{b}{size - 1}") for a, b in zip(names, names[1:])], names


def disjoint_k4s():
    return graph(clique("A", 4) + clique("B", 4) + clique("C", 4))


def test_adjacency_is_binary_symmetric_over_sorted_ids():
    topo = {"nodes": [{"id": n, "type": "x"} for n in ("b", "A10", "A2", "c")],
            "edges": [{"src": s, "dst": d} for s, d in
                      [("b", "A2"), ("A2", "b"), ("b", "A2"), ("A10", "c"),
                       ("c", "c"), ("c", "Z"), ("Z", "W")]]}
    adj, ids = build_symmetric_adjacency(topo)
    assert ids == ["A10", "A2", "b", "c"]
    assert np.array_equal(adj, [[0, 0, 0, 1],
                                [0, 0, 1, 0],
                                [0, 1, 0, 0],
                                [1, 0, 0, 0]])


def test_connected_adjacency_masks_out_unlinked_devices():
    # b has only a self-loop and d no edge at all: both count as isolated
    topo = graph([("a", "c"), ("c", "e"), ("b", "b")], extra=["d"])
    adj, ids, connected = connected_adjacency(topo)
    assert ids == ["a", "b", "c", "d", "e"]
    assert connected.tolist() == [True, False, True, False, True]
    assert np.array_equal(adj, [[0, 1, 0], [1, 0, 1], [0, 1, 0]])


@pytest.mark.parametrize("n_blocks", [2, 3, 4])
def test_spectral_labels_recover_dense_blocks(n_blocks):
    pairs, names = chained_cliques(n_blocks)
    for seed in (0, 100):
        labels = spectral_labels(graph(pairs), seed=seed, n_clusters=n_blocks)
        block_labels = []
        for name in names:
            members = {labels[f"{name}{i}"] for i in range(6)}
            assert len(members) == 1
            block_labels.append(members.pop())
        assert sorted(block_labels) == list(range(n_blocks))


def test_spectral_labels_are_seeded_ints_with_distinct_singletons():
    # "A" sorts before every linked node, "Z" after them
    topo = graph(clique("B", 5) + clique("C", 5) + [("B0", "C0")], extra=["A", "Z"])
    runs = [spectral_labels(topo, seed=s, n_clusters=2) for s in range(8)]
    assert runs == [spectral_labels(topo, seed=s, n_clusters=2) for s in range(8)]
    assert {r["B1"] for r in runs} == {0, 1}  # the seed reaches sklearn: it picks the numbering
    for labels in runs:
        assert sorted(labels) == [n["id"] for n in topo["nodes"]]
        assert all(type(v) is int for v in labels.values())
        b, c = ({labels[f"{p}{i}"] for i in range(5)} for p in "BC")
        assert len(b) == len(c) == 1 and b | c == {0, 1}
        assert len({labels["A"], labels["Z"], 0, 1}) == 4


def test_laplacian_spectrum_of_path_and_complete_graph():
    path = np.diag(np.ones(3), 1)
    path += path.T
    assert np.allclose(normalized_laplacian_spectrum(path), [0, 0.5, 1.5, 2])  # 1 - cos(pi k / 3)
    k4 = np.ones((4, 4)) - np.eye(4)
    assert np.allclose(normalized_laplacian_spectrum(k4), [0, 4 / 3, 4 / 3, 4 / 3])
    assert np.allclose(normalized_laplacian_spectrum(path, n_vals=2), [0, 0.5])


def test_laplacian_spectrum_gives_isolated_nodes_eigenvalue_one():
    adj = np.zeros((3, 3))
    assert np.allclose(normalized_laplacian_spectrum(adj), [1, 1, 1])
    adj[0, 1] = adj[1, 0] = 1
    assert np.allclose(normalized_laplacian_spectrum(adj), [0, 1, 2])


@pytest.mark.parametrize("n, k_max", [(0, 3), (1, 3), (12, 3), (16, 4), (20, 4), (21, 5),
                                      (100, 10), (625, 25), (10_000, 25)])
def test_default_k_max_is_rounded_sqrt_between_three_and_25(n, k_max):
    assert default_k_max(n) == k_max


@pytest.mark.parametrize("n_blocks", [2, 3, 4, 5])
def test_eigengap_finds_number_of_chained_blocks(n_blocks):
    k, info = eigengap_select_k(graph(chained_cliques(n_blocks)[0]), k_max=10)
    assert k == n_blocks
    assert info["gap"] > 0.9
    assert info["gap"] == pytest.approx(info["spectrum"][k] - info["spectrum"][k - 1])
    assert (info["k_min"], info["k_max"], len(info["spectrum"])) == (K_MIN, 10, 11)


def test_eigengap_on_disjoint_cliques_with_default_bound():
    k, info = eigengap_select_k(disjoint_k4s())
    assert (k, info["k_max"]) == (3, 3)  # round(sqrt(12)) == 3
    assert np.allclose(info["spectrum"], [0, 0, 0, 4 / 3])
    assert info["gap"] == pytest.approx(4 / 3)


def test_default_bound_counts_isolated_devices_too():
    topo = disjoint_k4s()
    topo["nodes"] += [{"id": f"Z{i:02d}"} for i in range(88)]
    k, info = eigengap_select_k(topo)
    assert (k, info["k_max"], len(info["spectrum"])) == (3, 10, 11)


def test_k_max_bounds_the_search_and_is_clipped_to_linked_devices():
    k, info = eigengap_select_k(disjoint_k4s(), k_max=2)
    assert (k, info["k_max"], info["gap"]) == (2, 2, pytest.approx(0))
    k, info = eigengap_select_k(disjoint_k4s(), k_max=100)
    assert (k, info["k_max"], len(info["spectrum"])) == (3, 11, 12)


def test_k_min_excludes_smaller_k():
    two_blocks = graph(clique("B", 5) + clique("C", 5) + [("B0", "C0")])
    assert eigengap_select_k(two_blocks, k_max=6)[0] == 2
    k, info = eigengap_select_k(two_blocks, k_min=3, k_max=6)
    assert (k, info["k_min"], info["gap"]) == (3, 3, pytest.approx(0.2))


def test_n_spectrum_fixes_length_without_changing_k():
    topo = graph(chained_cliques(3)[0])
    runs = [eigengap_select_k(topo, k_max=k_max, n_spectrum=8) for k_max in (2, 4, 10)]
    assert [len(info["spectrum"]) for _, info in runs] == [8, 8, 8]
    assert np.allclose(runs[0][1]["spectrum"], runs[2][1]["spectrum"])
    assert [k for k, _ in runs] == [2, 3, 3]
    k, info = eigengap_select_k(topo, k_max=10, n_spectrum=2)
    assert k == 3 and len(info["spectrum"]) == 2


def test_n_spectrum_beyond_linked_devices_pads_with_nan():
    spectrum = np.array(eigengap_select_k(disjoint_k4s(), n_spectrum=15)[1]["spectrum"])
    assert np.isfinite(spectrum[:12]).all() and np.isnan(spectrum[12:]).all()
    k, info = eigengap_select_k(graph([("A1", "K1")]), n_spectrum=4)
    assert np.allclose(info["spectrum"][:2], [0, 2]) and np.isnan(info["spectrum"][2:]).all()
    assert (k, info["gap"]) == (K_MIN, 0.0)


def test_eigengap_without_any_link_returns_k_min():
    k, info = eigengap_select_k(graph([], extra=["a", "b", "c"]), n_spectrum=3)
    assert (k, info["gap"]) == (K_MIN, 0.0)
    assert np.isnan(info["spectrum"]).all() and len(info["spectrum"]) == 3


# 31 small / 327 medium devices: round(sqrt(n)) is 6 / 18, well under the linked count
@pytest.mark.parametrize("scale, seed, noise, k_max", [("small", 100, 1.0, 6), ("small", 200, 0.0, 6),
                                                       ("medium", 100, 1.0, 18)])
def test_eigengap_invariants_on_generated_topologies(make_topology, scale, seed, noise, k_max):
    topo, _ = make_topology(scale, seed, noise)
    adj, _, _ = connected_adjacency(topo)
    k, info = eigengap_select_k(topo)
    assert info["k_max"] == k_max
    assert K_MIN <= k <= k_max
    spectrum = np.array(info["spectrum"])
    assert len(spectrum) == info["k_max"] + 1
    assert np.allclose(spectrum, normalized_laplacian_spectrum(adj)[:len(spectrum)])
    assert abs(spectrum[0]) < 1e-9 and (np.diff(spectrum) >= -1e-12).all() and spectrum[-1] <= 2
    gaps = np.diff(spectrum)[K_MIN - 1:]
    assert info["gap"] == gaps.max() == spectrum[k] - spectrum[k - 1]


def test_spectral_labels_invariants_on_generated_topology(make_topology):
    topo, _ = make_topology("small", 100, 1.0)
    _, ids, connected = connected_adjacency(topo)
    k, _ = eigengap_select_k(topo)
    labels = spectral_labels(topo, seed=100, n_clusters=k)
    assert sorted(labels) == ids
    linked = [labels[n] for n, c in zip(ids, connected) if c]
    isolated = [labels[n] for n, c in zip(ids, connected) if not c]
    # 3 linked components < k, so the partition is well defined: every cluster is used
    assert isolated and set(linked) == set(range(k))
    assert len(set(isolated)) == len(isolated) and min(isolated) >= k


@pytest.mark.xfail(strict=True, raises=ValueError,
                   reason="BUG: a topology without links crashes in sklearn instead of "
                          "giving every device a singleton label")
def test_spectral_labels_on_topology_without_links():
    topo = graph([], extra=["a", "b", "c"])
    labels = spectral_labels(topo, seed=0, n_clusters=eigengap_select_k(topo)[0])
    assert sorted(labels) == ["a", "b", "c"] and len(set(labels.values())) == 3
