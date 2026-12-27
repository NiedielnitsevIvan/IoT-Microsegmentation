"""
Functional tests for policy_synthesizer.PolicySynthesizer: the spectral
candidate layer (intra-cluster + whitelist rule, dedup), each pruning rule on
hand-crafted edge lists, the full synthesize() pipeline with its CSV output,
eigengap selection of n_clusters, and invariants on generated topologies.

Run: python -m pytest tests/test_policy_synthesizer.py
"""

import itertools
import re

import pandas as pd
import pytest

from cluster_selection import eigengap_select_k, spectral_labels
from iot_models import Controller, Gateway, Sensor
from policy_synthesizer import PolicySynthesizer
from run_experiment import SCALES

ROLES = {
    "S1": "sensor", "S2": "sensor", "C1": "camera", "A1": "actuator", "A2": "actuator",
    "H1": "hub", "H2": "hub", "N1": "nvr", "K1": "controller", "K2": "controller",
    "G1": "gateway", "G2": "gateway", "CL1": "cloud", "CL2": "cloud",
}

# Two communities {S1 S2 S3 H1 G1 CL1} and {S4 S5 S6 H2} (checked in
# test_clustered_partition); S3->S4 is the only cross edge between
# non-whitelisted devices, H2->G1 crosses into the gateway's community.
CLUSTERED_ROLES = {**{f"S{i}": "sensor" for i in range(1, 7)},
                   "H1": "hub", "H2": "hub", "G1": "gateway", "CL1": "cloud"}
CLUSTERED_EDGES = (
    list(itertools.combinations(["S1", "S2", "S3", "H1"], 2))
    + list(itertools.combinations(["S4", "S5", "S6", "H2"], 2))
    + [("S3", "S4"), ("H1", "G1"), ("S1", "G1"), ("S2", "G1"), ("H2", "G1"),
       ("G1", "CL1"), ("S1", "CL1"), ("H1", "S1")]
)


def topology(roles, edges):
    """edges: (src, dst) or (src, dst, proto, port) tuples."""
    return {"nodes": [{"id": n, "role": r, "zone": 1} for n, r in roles.items()],
            "edges": [dict(zip(("src", "dst", "proto", "port"), e)) for e in edges]}


def clustered():
    return topology(CLUSTERED_ROLES, [(u, v, "MQTT", 1883) for u, v in CLUSTERED_EDGES])


def synth(path, topo, n_clusters=2, **kw):
    return PolicySynthesizer(str(path), topo, seed=0, noise_scale=1.0, n_clusters=n_clusters, **kw)


def rule(tmp_path, name, edges):
    """Run one pruning rule on (src, dst) pairs; returns (kept, pruned) pairs."""
    ps = synth(tmp_path / "p.csv", topology(ROLES, []))
    kept, pruned = getattr(ps, name)([{"src": u, "dst": v} for u, v in edges])
    return pairs(kept), pairs(pruned)


def pairs(edges):
    return [(e["src"], e["dst"]) for e in edges]


def key(e):
    return e["src"], e["dst"], e.get("proto"), int(e.get("port") or 0)


LEVEL = {"sensor": 1, "camera": 1, "actuator": 1, "hub": 2, "nvr": 2, "controller": 2, "gateway": 3, "cloud": 4}


def violations(topo, edges):
    """Edges breaking any pruning rule, checked from roles alone (not via the rule methods)."""
    role = {n["id"]: n["role"] for n in topo["nodes"]}
    lvl = {n: LEVEL[r] for n, r in role.items()}
    links = {(e["src"], e["dst"]) for e in edges}
    return sorted(
        (u, v) for u, v in links
        if lvl[u] == lvl[v] == 1
        or (lvl[u] < 3 and role[v] == "cloud")
        or (lvl[u] > lvl[v] and role[v] in ("sensor", "camera"))
        or any((u, w) in links and (w, v) in links and lvl[u] < lvl[w] < lvl[v] for w in lvl)
    )


def test_get_device_builds_role_class_from_node(tmp_path):
    topo = {"nodes": [{"id": "K1", "role": "controller", "zone": 3}, {"id": "G1", "role": "gateway"},
                      {"id": "S1", "role": "sensor"}],
            "edges": []}
    ps = synth(tmp_path / "p.csv", topo)
    k1, g1, s1 = (ps._get_device(n) for n in ("K1", "G1", "S1"))
    assert type(k1) is Controller and (k1.id, k1.zone, k1.level) == ("K1", 3, 2)
    assert type(g1) is Gateway and g1.zone is None and g1.level == 3
    assert type(s1) is Sensor and s1.level == 1 and not s1.can_receive_commands


def test_get_device_rejects_unknown_or_missing_role(tmp_path):
    ps = synth(tmp_path / "p.csv", {"nodes": [{"id": "X1", "role": "router"}, {"id": "X2"}], "edges": []})
    with pytest.raises(ValueError, match="router"):
        ps._get_device("X1")
    with pytest.raises(ValueError, match="unknown"):
        ps._get_device("X2")
    with pytest.raises(KeyError):
        ps._get_device("nope")


def test_prune_horizontal_links_blocks_edge_peers_only(tmp_path):
    kept, pruned = rule(tmp_path, "prune_horizontal_links", [
        ("S1", "S2"), ("C1", "S1"), ("A1", "A2"), ("S1", "A1"),
        ("H1", "H2"), ("K1", "K2"), ("G1", "G2"), ("CL1", "CL2"), ("S1", "H1"), ("H1", "S1"),
    ])
    assert pruned == [("S1", "S2"), ("C1", "S1"), ("A1", "A2"), ("S1", "A1")]
    assert kept == [("H1", "H2"), ("K1", "K2"), ("G1", "G2"), ("CL1", "CL2"), ("S1", "H1"), ("H1", "S1")]


def test_prune_direct_cloud_access_blocks_levels_below_gateway(tmp_path):
    kept, pruned = rule(tmp_path, "prune_direct_cloud_access", [
        ("S1", "CL1"), ("C1", "CL1"), ("A1", "CL1"), ("H1", "CL1"), ("N1", "CL1"), ("K1", "CL1"),
        ("G1", "CL1"), ("CL2", "CL1"), ("CL1", "G1"), ("S1", "G1"), ("K1", "G1"),
    ])
    assert pruned == [("S1", "CL1"), ("C1", "CL1"), ("A1", "CL1"), ("H1", "CL1"), ("N1", "CL1"), ("K1", "CL1")]
    assert kept == [("G1", "CL1"), ("CL2", "CL1"), ("CL1", "G1"), ("S1", "G1"), ("K1", "G1")]


def fan(src, dst, mids):
    """src -> each mid -> dst, then the shortcut src -> dst."""
    return [(src, m) for m in mids] + [(m, dst) for m in mids] + [(src, dst)]


@pytest.mark.parametrize("edges, pruned", [
    ([("S1", "H1"), ("H1", "G1"), ("S1", "G1")], [("S1", "G1")]),
    # one valid proxy among common neighbours on the src/dst levels is enough
    (fan("S1", "CL1", ["S2", "C1", "A1", "A2", "CL2", "H1"]), [("S1", "CL1")]),
    (fan("H1", "CL1", ["H2", "N1", "K1", "K2", "CL2", "G1"]), [("H1", "CL1")]),
    (fan("S1", "G1", ["S2", "C1", "A1", "A2", "G2", "N1"]), [("S1", "G1")]),
    ([("S1", "G1"), ("G1", "CL1"), ("S1", "CL1"), ("H1", "G1"), ("H1", "CL1")], [("S1", "CL1"), ("H1", "CL1")]),
    ([("H1", "G1"), ("S1", "G1")], []),                      # no S1 -> proxy link
    ([("H1", "S1"), ("H1", "G1"), ("S1", "G1")], []),        # proxy link points the wrong way
    ([("S1", "S2"), ("S2", "G1"), ("S1", "G1")], []),        # proxy on the source level
    ([("S1", "G2"), ("G2", "G1"), ("S1", "G1")], []),        # proxy on the destination level
    ([("S1", "H1"), ("H1", "K1"), ("S1", "K1")], []),        # +1 jump is never a shortcut
    ([("CL1", "G1"), ("G1", "H1"), ("CL1", "H1")], []),      # downward shortcuts are kept
])
def test_prune_transitive_jumps(tmp_path, edges, pruned):
    kept, got = rule(tmp_path, "prune_transitive_jumps", edges)
    assert got == pruned
    assert kept == [e for e in edges if e not in pruned]


def test_prune_transitive_jumps_uses_policy_edges_not_topology(tmp_path):
    ps = synth(tmp_path / "p.csv", topology(ROLES, [("S1", "H1"), ("H1", "G1"), ("S1", "G1")]))
    kept, pruned = ps.prune_transitive_jumps([{"src": "S1", "dst": "G1"}])
    assert pairs(kept) == [("S1", "G1")] and pruned == []


def test_prune_invalid_downstream_blocks_commands_to_read_only_devices(tmp_path):
    kept, pruned = rule(tmp_path, "prune_invalid_downstream", [
        ("H1", "S1"), ("N1", "C1"), ("G1", "S1"), ("CL1", "C1"), ("K1", "S1"),
        ("K1", "A1"), ("G1", "H1"), ("CL1", "G1"), ("S1", "H1"), ("H1", "H2"), ("C1", "S1"),
    ])
    assert pruned == [("H1", "S1"), ("N1", "C1"), ("G1", "S1"), ("CL1", "C1"), ("K1", "S1")]
    assert kept == [("K1", "A1"), ("G1", "H1"), ("CL1", "G1"), ("S1", "H1"), ("H1", "H2"), ("C1", "S1")]


def test_clustered_partition():
    labels = spectral_labels(clustered(), seed=0, n_clusters=2)
    groups = {frozenset(n for n in labels if labels[n] == c) for c in set(labels.values())}
    assert groups == {frozenset({"S1", "S2", "S3", "H1", "G1", "CL1"}), frozenset({"S4", "S5", "S6", "H2"})}


def test_spectral_candidates_drop_cross_cluster_edges_unless_whitelisted(tmp_path):
    cands = synth(tmp_path / "p.csv", clustered()).generate_spectral_candidates()
    assert pairs(cands) == [e for e in CLUSTERED_EDGES if e != ("S3", "S4")]
    assert all(c == {"src": c["src"], "dst": c["dst"], "proto": "MQTT", "port": 1883, "required": 1}
               for c in cands)


def test_whitelist_roles_replace_default(tmp_path):
    assert PolicySynthesizer.DEFAULT_WHITELIST_ROLES == {"gateway", "cloud"}
    default = pairs(synth(tmp_path / "p.csv", clustered()).generate_spectral_candidates())
    as_list = pairs(synth(tmp_path / "p.csv", clustered(), whitelist_roles=["cloud", "gateway"])
                    .generate_spectral_candidates())
    sensors = pairs(synth(tmp_path / "p.csv", clustered(), whitelist_roles=["sensor"])
                    .generate_spectral_candidates())
    assert as_list == default and ("H2", "G1") in default and ("S3", "S4") not in default
    assert sensors == [e for e in CLUSTERED_EDGES if e != ("H2", "G1")]


def test_spectral_candidates_dedup_and_normalise_fields(tmp_path):
    topo = topology(ROLES, [
        ("S1", "G1", "MQTT", 1883), ("S1", "G1", "MQTT", 1883), ("S1", "G1", "HTTP", 80),
        ("S1", "G1", "HTTP", 8080), ("H1", "G1"), ("G1", "CL1", "HTTPS", "443"), ("G1", "CL1", "HTTPS", "443"),
    ])
    topo["edges"][2]["extra"] = 1
    cands = synth(tmp_path / "p.csv", topo).generate_spectral_candidates()
    assert cands == [
        {"src": "S1", "dst": "G1", "proto": "MQTT", "port": 1883, "required": 1},
        {"src": "S1", "dst": "G1", "proto": "HTTP", "port": 80, "required": 1},
        {"src": "S1", "dst": "G1", "proto": "HTTP", "port": 8080, "required": 1},
        {"src": "H1", "dst": "G1", "proto": None, "port": 0, "required": 1},
        {"src": "G1", "dst": "CL1", "proto": "HTTPS", "port": 443, "required": 1},
    ]


def test_seed_is_forwarded_to_spectral_clustering(tmp_path):
    # a ring has a degenerate Fiedler eigenspace, so where the two cut edges
    # fall depends on the clustering's random_state
    ring = [(f"H{i}", f"H{(i + 1) % 12}") for i in range(12)]
    topo = topology({f"H{i}": "hub" for i in range(12)}, ring)
    kept = {}
    for seed in range(4):
        labels = spectral_labels(topo, seed=seed, n_clusters=2)
        ps = PolicySynthesizer(str(tmp_path / "p.csv"), topo, seed=seed, noise_scale=1.0, n_clusters=2)
        kept[seed] = pairs(ps.generate_spectral_candidates())
        assert kept[seed] == [(u, v) for u, v in ring if labels[u] == labels[v]]
        assert len(kept[seed]) == 10
    assert len({tuple(k) for k in kept.values()}) > 1


def test_synthesize_applies_rules_in_order_and_writes_csv(tmp_path, capsys):
    out = tmp_path / "nested" / "dir" / "policy.csv"
    policy = synth(out, clustered()).synthesize()

    assert pairs(policy) == [("S1", "H1"), ("S2", "H1"), ("S3", "H1"), ("S4", "H2"), ("S5", "H2"),
                             ("S6", "H2"), ("H1", "G1"), ("H2", "G1"), ("G1", "CL1")]
    report = capsys.readouterr().out
    # S1->CL1 is also a shortcut over G1: the cloud rule runs first and claims it
    assert [int(n) for n in re.findall(r"^\d\. .*?(\d+) deleted$", report, re.M)] == [1, 6, 1, 2, 1]
    assert "Total deleted: 11" in report and "Remained edges: 9" in report

    df = pd.read_csv(out)
    assert list(df.columns) == ["src", "dst", "proto", "port", "required"]
    assert df.to_dict("records") == policy


@pytest.mark.xfail(strict=True, raises=pd.errors.EmptyDataError,
                   reason="BUG: an empty policy is written as a header-less CSV that pd.read_csv "
                          "(MetricsAnalyzer._load_policy) cannot parse")
def test_empty_policy_csv_keeps_schema(tmp_path):
    out = tmp_path / "policy.csv"
    topo = topology({"S1": "sensor", "S2": "sensor", "S3": "sensor"}, [("S1", "S2"), ("S2", "S3")])
    assert synth(out, topo).synthesize() == []
    assert list(pd.read_csv(out).columns) == ["src", "dst", "proto", "port", "required"]


@pytest.mark.parametrize("n_cliques, k", [(2, 2), (3, 3)])
def test_n_clusters_none_uses_eigengap(tmp_path, capsys, n_cliques, k):
    # hub-only cliques joined in a chain: no pruning rule applies to hub->hub
    cliques = [[f"H{4 * c + i}" for i in range(1, 5)] for c in range(n_cliques)]
    bridges = [(a[-1], b[0]) for a, b in zip(cliques, cliques[1:])]
    edges = [e for c in cliques for e in itertools.combinations(c, 2)] + bridges
    topo = topology({n: "hub" for c in cliques for n in c}, edges)
    assert eigengap_select_k(topo)[0] == k

    ps = synth(tmp_path / "p.csv", topo, n_clusters=None)
    assert ps.n_clusters == k
    assert f"eigengap picked n_clusters={k}" in capsys.readouterr().out
    assert pairs(ps.synthesize()) == [e for e in edges if e not in bridges]


def test_explicit_n_clusters_skips_eigengap(tmp_path, capsys):
    assert synth(tmp_path / "p.csv", clustered(), n_clusters=5).n_clusters == 5
    assert PolicySynthesizer(str(tmp_path / "p.csv"), clustered(), seed=0, noise_scale=1.0).n_clusters == 4
    assert "eigengap" not in capsys.readouterr().out


@pytest.mark.parametrize("seed, noise", [(100, 1.0), (200, 3.0), (100, 5.0)])
def test_generated_policy_is_pruned_subset_of_topology(tmp_path, make_topology, seed, noise):
    topo, _ = make_topology("small", seed, noise)
    ps = synth(tmp_path / "p.csv", topo)
    cands = ps.generate_spectral_candidates()
    policy = ps.synthesize()

    topo_keys = {key(e) for e in topo["edges"]}
    policy_keys = [key(e) for e in policy]
    assert set(policy_keys) <= topo_keys and len(policy_keys) == len(set(policy_keys))
    assert 0 < len(policy) < len(cands) <= len(topo["edges"])
    assert violations(topo, topo["edges"]) and violations(topo, policy) == []
    whitelist = {n["id"] for n in topo["nodes"] if n["role"] in ("gateway", "cloud")}
    assert {key(e) for e in topo["edges"] if {e["src"], e["dst"]} & whitelist} <= {key(c) for c in cands}


@pytest.mark.parametrize("scale, seed", [("small", 100), ("small", 200), ("small", 300), ("medium", 100)])
def test_noise_free_topology_keeps_every_edge(tmp_path, make_topology, scale, seed):
    topo, _ = make_topology(scale, seed, 0.0)
    policy = synth(tmp_path / "p.csv", topo, n_clusters=SCALES[scale]["n_clusters"]).synthesize()
    assert [key(e) for e in policy] == [key(e) for e in topo["edges"]]
