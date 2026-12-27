"""
Functional tests for metrics.MetricsAnalyzer: hand-crafted topology JSON +
policy CSV files with hand-computed metric values, edge cases of the
division guards, the metrics CSV, and invariants on a generated topology
cross-checked with networkx reachability.

Run: python -m pytest tests/test_metrics.py
"""

import json

import networkx as nx
import pandas as pd
import pytest

from metrics import MetricsAnalyzer
from policy_synthesizer import PolicySynthesizer
from run_experiment import SCALES

KEYS = ["E_total", "E_policy", "ASR", "wASR", "LMI_full", "LMI_policy", "wLMI_full",
        "wLMI_policy", "LMI_reduction", "wLMI_reduction", "FB", "FBR", "PC", "PCR", "N_devices"]
CRIT = {"sensor": 0.4, "camera": 0.3, "actuator": 0.6, "hub": 0.7, "nvr": 0.8,
        "controller": 1.0, "gateway": 0.95, "cloud": 0.9}


@pytest.fixture(autouse=True)
def isolated_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


def edge(src, dst, proto="MQTT", port=1883, **extra):
    return {"src": src, "dst": dst, "proto": proto, "port": port, **extra}


# Chain S1 -> H1 -> G1 -> CL1 plus a noise shortcut S1 -> G1
CHAIN_NODES = [("S1", "sensor"), ("H1", "hub"), ("G1", "gateway"), ("CL1", "cloud")]
E1 = edge("S1", "H1")
E2 = edge("H1", "G1", extra=0)
E3 = edge("G1", "CL1", "HTTPS", 443)
NOISE = edge("S1", "G1", extra=1)
CHAIN_EDGES = [E1, E2, E3, NOISE]
CHAIN_RISK = 0.4 + 0.7 + 0.95 + 0.9


def write_case(tmp_path, policy, nodes=CHAIN_NODES, edges=CHAIN_EDGES):
    topo = tmp_path / "topology.json"
    topo.write_text(json.dumps({"nodes": [{"id": n, "role": r, "zone": 0} for n, r in nodes],
                                "edges": edges}))
    pol = tmp_path / "policy.csv"
    rows = [{k: e[k] for k in ("src", "dst", "proto", "port")} for e in policy]
    pd.DataFrame(rows, columns=["src", "dst", "proto", "port"]).to_csv(pol, index=False)
    return topo, pol


def metrics_for(tmp_path, policy, **kw):
    return MetricsAnalyzer(*write_case(tmp_path, policy, **kw)).compute_all_metrics()


def closure_lmi(graph):
    n = graph.number_of_nodes()
    return nx.transitive_closure(graph, reflexive=False).number_of_edges() / (n * (n - 1))


def test_hand_computed_metrics(tmp_path):
    wlmi_full = (1.0 + (0.95 + 0.9) / (CHAIN_RISK - 0.7) + 0.9 / (CHAIN_RISK - 0.95)) / 4
    wlmi_policy = ((0.7 + 0.95) / (CHAIN_RISK - 0.4) + 0.95 / (CHAIN_RISK - 0.7)) / 4
    assert metrics_for(tmp_path, [E1, E2]) == {
        "E_total": 4,
        "E_policy": 2,
        "ASR": 0.5,
        "wASR": round(1 - (0.7 + 0.95) / (0.7 + 0.95 + 0.9 + 0.95), 4),  # 0.5286
        "LMI_full": 0.5,     # (3 + 2 + 1 + 0) / 12
        "LMI_policy": 0.25,  # (2 + 1 + 0 + 0) / 12, CL1 stays a node
        "wLMI_full": round(wlmi_full, 4),
        "wLMI_policy": round(wlmi_policy, 4),
        "LMI_reduction": 0.5,
        "wLMI_reduction": round(1 - wlmi_policy / wlmi_full, 4),
        "FB": 1,
        "FBR": 0.3333,
        "PC": 2,
        "PCR": 0.5,
        "N_devices": 4,
    }


def test_policy_equal_to_topology(tmp_path):
    m = metrics_for(tmp_path, CHAIN_EDGES)
    assert (m["E_policy"], m["PC"], m["PCR"]) == (4, 4, 1.0)
    assert m["ASR"] == m["wASR"] == m["LMI_reduction"] == m["wLMI_reduction"] == 0.0
    assert m["LMI_policy"] == m["LMI_full"] and m["wLMI_policy"] == m["wLMI_full"]
    assert (m["FB"], m["FBR"]) == (0, 0.0)


def test_empty_policy_blocks_everything(tmp_path):
    m = metrics_for(tmp_path, [])
    assert (m["E_policy"], m["PC"], m["PCR"]) == (0, 0, 0.0)
    assert m["ASR"] == m["wASR"] == m["LMI_reduction"] == m["wLMI_reduction"] == 1.0
    assert m["LMI_policy"] == m["wLMI_policy"] == 0.0
    assert (m["FB"], m["FBR"]) == (3, 1.0)


def test_ground_truth_excludes_only_extra_1(tmp_path):
    analyzer = MetricsAnalyzer(*write_case(tmp_path, [E1, E2, E3]))
    assert analyzer.ground_truth_edges == {("S1", "H1", "MQTT", 1883), ("H1", "G1", "MQTT", 1883),
                                           ("G1", "CL1", "HTTPS", 443)}
    m = analyzer.compute_all_metrics()
    assert (m["FB"], m["FBR"], m["ASR"], m["PCR"]) == (0, 0.0, 0.25, 0.75)


def test_false_block_needs_exact_proto_and_port(tmp_path):
    m = metrics_for(tmp_path, [edge("S1", "H1", port=8883), edge("H1", "G1", "CoAP"), E3])
    assert (m["FB"], m["FBR"]) == (2, 0.6667)
    assert m["LMI_policy"] == 0.5  # reachability ignores proto/port


def test_duplicate_rules_and_port_types_are_normalised(tmp_path):
    edges = [E1, E1, edge("S1", "H1", port="1883"), edge("S1", "H1", port=8883)]
    m = metrics_for(tmp_path, [E1, E1], edges=edges)
    assert (m["E_total"], m["E_policy"], m["PC"], m["PCR"], m["FB"]) == (2, 1, 1, 0.5, 1)


def test_all_noise_topology_has_zero_false_block_rate(tmp_path):
    analyzer = MetricsAnalyzer(*write_case(tmp_path, [], edges=[NOISE]))
    assert analyzer.ground_truth_edges == set()
    assert (analyzer.calculate_false_blocks(), analyzer.calculate_false_block_rate()) == (0, 0.0)


def test_reductions_are_zero_when_topology_has_no_lateral_movement(tmp_path):
    # a self-loop is a rule but reaches no other device: LMI_full == wLMI_full == 0
    m = metrics_for(tmp_path, [], edges=[edge("H1", "H1")])
    assert m["LMI_full"] == m["wLMI_full"] == 0.0
    assert m["LMI_reduction"] == m["wLMI_reduction"] == 0.0
    assert (m["E_total"], m["ASR"], m["wASR"]) == (1, 1.0, 1.0)


def test_weighted_asr_without_topology_edges_is_zero(tmp_path):
    analyzer = MetricsAnalyzer(*write_case(tmp_path, [], edges=[]))
    assert analyzer.calculate_weighted_asr() == 0.0


@pytest.mark.xfail(strict=True, raises=ZeroDivisionError,
                   reason="BUG: ASR/PCR divide by len(topo_edges) unguarded; "
                          "an edgeless topology raises ZeroDivisionError")
def test_topology_without_edges_does_not_divide_by_zero(tmp_path):
    m = metrics_for(tmp_path, [], edges=[])
    assert m["E_total"] == 0 and m["ASR"] == m["wASR"] == 0.0


@pytest.mark.xfail(strict=True, raises=pd.errors.EmptyDataError,
                   reason="BUG: an empty policy is saved as a header-less CSV "
                          "that _load_policy cannot parse (EmptyDataError)")
def test_reads_empty_policy_written_by_synthesizer(tmp_path):
    nodes = [("S1", "sensor"), ("S2", "sensor"), ("H1", "hub")]
    topo_path, pol_path = write_case(tmp_path, [], nodes=nodes, edges=[edge("S1", "S2")])
    topo = json.loads(topo_path.read_text())
    # the only rule is sensor-to-sensor, so horizontal pruning empties the policy
    assert PolicySynthesizer(str(pol_path), topo_json=topo, seed=0, noise_scale=0.0,
                             n_clusters=1).synthesize() == []
    m = MetricsAnalyzer(topo_path, pol_path).compute_all_metrics()
    assert (m["E_policy"], m["ASR"], m["FB"], m["FBR"]) == (0, 1.0, 1, 1.0)


@pytest.mark.parametrize("role", sorted(CRIT))
def test_weighted_asr_uses_destination_criticality(tmp_path, role):
    nodes = [("SRC", "sensor"), ("DST", role), ("OTHER", "sensor")]
    kept = edge("SRC", "DST")
    m = metrics_for(tmp_path, [kept], nodes=nodes, edges=[kept, edge("DST", "OTHER")])
    assert m["wASR"] == round(1 - CRIT[role] / (CRIT[role] + CRIT["sensor"]), 4)


def test_unknown_policy_device_weighs_half(tmp_path):
    analyzer = MetricsAnalyzer(*write_case(tmp_path, [E1, edge("S1", "GHOST")]))
    assert analyzer.calculate_weighted_asr() == pytest.approx(1 - (0.7 + 0.5) / (0.7 + 0.95 + 0.9 + 0.95))
    assert analyzer.calculate_policy_complexity() == 2
    assert analyzer.calculate_false_blocks() == 2


def test_weighted_lmi_on_graph_with_unknown_node(tmp_path):
    analyzer = MetricsAnalyzer(*write_case(tmp_path, []))
    graph = nx.DiGraph([("GHOST", "S1"), ("S1", "H1")])
    total = 0.5 + 0.4 + 0.7
    expected = ((0.4 + 0.7) / (total - 0.5) + 0.7 / (total - 0.4)) / 3
    assert analyzer.calculate_weighted_lmi(graph) == pytest.approx(expected)
    # every node reaches all the others: each score is 1 whatever the criticalities
    cycle = nx.DiGraph([("S1", "H1"), ("H1", "GHOST"), ("GHOST", "S1")])
    assert analyzer.calculate_weighted_lmi(cycle) == pytest.approx(1.0)
    assert analyzer.calculate_weighted_lmi(nx.DiGraph([("S1", "S1")])) == 0.0
    assert analyzer.calculate_weighted_lmi(nx.DiGraph()) == 0.0


@pytest.mark.parametrize("graph, expected", [
    (nx.DiGraph(), 0.0),
    (nx.DiGraph([("a", "a")]), 0.0),
    (nx.DiGraph([("a", "b")]), 0.5),
    (nx.DiGraph([("a", "b"), ("b", "c"), ("c", "a")]), 1.0),
    (nx.DiGraph([("a", "b"), ("c", "d")]), 2 / 12),
])
def test_lmi_hand_computed(graph, expected):
    assert MetricsAnalyzer.calculate_lmi(graph) == pytest.approx(expected)


def test_metrics_csv_written_with_schema(tmp_path, capsys):
    out = tmp_path / "reports" / "nested" / "metrics.csv"
    topo, pol = write_case(tmp_path, [E1, E2])
    metrics = MetricsAnalyzer(str(topo), str(pol), out_filepath=str(out)).compute_all_metrics()
    df = pd.read_csv(out)
    assert list(df.columns) == KEYS == list(metrics)
    assert df.to_dict("records") == [metrics]
    assert f"saved to: {out}" in capsys.readouterr().out


def test_no_csv_without_out_filepath(tmp_path):
    topo, pol = write_case(tmp_path, [E1])
    before = sorted(tmp_path.rglob("*"))
    MetricsAnalyzer(topo, pol).compute_all_metrics()
    assert sorted(tmp_path.rglob("*")) == before


def test_missing_inputs_raise(tmp_path):
    topo, pol = write_case(tmp_path, [])
    with pytest.raises(FileNotFoundError, match="Topology file not found"):
        MetricsAnalyzer(tmp_path / "nope.json", pol)
    with pytest.raises(FileNotFoundError, match="Policy file .* not found"):
        MetricsAnalyzer(topo, tmp_path / "nope.csv")


def test_unknown_role_raises(tmp_path):
    with pytest.raises(ValueError, match="Unknown device role: router"):
        MetricsAnalyzer(*write_case(tmp_path, [], nodes=[("R1", "router")], edges=[]))


def test_generated_topology_with_ground_truth_policy(tmp_path, make_topology):
    topo, topo_path = make_topology("small", seed=100, noise=1.0)
    key = lambda e: (e["src"], e["dst"], e["proto"], int(e["port"]))  # noqa: E731
    all_rules = {key(e) for e in topo["edges"]}
    gt = [e for e in topo["edges"] if e.get("extra", 0) != 1]
    pol = tmp_path / "policy.csv"
    pd.DataFrame(gt).to_csv(pol, index=False)

    m = MetricsAnalyzer(topo_path, pol).compute_all_metrics()

    n_gt = len({key(e) for e in gt})
    assert 0 < n_gt < len(all_rules)
    assert (m["E_total"], m["E_policy"], m["N_devices"]) == (len(all_rules), n_gt, len(topo["nodes"]))
    assert (m["FB"], m["FBR"]) == (0, 0.0)
    assert m["ASR"] == round(1 - n_gt / len(all_rules), 4)
    assert m["PCR"] == round(n_gt / len(all_rules), 4)
    full = nx.DiGraph([r[:2] for r in all_rules])
    policy = nx.DiGraph([(e["src"], e["dst"]) for e in gt])
    for g in (full, policy):
        g.add_nodes_from(n["id"] for n in topo["nodes"])
    assert m["LMI_full"] == round(closure_lmi(full), 4)
    assert m["LMI_reduction"] == round(1 - closure_lmi(policy) / closure_lmi(full), 4)
    assert m["LMI_policy"] <= m["LMI_full"] and m["wLMI_policy"] <= m["wLMI_full"]
    assert all(0.0 <= m[k] <= 1.0 for k in KEYS if k not in ("E_total", "E_policy", "FB", "PC", "N_devices"))


def test_generated_topology_with_synthesized_policy(tmp_path, make_topology):
    topo, topo_path = make_topology("small", seed=100, noise=1.0)
    pol = tmp_path / "policy.csv"
    edges = PolicySynthesizer(str(pol), topo_json=topo, seed=100, noise_scale=1.0,
                              n_clusters=SCALES["small"]["n_clusters"]).synthesize()
    rules = {(e["src"], e["dst"], e["proto"], int(e["port"])) for e in edges}
    gt = {(e["src"], e["dst"], e["proto"], int(e["port"])) for e in topo["edges"] if e.get("extra", 0) != 1}

    analyzer = MetricsAnalyzer(topo_path, pol)
    m = analyzer.compute_all_metrics()

    assert analyzer.policy_edges == rules
    assert (m["E_policy"], m["PC"], m["FB"]) == (len(rules), len(rules), len(gt - rules))
    assert m["FBR"] == round(len(gt - rules) / len(gt), 4)
    graph = nx.DiGraph([r[:2] for r in rules])
    graph.add_nodes_from(n["id"] for n in topo["nodes"])
    assert m["LMI_policy"] == round(closure_lmi(graph), 4)
    assert analyzer.calculate_lmi(graph) == pytest.approx(closure_lmi(graph))
