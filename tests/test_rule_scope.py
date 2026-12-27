"""
Functional tests for src/rule_scope.py: the pruning chain with R1 extended to
every level, the rows of one topology (hand-built, reachability re-derived
with networkx), the exposure of the control subsystem to the video subsystem,
the resumable grid and fresh-seed runs, and the summary.

Run: python -m pytest tests/test_rule_scope.py
"""

import json

import networkx as nx
import numpy as np
import pandas as pd
import pytest

import compare_methods as cm
import rule_scope as rs
from policy_synthesizer import PolicySynthesizer
from run_experiment import SCALES

N_VARIANTS = 6 if cm.HAVE_LEIDEN else 5
COLUMNS = ["scale", "seed", "noise", "variant", "segments", "E_total", "n_noise", "n_twins", "n_upper_horizontal",
           "n_nvr_controller", "E_policy", "FB", "FBR", "wLMI_reduction", "PCR", "E_policy_r1all", "FB_r1all",
           "FBR_r1all", "wLMI_reduction_r1all", "PCR_r1all", "twins_kept", "upper_horizontal_kept",
           "nvr_controller_kept", "wLMI_reduction_upper_restored", "wLMI_reduction_twins_restored",
           "wLMI_reduction_repaired", "cameras_reaching_controller", "controllers_per_camera", "actuators_per_camera",
           "video_share_of_wLMI", "cameras_reaching_controller_r1all", "video_share_of_wLMI_r1all"]

ROLES = {"C1": "camera", "C2": "camera", "N1": "nvr", "K1": "controller", "K2": "controller", "A1": "actuator",
         "A2": "actuator", "S1": "sensor", "S2": "sensor", "H1": "hub", "H2": "hub", "G1": "gateway", "CL1": "cloud"}
CORE = [("C1", "N1", "RTSP", 554), ("C2", "N1", "RTSP", 554), ("K1", "A1", "CoAP", 5683), ("K2", "A2", "CoAP", 5683),
        ("S1", "H1", "MQTT", 1883), ("S2", "H2", "MQTT", 1883), ("H1", "G1", "MQTT", 1883), ("H2", "G1", "MQTT", 1883),
        ("G1", "CL1", "HTTPS", 443)]
NOISE = [("N1", "K1", "HTTP", 80),      # level-2 horizontal: the bridge from the video to the control subsystem
         ("K1", "K2", "HTTP", 80),      # level-2 horizontal
         ("H1", "H2", "HTTP", 80),      # level-2 horizontal
         ("S1", "H2", "MQTT", 1883),    # a twin: repeats the sensor -> hub pattern
         ("S1", "S2", "HTTP", 80),      # level-1 horizontal: R1 removes it under both rule sets
         ("K1", "CL1", "HTTPS", 443),   # direct cloud access: R2
         ("H1", "S1", "HTTP", 80)]      # downstream into a device that takes no commands: R4


def toy_topology():
    edges = [{"src": s, "dst": d, "proto": p, "port": q} for s, d, p, q in CORE]
    edges += [{"src": s, "dst": d, "proto": p, "port": q, "extra": 1} for s, d, p, q in NOISE]
    return {"nodes": [{"id": n, "role": r, "zone": 1} for n, r in ROLES.items()], "edges": edges}


def source_terms(topo, keys):
    """Per-source terms of the weighted lateral-movement index, re-derived with networkx descendants."""
    crit = {n["id"]: cm.DeviceFactory.create(role=n["role"], node_id=n["id"]).criticality for n in topo["nodes"]}
    g = nx.DiGraph()
    g.add_nodes_from(crit)
    g.add_edges_from((s, d) for s, d, _, _ in keys)
    total = sum(crit.values())
    return {u: sum(crit[v] for v in nx.descendants(g, u)) / (total - crit[u]) for u in crit}


def wlmi(topo, keys):
    return float(np.mean(list(source_terms(topo, keys).values())))


def video_share(topo, keys):
    terms = source_terms(topo, keys)
    return sum(terms[u] for u in ("C1", "C2", "N1")) / sum(terms.values())


def test_r1_at_all_levels_removes_exactly_the_upper_horizontal_links():
    topo = toy_topology()
    ps = PolicySynthesizer("unused.csv", topo_json=topo, seed=1, noise_scale=1.0, n_clusters=2)
    level = {n: cm.DeviceFactory.create(role=r, node_id=n).level for n, r in ROLES.items()}
    everything = cm.candidates_from_labels(topo, None)
    four = {cm.edge_key(e) for e in cm.prune_chain(ps, everything)}
    wide = {cm.edge_key(e) for e in rs.prune_chain_r1_all(ps, everything, level)}
    assert four == set(CORE) | set(NOISE[:4])            # R1, R2 and R4 took the last three noise edges
    assert four - wide == set(NOISE[:3]) and wide < four  # the extension takes the three level-2 horizontal ones
    assert set(CORE) <= wide                              # and no ground-truth flow


def test_process_topology_on_a_hand_built_topology(monkeypatch):
    monkeypatch.setitem(rs.K_TRUE, "small", 2)
    topo = toy_topology()
    rows = rs.process_topology("small", 7, 1.0, topo)
    by = {r["variant"]: r for r in rows}
    assert list(by) == rs.VARIANTS and all(list(r) == COLUMNS for r in rows)
    full = wlmi(topo, {cm.edge_key(e) for e in topo["edges"]})
    four, wide = set(CORE) | set(NOISE[:4]), set(CORE) | {NOISE[3]}
    po = by["pruning_only"]
    assert (po["segments"], po["E_total"], po["n_noise"], po["n_twins"]) == (0, 16, 7, 1)
    assert (po["n_upper_horizontal"], po["n_nvr_controller"]) == (3, 1)
    assert (po["E_policy"], po["E_policy_r1all"], po["FB"], po["FB_r1all"]) == (13, 10, 0, 0)
    assert po["wLMI_reduction"] == pytest.approx(1 - wlmi(topo, four) / full, abs=1e-6)
    assert po["wLMI_reduction_r1all"] == pytest.approx(1 - wlmi(topo, wide) / full, abs=1e-6)
    assert po["wLMI_reduction_r1all"] > po["wLMI_reduction"] > 0
    assert (po["twins_kept"], po["upper_horizontal_kept"], po["nvr_controller_kept"]) == (1.0, 1.0, 1.0)
    # pruning alone keeps every edge the counterfactuals would put back
    assert po["wLMI_reduction_upper_restored"] == po["wLMI_reduction_twins_restored"] == po["wLMI_reduction_repaired"] \
        == po["wLMI_reduction"]
    # through N1 -> K1 both cameras reach both controllers (K1 -> K2) and both actuators; the wider rule closes that
    assert (po["cameras_reaching_controller"], po["controllers_per_camera"], po["actuators_per_camera"]) == (1.0, 2.0, 2.0)
    assert po["cameras_reaching_controller_r1all"] == 0.0
    assert po["video_share_of_wLMI"] == pytest.approx(video_share(topo, four), abs=1e-6)
    assert po["video_share_of_wLMI_r1all"] == pytest.approx(video_share(topo, wide), abs=1e-6)
    assert po["video_share_of_wLMI"] > po["video_share_of_wLMI_r1all"] > 0
    for r in rows:
        assert r["FB_r1all"] == r["FB"] and r["FBR_r1all"] == r["FBR"]          # the extension is FBR-neutral
        assert r["E_policy_r1all"] <= r["E_policy"] and r["wLMI_reduction_r1all"] >= r["wLMI_reduction"]
        # putting edges back can only restore reachability
        for c in ("wLMI_reduction_upper_restored", "wLMI_reduction_twins_restored", "wLMI_reduction_repaired"):
            assert r[c] <= r["wLMI_reduction"] + 1e-9
        if r["FB"] == 0:
            assert r["wLMI_reduction_repaired"] == r["wLMI_reduction"]


def test_counterfactuals_of_a_partition_that_cuts_the_bridge(monkeypatch):
    """Video and control in different segments: the bridge N1 -> K1 is cut by the
    candidate layer, and putting it back gives the pruning-only reachability."""
    topo = toy_topology()
    labels = {n: (1 if n in ("K1", "K2", "A1", "A2") else 0) for n in ROLES}
    monkeypatch.setattr(rs, "spectral_labels", lambda t, seed, k: labels)
    monkeypatch.setitem(rs.K_TRUE, "small", 2)
    by = {r["variant"]: r for r in rs.process_topology("small", 7, 1.0, topo)}
    cut, po = by["hybrid"], by["pruning_only"]
    assert (cut["segments"], cut["E_policy"], cut["FB"]) == (2, 12, 0)             # only N1 -> K1 is lost
    assert (cut["upper_horizontal_kept"], cut["nvr_controller_kept"], cut["twins_kept"]) == (round(2 / 3, 6), 0.0, 1.0)
    assert cut["wLMI_reduction"] > po["wLMI_reduction"]
    assert cut["wLMI_reduction_upper_restored"] == po["wLMI_reduction"]
    assert cut["wLMI_reduction_twins_restored"] == cut["wLMI_reduction_repaired"] == cut["wLMI_reduction"]
    # no camera reaches a controller once the bridge is cut; pruning alone leaves it open
    assert (cut["cameras_reaching_controller"], cut["controllers_per_camera"], cut["actuators_per_camera"]) == (0.0, 0.0, 0.0)
    assert po["cameras_reaching_controller"] == 1.0 and cut["video_share_of_wLMI"] < po["video_share_of_wLMI"]
    # with R1 at all levels pruning alone removes the bridge too: the partition adds nothing
    assert cut["wLMI_reduction_r1all"] == po["wLMI_reduction_r1all"] and cut["E_policy_r1all"] == po["E_policy_r1all"]


def test_control_exposure_on_a_three_camera_graph():
    """C1 -> N1 -> K1 -> {K2, A1}: two controllers and an actuator; C2 -> N2 -> K2: one controller; C3: no link."""
    ids = ["C1", "C2", "C3", "N1", "N2", "K1", "K2", "A1"]
    roles = np.array(["camera", "camera", "camera", "nvr", "nvr", "controller", "controller", "actuator"])
    crit = np.array([0.3, 0.3, 0.3, 0.8, 0.8, 1.0, 1.0, 0.6])
    index = {n: i for i, n in enumerate(ids)}
    keys = {("C1", "N1", "RTSP", 554), ("C2", "N2", "RTSP", 554), ("N1", "K1", "HTTP", 80), ("N2", "K2", "HTTP", 80),
            ("K1", "K2", "HTTP", 80), ("K1", "A1", "CoAP", 5683)}
    x = rs.control_exposure(keys, index, crit, roles)
    assert x["cameras_reaching_controller"] == pytest.approx(2 / 3)
    assert x["controllers_per_camera"] == pytest.approx(1.0) and x["actuators_per_camera"] == pytest.approx(1 / 3)
    total = crit.sum()
    terms = {"C1": (0.8 + 1.0 + 1.0 + 0.6) / (total - 0.3), "C2": (0.8 + 1.0) / (total - 0.3),
             "N1": (1.0 + 1.0 + 0.6) / (total - 0.8), "N2": 1.0 / (total - 0.8), "K1": (1.0 + 0.6) / (total - 1.0)}
    video = terms["C1"] + terms["C2"] + terms["N1"] + terms["N2"]
    assert x["video_share_of_wLMI"] == pytest.approx(video / sum(terms.values()))
    empty = rs.control_exposure(set(), index, crit, roles)
    assert empty["cameras_reaching_controller"] == 0.0 and np.isnan(empty["video_share_of_wLMI"])


@pytest.fixture
def small_grid(tmp_path, monkeypatch, make_topology):
    data, out = tmp_path / "data", tmp_path / "out"
    for noise in (0.0, 2.0, 3.0):
        topo, _ = make_topology("small", 100, noise)
        path = data / "100" / "small" / (f"topology_{noise:.2f}".replace(".", "_") + ".json")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(topo))
    monkeypatch.setattr(cm, "DATA", data)
    for name, value in {"DATA": data, "OUT_DIR": out, "GRID_CSV": out / "rule_scope.csv",
                        "FRESH_CSV": out / "rule_scope_fresh.csv", "SUMMARY_CSV": out / "rule_scope_summary.csv",
                        "EXP_SCALES": {"small": SCALES["small"]}, "SEEDS": [100], "NOISE_SCALES": [0.0, 2.0, 3.0],
                        "OP_SCALES": ("small",)}.items():
        monkeypatch.setattr(rs, name, value)
    return out


def test_grid_run_matches_the_main_experiment_and_resumes(small_grid, capsys):
    rs.run(rs.GRID_CSV, rs.grid_topologies())
    df = pd.read_csv(rs.GRID_CSV)
    assert list(df.columns) == COLUMNS and len(df) == 2 * N_VARIANTS
    assert sorted(df.noise.unique()) == [2.0, 3.0]                                # the noiseless topology is skipped
    assert (df.FB_r1all == df.FB).all() and (df.E_policy_r1all <= df.E_policy).all()
    assert (df.wLMI_reduction_r1all >= df.wLMI_reduction - 1e-9).all()
    for noise in (2.0, 3.0):                                                      # the four-rule columns are the paper's rows
        reference, _ = cm.process_topology("small", 100, noise)
        ref = {r["variant"]: r for r in reference}
        for row in df[df.noise == noise].itertuples():
            assert (row.E_policy, row.FB, row.segments) == (ref[row.variant]["E_policy"], ref[row.variant]["FB"],
                                                            ref[row.variant]["n_clusters"])
            assert row.wLMI_reduction == pytest.approx(ref[row.variant]["wLMI_reduction"], abs=5.1e-5)
    out = capsys.readouterr().out
    assert out.count(": done, ") == 2 and "[resume]" not in out
    before = rs.GRID_CSV.read_bytes()
    rs.run(rs.GRID_CSV, rs.grid_topologies())
    assert rs.GRID_CSV.read_bytes() == before
    assert "[resume] 2 topologies already in rule_scope.csv" in capsys.readouterr().out


def test_fresh_run_generates_its_topologies(small_grid, capsys):
    rs.run(rs.FRESH_CSV, rs.fresh_topologies(2))
    df = pd.read_csv(rs.FRESH_CSV)
    assert len(df) == 4 * N_VARIANTS and sorted(df.seed.unique()) == [1, 2] and sorted(df.noise.unique()) == [2.0, 3.0]
    assert not rs.GRID_CSV.exists() and (df.E_total > 31).all()
    rs.run(rs.FRESH_CSV, rs.fresh_topologies(3))
    assert len(pd.read_csv(rs.FRESH_CSV)) == 6 * N_VARIANTS
    assert capsys.readouterr().out.count("small/3/") == 2


def test_summarize_hand_made_table(small_grid, capsys):
    small_grid.mkdir()
    rows = []
    for seed, noise, base in ((1, 2.0, 0.30), (2, 2.0, 0.34), (1, 3.0, 0.40), (2, 3.0, 0.36)):
        for variant, extra, extra_wide, fbr in (("pruning_only", 0.0, 0.0, 0.0), ("hybrid", 0.40, 0.03, 0.02),
                                                ("hybrid_eigengap", 0.38, 0.01, 0.04), ("louvain", 0.42, 0.05, 0.14),
                                                ("greedy", 0.41, 0.04, 0.12)):
            rows.append({"scale": "small", "seed": seed, "noise": noise, "variant": variant, "segments": 3,
                         "E_total": 100, "n_noise": 50, "n_twins": 30, "n_upper_horizontal": 4 + seed,
                         "n_nvr_controller": 3 + seed, "E_policy": 80, "FB": int(fbr * 50), "FBR": fbr,
                         "wLMI_reduction": base + extra, "PCR": 0.8, "E_policy_r1all": 75, "FB_r1all": int(fbr * 50),
                         "FBR_r1all": fbr, "wLMI_reduction_r1all": base + 0.37 + extra_wide, "PCR_r1all": 0.75,
                         "twins_kept": 1.0 if variant == "pruning_only" else 0.95,
                         "upper_horizontal_kept": 1.0 if variant == "pruning_only" else 0.1,
                         "nvr_controller_kept": 1.0 if variant == "pruning_only" else 0.0,
                         "wLMI_reduction_upper_restored": base + (extra - 0.35 if extra else 0.0),
                         "wLMI_reduction_twins_restored": base + extra - (0.01 if extra else 0.0),
                         "wLMI_reduction_repaired": base + extra - fbr / 2,
                         "cameras_reaching_controller": 0.8 if variant == "pruning_only" else 0.0,
                         "controllers_per_camera": 14.0 + seed if variant == "pruning_only" else 0.0,
                         "actuators_per_camera": 30.0 if variant == "pruning_only" else 0.0,
                         "video_share_of_wLMI": 0.6 if variant == "pruning_only" else 0.1,
                         "cameras_reaching_controller_r1all": 0.0, "video_share_of_wLMI_r1all": 0.1})
    pd.DataFrame(rows).to_csv(rs.FRESH_CSV, index=False)
    rs.summarize()
    out = capsys.readouterr().out
    s = pd.read_csv(rs.SUMMARY_CSV)
    assert list(s.columns) == ["source", "scale", "variant", "item", "mean", "ci95", "n", "unit"]
    assert set(s.source) == {"fresh"} and "=== grid" not in out

    def item(variant, name):
        [row] = s[(s.variant == variant) & (s["item"] == name)].itertuples()
        return row.mean, row.ci95, row.n

    assert item("-", "upper-level horizontal noise edges per topology")[::2] == (5.5, 4)
    assert item("-", "NVR -> controller noise edges per topology")[0] == 4.5
    assert item("-", "twins, share of the noise edges") == (0.6, 0, 4)
    assert item("pruning_only", "wLMI_reduction, four rules")[0] == 0.35
    assert item("pruning_only", "wLMI_reduction, R1 at all levels")[0] == 0.72
    # margins over pruning-only are paired: the spread of the baseline cancels
    assert item("hybrid_eigengap", "margin over pruning-only, four rules") == (38, 0, 4)
    assert item("hybrid_eigengap", "margin over pruning-only, R1 at all levels") == (1, 0, 4)
    assert item("louvain", "margin over pruning-only, R1 at all levels") == (5, 0, 4)
    assert item("hybrid", "reduction lost when upper-level horizontal edges are restored") == (35, 0, 4)
    assert item("hybrid", "reduction lost when twins are restored") == (1, 0, 4)
    assert item("louvain", "reduction lost when false blocks are restored") == (7, 0, 4)
    assert item("greedy", "NVR -> controller noise edges kept") == (0, 0, 4)
    assert item("greedy", "twins kept by the four-rule policy")[0] == 0.95 and item("greedy", "FBR")[0] == 0.12
    assert item("pruning_only", "cameras that reach a controller, four rules") == (0.8, 0, 4)
    assert item("pruning_only", "cameras that reach a controller, R1 at all levels") == (0, 0, 4)
    assert item("pruning_only", "controllers a camera reaches, four rules")[::2] == (15.5, 4)
    assert item("pruning_only", "actuators a camera reaches, four rules")[0] == 30
    assert item("pruning_only", "share of the policy's wLMI that starts at cameras and NVRs, four rules")[0] == 0.6
    assert item("louvain", "share of the policy's wLMI that starts at cameras and NVRs, R1 at all levels")[0] == 0.1
    assert "R1 at all levels removed a ground-truth flow on 0 of 20 rows" in out
    assert "--- small: operating range, 4 topologies" in out and f"[summary] {rs.SUMMARY_CSV}" in out
