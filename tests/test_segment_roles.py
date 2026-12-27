"""
Functional tests for src/segment_roles.py: the classification of segments by
the aggregation devices they contain (hand-built partition), the per-topology
rows for every partition source, and the CSV written by main().

Run: python -m pytest tests/test_segment_roles.py
"""

import json
from collections import Counter

import pandas as pd
import pytest

import compare_methods as cm
import segment_roles as sr
from run_experiment import SCALES

COLUMNS = ["scale", "seed", "noise", "method", "segments", "seg_sensing", "seg_video", "seg_control",
           "seg_mixed", "seg_other", "sensing_one_hub", "n_hubs", "n_nvrs", "n_controllers",
           "mean_top_zone_share"]


def toy_topology():
    roles = {"H1": ("hub", 1), "H2": ("hub", 2), "N1": ("nvr", 1), "K1": ("controller", 2),
             "G1": ("gateway", 1), "CL1": ("cloud", 1),
             "S1": ("sensor", 1), "S2": ("sensor", 1), "S3": ("sensor", 2), "S4": ("sensor", 2),
             "C1": ("camera", 1), "C2": ("camera", 2), "A1": ("actuator", 2), "A2": ("actuator", 2),
             "X1": ("sensor", 1)}                       # X1 has no link at all
    links = [("S1", "H1"), ("S2", "H1"), ("S3", "H2"), ("S4", "H2"), ("C1", "N1"), ("C2", "N1"),
             ("K1", "A1"), ("K1", "A2"), ("H1", "G1"), ("H2", "G1"), ("G1", "CL1")]
    edges = [{"src": u, "dst": v, "proto": "MQTT", "port": 1883} for u, v in links]
    edges.append({"src": "S4", "dst": "A2", "proto": "HTTP", "port": 80, "extra": 1})
    edges.append({"src": "S1", "dst": "S1", "proto": "HTTP", "port": 80, "extra": 1})   # a self-loop is not a link
    return {"nodes": [{"id": n, "role": r, "zone": z} for n, (r, z) in roles.items()], "edges": edges}


def test_classify_segments_by_aggregation_devices():
    topo = toy_topology()
    labels = {"H1": 0, "S1": 0, "S2": 0, "G1": 0,        # one hub with its sensors (and the gateway)
              "N1": 1, "C1": 1, "C2": 1,                  # the NVR with both cameras
              "K1": 2, "A1": 2, "H2": 2, "S3": 2,         # a controller and a hub together
              "S4": 3, "A2": 3,                           # leaf devices only
              "CL1": 4,                                   # a backbone device on its own
              "X1": 5}                                    # isolated: not a segment
    kinds, detail = sr.classify_segments(topo, labels)
    assert kinds == Counter({"sensing": 1, "video": 1, "mixed": 1, "other": 2})
    assert sum(kinds.values()) == len(detail) == 5
    sensing = next(d for d in detail if d["kind"] == "sensing")
    assert (sensing["hubs"], sensing["sensors"], sensing["nvrs"], sensing["controllers"]) == (1, 2, 0, 0)
    assert (sensing["size"], sensing["zones"], sensing["top_zone_share"]) == (4, 1, 1.0)   # the gateway is not zoned in
    video = next(d for d in detail if d["kind"] == "video")
    assert (video["nvrs"], video["cameras"], video["zones"], video["top_zone_share"]) == (1, 2, 2, 0.667)
    mixed = next(d for d in detail if d["kind"] == "mixed")
    assert (mixed["hubs"], mixed["controllers"], mixed["actuators"], mixed["sensors"]) == (1, 1, 1, 1)
    others = sorted((d["size"], d["sensors"], d["actuators"]) for d in detail if d["kind"] == "other")
    assert others == [(1, 0, 0), (2, 1, 1)]


def test_classify_segments_single_kinds_and_one_segment():
    topo = toy_topology()
    linked = [n["id"] for n in topo["nodes"] if n["id"] != "X1"]
    kinds, detail = sr.classify_segments(topo, dict.fromkeys(linked + ["X1"], 0))
    assert kinds == Counter({"mixed": 1}) and detail[0]["size"] == 14       # X1 does not count
    control = {"K1": 0, "A1": 0, "A2": 0}
    rest = {n: 1 for n in linked if n not in control}
    kinds, _ = sr.classify_segments(topo, {**control, **rest, "X1": 2})
    assert kinds == Counter({"control": 1, "mixed": 1})                     # two hubs + the NVR -> mixed


@pytest.fixture
def one_scale(tmp_path, monkeypatch, make_topology):
    """Small scale, one seed, two noise levels, redirected to tmp_path."""
    data, out = tmp_path / "data", tmp_path / "out"
    for noise in (0.0, 2.0, 3.0):
        topo, _ = make_topology("small", 100, noise)
        path = data / "100" / "small" / (f"topology_{noise:.2f}".replace(".", "_") + ".json")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(topo))
    for mod in (cm, sr):
        monkeypatch.setattr(mod, "DATA", data)
        monkeypatch.setattr(mod, "OUT_DIR", out)
    monkeypatch.setattr(sr, "RESULTS", out / "segment_roles.csv")
    monkeypatch.setattr(sr, "EXP_SCALES", {"small": SCALES["small"]})
    monkeypatch.setattr(sr, "SEEDS", [100])
    monkeypatch.setattr(sr, "NOISE_SCALES", [0.0, 2.0, 3.0])
    return out


def test_process_topology_rows(one_scale):
    rows = sr.process_topology("small", 100, 2.0)
    methods = ["spectral_eigengap", "spectral_oracle", "louvain", "greedy"] + (["leiden"] if cm.HAVE_LEIDEN else [])
    assert [r["method"] for r in rows] == methods and all(list(r) == COLUMNS for r in rows)
    topo = json.loads((cm.DATA / "100" / "small" / "topology_2_00.json").read_text())
    for r in rows:
        assert (r["scale"], r["seed"], r["noise"]) == ("small", 100, 2.0)
        assert r["segments"] == sum(r[f"seg_{k}"] for k in sr.KINDS) > 0
        assert (r["n_hubs"], r["n_nvrs"], r["n_controllers"]) == (2, 1, 2)
        assert 0 <= r["sensing_one_hub"] <= r["seg_sensing"] and 0 < r["mean_top_zone_share"] <= 1
    by = {r["method"]: r for r in rows}
    # the reported count is the number of segments that hold a linked device
    g = cm.undirected_graph(topo)
    oracle = sr.spectral_labels(topo, 100, 2)
    assert by["spectral_oracle"]["segments"] == len({oracle[v] for v in g.nodes if g.degree(v) > 0}) == 2
    k_auto, _ = sr.eigengap_select_k(topo)
    assert by["spectral_eigengap"]["segments"] == k_auto
    kinds, _ = sr.classify_segments(topo, sr.spectral_labels(topo, 100, k_auto))
    assert {k: by["spectral_eigengap"][f"seg_{k}"] for k in sr.KINDS} == {k: kinds[k] for k in sr.KINDS}


def test_main_writes_one_row_per_noisy_topology_and_method(one_scale, capsys):
    sr.main()
    df = pd.read_csv(one_scale / "segment_roles.csv")
    n_methods = 5 if cm.HAVE_LEIDEN else 4
    assert list(df.columns) == COLUMNS and len(df) == 2 * n_methods
    assert sorted(df.noise.unique()) == [2.0, 3.0]                          # the noiseless topology is skipped
    assert (df.segments == df[[f"seg_{k}" for k in sr.KINDS]].sum(axis=1)).all()
    out = capsys.readouterr().out
    assert "small/100/2.0: done" in out and "small/100/0.0" not in out
    assert "segment kinds at the operating noise" in out and "[written]" in out
