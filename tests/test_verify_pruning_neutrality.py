"""
Functional tests for src/verify_pruning_neutrality.py: the lemma holds on the
generated small/medium grid, every premise check fires on a hand-made
ground-truth edge that breaks it, the claim is checked on each of the three
candidate sets separately, and main() reports the verdict.

Run: python -m pytest tests/test_verify_pruning_neutrality.py
"""

import json
import runpy
import sys

import pytest

import compare_methods as cm
import verify_pruning_neutrality as vp
from run_experiment import NOISE_SCALES, SCALES, SEEDS

ROLES = {"S1": "sensor", "S2": "sensor", "C1": "camera", "A1": "actuator", "H1": "hub",
         "N1": "nvr", "K1": "controller", "G1": "gateway", "CL1": "cloud"}
CORE = [("S1", "H1", "MQTT", 1883), ("H1", "G1", "MQTT", 1883), ("G1", "CL1", "HTTPS", 443),
        ("C1", "N1", "RTSP", 554), ("K1", "A1", "CoAP", 5683)]
CASES = ("gt-only", "full-topology", "gt+half-noise")


def lost(n=1, cases=CASES):
    return [f"C/{c}: pruning removed {n} ground-truth edges" for c in cases]


def p1(*pattern):
    return f"P1: core edge outside the five patterns: {pattern}"


def topology(gt, noise=()):
    edges = [{"src": s, "dst": d, "proto": p, "port": port} for s, d, p, port in gt]
    edges += [{"src": s, "dst": d, "proto": p, "port": port, "extra": 1} for s, d, p, port in noise]
    return {"nodes": [{"id": n, "role": r, "zone": 1} for n, r in ROLES.items()], "edges": edges}


def write(data, topo, scale="small", seed=100, noise=1.0):
    path = data / str(seed) / scale / (f"topology_{noise:.2f}".replace(".", "_") + ".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(topo))


@pytest.fixture
def check(monkeypatch, tmp_path):
    monkeypatch.setattr(vp, "DATA", tmp_path)

    def run(topo):
        write(tmp_path, topo)
        return vp.check_topology("small", 100, 1.0)
    return run


@pytest.mark.parametrize("scale", ["small", "medium"])
def test_lemma_holds_on_generated_grid(monkeypatch, tmp_path, make_topology, scale):
    monkeypatch.setattr(vp, "DATA", tmp_path)
    for seed in SEEDS:
        for noise in NOISE_SCALES:
            write(tmp_path, make_topology(scale, seed, noise)[0], scale, seed, noise)
            assert vp.check_topology(scale, seed, noise) == [], (scale, seed, noise)


def test_core_patterns_pass_whatever_the_noise(check):
    # noise edges that the rules do prune: horizontal, into cloud, level jump, downstream
    noise = [("S1", "S2", "HTTP", 80), ("S1", "CL1", "HTTPS", 443), ("S1", "G1", "MQTT", 1883),
             ("G1", "S1", "MQTT", 1883), ("CL1", "C1", "HTTPS", 443)]
    assert check(topology(CORE, noise)) == []


@pytest.mark.parametrize("edge, expected", [
    (("S1", "H1", "HTTP", 80), [p1("sensor", "hub", "HTTP", 80)]),
    (("S2", "H1", "MQTT", None), [p1("sensor", "hub", "MQTT", 0)]),
    (("G1", "H1", "MQTT", 1883), [p1("gateway", "hub", "MQTT", 1883)]),   # hubs accept commands
    (("H1", "N1", "HTTP", 80), [p1("hub", "nvr", "HTTP", 80),               # level 2 may talk peer-to-peer
                                "P2: core level delta 0 for hub->nvr"]),
    (("S1", "A1", "CoAP", 5683), [p1("sensor", "actuator", "CoAP", 5683),
                                  "P2: core level delta 0 for sensor->actuator",
                                  "P2/rule1: horizontal core edge sensor->actuator", *lost()]),
    (("H1", "CL1", "HTTPS", 443), [p1("hub", "cloud", "HTTPS", 443),
                                   "P2: core level delta 2 for hub->cloud",
                                   "P2/rule2: low-level core edge into cloud hub->cloud",
                                   "P2/rule3: level-skipping core edge hub->cloud", *lost()]),
    (("H1", "S1", "MQTT", 1883), [p1("hub", "sensor", "MQTT", 1883),
                                  "P3/rule4: downstream core edge into command-less sensor", *lost()]),
])
def test_each_premise_violation_is_reported(check, edge, expected):
    assert check(topology(CORE + [edge])) == expected


SKIP = ("S1", "G1", "MQTT", 1883)  # jumps sensor -> gateway: pruned only when S1 -> H1 -> G1 exists
SKIP_PREMISES = [p1("sensor", "gateway", "MQTT", 1883), "P2: core level delta 2 for sensor->gateway",
                 "P2/rule3: level-skipping core edge sensor->gateway"]


@pytest.mark.parametrize("gt, noise, lost_in", [
    ([], [], ()),
    ([], [("H1", "G1", "MQTT", 1883)], ("full-topology",)),
    # half of two noise edges is one, and either of them completes the proxy path
    ([], [("H1", "G1", "MQTT", 1883), ("H1", "G1", "HTTP", 80)], ("full-topology", "gt+half-noise")),
    ([("H1", "G1", "MQTT", 1883)], [], CASES),
    # the five proxy edges come last: a random half of the ten picks some, the first half none
    ([], [("S2", "H1", "MQTT", p) for p in range(1, 6)] + [("H1", "G1", "MQTT", p) for p in range(1, 6)],
     ("full-topology", "gt+half-noise")),
])
def test_claim_is_checked_on_each_candidate_set(check, gt, noise, lost_in):
    topo = topology([("S1", "H1", "MQTT", 1883), SKIP] + gt, noise)
    assert check(topo) == SKIP_PREMISES + lost(cases=lost_in)


def test_lost_edges_are_counted_once(check):
    horizontal = [("S1", "S2", "MQTT", 1883), ("C1", "A1", "RTSP", 554)]
    problems = check(topology(CORE + horizontal + horizontal[:1]))
    assert [p for p in problems if p.startswith("C/")] == lost(2)


def use_grid(monkeypatch, tmp_path, seeds, noises):
    monkeypatch.setattr(vp, "DATA", tmp_path)
    monkeypatch.setattr(vp, "EXP_SCALES", {"small": SCALES["small"]})
    monkeypatch.setattr(vp, "SEEDS", list(seeds))
    monkeypatch.setattr(vp, "NOISE_SCALES", list(noises))


def test_main_reports_lemma_verified(monkeypatch, tmp_path, make_topology, capsys):
    use_grid(monkeypatch, tmp_path, (100, 200), (0.0, 1.0))
    for seed in (100, 200):
        for noise in (0.0, 1.0):
            write(tmp_path, make_topology("small", seed, noise)[0], seed=seed, noise=noise)
    capsys.readouterr()  # the generator's own output on a cold topology cache
    vp.main()
    assert capsys.readouterr().out == "\n4/4 topologies satisfy every premise and the claim - LEMMA VERIFIED\n"


def test_main_lists_violations(monkeypatch, tmp_path, make_topology, capsys):
    use_grid(monkeypatch, tmp_path, (100, 200), (1.0,))
    write(tmp_path, make_topology("small", 100, 1.0)[0])
    write(tmp_path, topology(CORE + [("H1", "S1", "MQTT", 1883)]), seed=200)
    capsys.readouterr()
    vp.main()
    problems = [p1("hub", "sensor", "MQTT", 1883),
                "P3/rule4: downstream core edge into command-less sensor", *lost()]
    assert capsys.readouterr().out.splitlines() == [f"small/200/1.0: {p}" for p in problems] + [
        "", "1/2 topologies satisfy every premise and the claim; 1 VIOLATIONS"]


def test_script_entry_point_runs_main(monkeypatch, tmp_path, src_dir, capsys):
    # a fresh module run reads the grid from compare_methods
    monkeypatch.setattr(sys, "path", sys.path[:])
    monkeypatch.setattr(cm, "DATA", tmp_path)
    monkeypatch.setattr(cm, "EXP_SCALES", {"small": SCALES["small"]})
    monkeypatch.setattr(cm, "SEEDS", [100])
    monkeypatch.setattr(cm, "NOISE_SCALES", [1.0])
    write(tmp_path, topology(CORE))
    runpy.run_path(str(src_dir / "verify_pruning_neutrality.py"), run_name="__main__")
    assert capsys.readouterr().out == "\n1/1 topologies satisfy every premise and the claim - LEMMA VERIFIED\n"
