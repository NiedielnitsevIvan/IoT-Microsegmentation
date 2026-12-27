"""
Functional tests for gen_topology.TopologyGenerator: device roster and zones,
the functional core, noise edges (role pairs, protocols, degree caps, zone
affinity, preferential attachment) and the JSON output.

Run: python -m pytest tests/test_gen_topology.py
"""

import json
from collections import Counter, defaultdict

import pytest
from numpy.random import default_rng

from constants import DEFAULT_SEED, REQUIRED_PATTERNS, ROLE_PAIR_NOISE_BASE, ROLE_PROTOCOLS_TX
from gen_topology import TopologyGenerator

NO_DEVICES = dict(n_sensors=0, n_cameras=0, n_actuators=0, n_hubs=0, n_controllers=0,
                  n_nvr=0, n_gateways=0, n_cloud=0)
CANONICAL = {(src, dst): (proto, port) for src, dst, proto, port in REQUIRED_PATTERNS}
UPLINK = {"sensor": "hub", "hub": "gateway", "camera": "nvr"}


def generate(tmp_path, **kwargs):
    """Topology with only the devices named in kwargs (every other count is 0)."""
    params = {**NO_DEVICES, "seed": 1, **kwargs}
    return TopologyGenerator(str(tmp_path / "topology.json"), **params).generate_topology()


def sensors_only(tmp_path, **kwargs):
    # 40 sensors, no other roles: every noise edge is sensor -> sensor
    return generate(tmp_path, seed=7, n_sensors=40, n_zones=2, noise_scale=40.0, **kwargs)


def key(edge):
    return edge["src"], edge["dst"], edge["proto"], edge["port"]


def core(topo):
    return {key(e) for e in topo["edges"] if "extra" not in e}


def noise(topo):
    return [e for e in topo["edges"] if "extra" in e]


def attr(topo, name):
    return {n["id"]: n[name] for n in topo["nodes"]}


def test_devices_get_role_prefixed_sequential_ids(tmp_path):
    topo = generate(tmp_path, n_sensors=3, n_cameras=2, n_actuators=1, n_hubs=2,
                    n_controllers=1, n_nvr=1, n_gateways=2, n_cloud=1)
    assert [(n["id"], n["role"]) for n in topo["nodes"]] == [
        ("S1", "sensor"), ("S2", "sensor"), ("S3", "sensor"), ("C1", "camera"), ("C2", "camera"),
        ("A1", "actuator"), ("H1", "hub"), ("H2", "hub"), ("K1", "controller"), ("N1", "nvr"),
        ("G1", "gateway"), ("G2", "gateway"), ("CL1", "cloud"),
    ]


def test_default_parameters(tmp_path):
    topo = TopologyGenerator(str(tmp_path / "t.json")).generate_topology()
    assert topo == TopologyGenerator(
        str(tmp_path / "explicit.json"), seed=DEFAULT_SEED, n_zones=4, noise_scale=1.0,
        max_extra_out_per_device=6, max_extra_in_per_device=20, zone_affinity_weight=5.0,
        preferential_attachment_power=1.2).generate_topology()
    assert Counter(attr(topo, "role").values()) == {
        "sensor": 20, "camera": 8, "actuator": 8, "hub": 3, "controller": 3,
        "nvr": 2, "gateway": 1, "cloud": 1,
    }
    zones = attr(topo, "zone")
    assert zones["CL1"] == 0
    assert {zones[n] for n in zones if n != "CL1"} == {1, 2, 3, 4}


def test_zones_span_one_to_n_zones_and_cloud_is_zone_zero(tmp_path):
    zones = attr(generate(tmp_path, n_sensors=60, n_cloud=2, n_zones=3), "zone")
    assert zones["CL1"] == zones["CL2"] == 0
    assert {zones[f"S{i}"] for i in range(1, 61)} == {1, 2, 3}


def test_json_file_matches_returned_topology(tmp_path, capsys):
    out = tmp_path / "nested" / "dir" / "topo.json"
    topo = TopologyGenerator(str(out), seed=5, n_zones=2).generate_topology()
    assert json.loads(out.read_text(encoding="utf-8")) == topo
    assert noise(topo) and core(topo)
    assert f"saved to {out}" in capsys.readouterr().out


def test_same_seed_reproduces_and_seeds_differ(tmp_path):
    a = TopologyGenerator(str(tmp_path / "a.json"), seed=11).generate_topology()
    b = TopologyGenerator(str(tmp_path / "b.json"), seed=11).generate_topology()
    c = TopologyGenerator(str(tmp_path / "c.json"), seed=12).generate_topology()
    assert a == b
    assert (tmp_path / "a.json").read_bytes() == (tmp_path / "b.json").read_bytes()
    assert attr(a, "zone") != attr(c, "zone")
    assert core(a) != core(c)
    assert {key(e) for e in noise(a)} != {key(e) for e in noise(c)}


def test_noise_free_core_in_a_single_zone(tmp_path):
    topo = generate(tmp_path, n_sensors=3, n_cameras=2, n_actuators=3, n_hubs=1, n_controllers=1,
                    n_nvr=1, n_gateways=1, n_cloud=1, n_zones=1, noise_scale=0.0)
    assert set(attr(topo, "zone").values()) == {0, 1}
    assert len(topo["edges"]) == 9 and not noise(topo)
    commands = {key(e) for e in topo["edges"] if e["src"] == "K1"}
    assert core(topo) - commands == {
        ("S1", "H1", "MQTT", 1883), ("S2", "H1", "MQTT", 1883), ("S3", "H1", "MQTT", 1883),
        ("H1", "G1", "MQTT", 1883), ("G1", "CL1", "HTTPS", 443),
        ("C1", "N1", "RTSP", 554), ("C2", "N1", "RTSP", 554),
    }
    assert len(commands) == 2
    assert {(dst, proto, port) for _, dst, proto, port in commands} <= {
        (a, "CoAP", 5683) for a in ("A1", "A2", "A3")}


def test_every_gateway_uplinks_to_every_cloud(tmp_path):
    topo = generate(tmp_path, n_gateways=2, n_cloud=2, n_zones=3, noise_scale=0.0)
    assert len(topo["edges"]) == 4
    assert core(topo) == {(g, c, "HTTPS", 443) for g in ("G1", "G2") for c in ("CL1", "CL2")}


def test_controller_commands_local_actuators_only(tmp_path):
    topo = generate(tmp_path, n_controllers=2, n_actuators=1, n_zones=1, noise_scale=0.0)
    assert core(topo) == {("K1", "A1", "CoAP", 5683), ("K2", "A1", "CoAP", 5683)}
    assert generate(tmp_path, n_controllers=2, noise_scale=0.0)["edges"] == []
    topo = generate(tmp_path, n_controllers=2, n_actuators=2, n_zones=2, noise_scale=0.0)
    assert attr(topo, "zone") == {"A1": 1, "A2": 2, "K1": 2, "K2": 2}
    assert core(topo) == {("K1", "A2", "CoAP", 5683), ("K2", "A2", "CoAP", 5683)}


def test_targets_fall_back_to_other_zones(tmp_path):
    topo = generate(tmp_path, n_sensors=10, n_cameras=5, n_hubs=1, n_nvr=1, n_zones=4,
                    noise_scale=0.0)
    zones = attr(topo, "zone")
    assert {zones[f"S{i}"] for i in range(1, 11)} - {zones["H1"]}
    assert {zones[f"C{i}"] for i in range(1, 6)} - {zones["N1"]}
    assert core(topo) == ({(f"S{i}", "H1", "MQTT", 1883) for i in range(1, 11)}
                          | {(f"C{i}", "N1", "RTSP", 554) for i in range(1, 6)})


def test_targets_are_drawn_from_every_eligible_device(tmp_path):
    # one zone: all three hubs are local; 30 zones: most cameras have no local NVR
    assert {e["dst"] for e in generate(tmp_path, n_sensors=12, n_hubs=3, n_zones=1,
                                       noise_scale=0.0)["edges"]} == {"H1", "H2", "H3"}
    topo = generate(tmp_path, n_cameras=12, n_nvr=3, n_zones=30, noise_scale=0.0)
    zone = attr(topo, "zone")
    nvr_zones = {zone[n] for n in ("N1", "N2", "N3")}
    fallback = {e["dst"] for e in topo["edges"] if zone[e["src"]] not in nvr_zones}
    assert fallback == {"N1", "N2", "N3"}


def test_missing_target_roles_leave_sources_without_core_edges(tmp_path):
    # hubs without a gateway, cameras without an NVR, controllers without actuators
    counts = dict(n_sensors=3, n_cameras=2, n_hubs=1, n_controllers=2, n_zones=1)
    only_sensors = {(f"S{i}", "H1", "MQTT", 1883) for i in (1, 2, 3)}
    assert core(generate(tmp_path, noise_scale=0.0, **counts)) == only_sensors
    topo = generate(tmp_path, noise_scale=5.0, **counts)
    role = attr(topo, "role")
    assert core(topo) == only_sensors and noise(topo)
    assert {(role[e["src"]], role[e["dst"]]) for e in noise(topo)} <= {
        ("sensor", "sensor"), ("sensor", "camera"), ("sensor", "hub"), ("camera", "camera"),
        ("camera", "sensor"), ("hub", "hub"), ("hub", "sensor"), ("controller", "controller")}


@pytest.mark.parametrize("scale, seed, sigma", [
    ("small", 200, 0.0), ("medium", 200, 0.0), ("medium", 300, 2.0)])
def test_functional_core_patterns(make_topology, scale, seed, sigma):
    topo, _ = make_topology(scale, seed, sigma)
    role, zone = attr(topo, "role"), attr(topo, "zone")
    by_role = defaultdict(list)
    for dev, r in role.items():
        by_role[r].append(dev)
    out = defaultdict(list)
    for e in topo["edges"]:
        if "extra" not in e:
            out[e["src"]].append(e)

    for dev, r in role.items():
        edges = out[dev]
        if r in UPLINK:
            target = UPLINK[r]
            [e] = edges
            assert role[e["dst"]] == target and (e["proto"], e["port"]) == CANONICAL[(r, target)]
            if any(zone[t] == zone[dev] for t in by_role[target]):
                assert zone[e["dst"]] == zone[dev]
        elif r == "gateway":
            assert sorted(e["dst"] for e in edges) == sorted(by_role["cloud"])
            assert {(e["proto"], e["port"]) for e in edges} == {("HTTPS", 443)}
        elif r == "controller":
            local = {a for a in by_role["actuator"] if zone[a] == zone[dev]}
            dsts = [e["dst"] for e in edges]
            assert len(set(dsts)) == len(dsts) == min(2, len(local))
            assert set(dsts) <= local
            assert all((e["proto"], e["port"]) == ("CoAP", 5683) for e in edges)
        else:
            assert edges == []


def test_core_is_identical_across_noise_scales(make_topology):
    base, _ = make_topology("small", 100, 0.0)
    assert not noise(base)
    for sigma in (1.0, 3.0):
        topo, _ = make_topology("small", 100, sigma)
        assert topo["nodes"] == base["nodes"]
        assert [e for e in topo["edges"] if "extra" not in e] == base["edges"]


@pytest.mark.parametrize("seed", [100, 200])
def test_noise_grows_with_noise_scale(make_topology, seed):
    counts = [len(noise(make_topology("small", seed, s)[0])) for s in (0.0, 0.5, 1.0, 2.0, 3.0, 5.0)]
    assert counts[0] == 0
    assert all(a < b for a, b in zip(counts, counts[1:])), counts


@pytest.mark.parametrize("scale, seed, sigma", [("small", 300, 5.0), ("medium", 100, 2.0)])
def test_edges_follow_role_tables_and_schema(make_topology, scale, seed, sigma):
    topo, _ = make_topology(scale, seed, sigma)
    role = attr(topo, "role")
    assert noise(topo)
    for e in topo["edges"]:
        assert type(e["src"]) is str and type(e["dst"]) is str and type(e["port"]) is int
        assert e["src"] in role and e["dst"] in role and e["src"] != e["dst"]
        if "extra" not in e:
            assert set(e) == {"src", "dst", "proto", "port"}
            continue
        assert set(e) == {"src", "dst", "proto", "port", "extra"} and e["extra"] == 1
        pair = (role[e["src"]], role[e["dst"]])
        assert pair in ROLE_PAIR_NOISE_BASE and pair[0] != "cloud"
        expected = [CANONICAL[pair]] if pair in CANONICAL else ROLE_PROTOCOLS_TX[pair[0]]
        assert (e["proto"], e["port"]) in expected
    keys = [key(e) for e in topo["edges"]]
    assert len(keys) == len(set(keys))


def test_two_sensors_saturate_all_peer_flows_without_self_loops(tmp_path):
    # the only noise target is the other sensor; each attempt draws one of the
    # three sensor protocols, duplicates are dropped
    topo = generate(tmp_path, n_sensors=2, noise_scale=40.0)
    assert {key(e) for e in noise(topo)} == {
        (src, dst, proto, port)
        for src, dst in (("S1", "S2"), ("S2", "S1"))
        for proto, port in ROLE_PROTOCOLS_TX["sensor"]}
    assert len(noise(topo)) == 6


def test_cloud_never_originates_noise(tmp_path):
    # cloud -> gateway has a base probability; at this scale it would always be accepted
    topo = generate(tmp_path, n_gateways=2, n_cloud=3, n_zones=1, noise_scale=50.0)
    role = attr(topo, "role")
    assert noise(topo)
    assert all(role[e["src"]] == "gateway" for e in noise(topo))


def test_out_budget_is_cap_times_noise_scale(tmp_path):
    params = dict(seed=3, n_zones=2)
    none = TopologyGenerator(str(tmp_path / "a.json"), noise_scale=0.9,
                             max_extra_out_per_device=1, **params).generate_topology()
    assert not noise(none)
    one = TopologyGenerator(str(tmp_path / "b.json"), noise_scale=1.0,
                            max_extra_out_per_device=1, **params).generate_topology()
    assert noise(one)
    assert max(Counter(e["src"] for e in noise(one)).values()) == 1
    assert not noise(TopologyGenerator(str(tmp_path / "c.json"), noise_scale=5.0,
                                       max_extra_out_per_device=0, **params).generate_topology())


def test_in_degree_cap_bounds_noise_fan_in(tmp_path):
    assert max(Counter(e["dst"] for e in noise(sensors_only(tmp_path))).values()) > 1
    capped = noise(sensors_only(tmp_path, max_extra_in_per_device=1))
    assert capped and max(Counter(e["dst"] for e in capped).values()) == 1
    assert not noise(sensors_only(tmp_path, max_extra_in_per_device=0))


@pytest.mark.parametrize("scale, seed, sigma", [("small", 100, 5.0), ("medium", 200, 5.0)])
def test_default_caps_on_generated_topologies(make_topology, scale, seed, sigma):
    extra = noise(make_topology(scale, seed, sigma)[0])
    assert max(Counter(e["src"] for e in extra).values()) <= int(6 * sigma)
    assert max(Counter(e["dst"] for e in extra).values()) <= 20


@pytest.mark.xfail(strict=True, reason="BUG: max_extra_in_per_device is checked against core+noise "
                                       "in-degree, so core fan-in blocks noise (medium/large hubs get none)")
def test_core_fan_in_does_not_consume_noise_in_cap(tmp_path):
    # G1 already has 2 core in-edges (H1, H2); the docstring caps *noise* in-degree,
    # and every sensor keeps trying sensor -> gateway
    topo = generate(tmp_path, seed=4, n_sensors=4, n_hubs=2, n_gateways=1, n_zones=1,
                    noise_scale=5.0, max_extra_in_per_device=2)
    assert sum(1 for e in noise(topo) if e["dst"] == "G1") == 2


def test_zone_affinity_weight_steers_noise_targets(tmp_path):
    def intra_share(weight):
        topo = sensors_only(tmp_path, zone_affinity_weight=weight, preferential_attachment_power=0.0)
        zone = attr(topo, "zone")
        return sum(zone[e["src"]] == zone[e["dst"]] for e in noise(topo)) / len(noise(topo))

    assert intra_share(0.0) == 0.0
    assert intra_share(1e9) == 1.0
    assert 0.3 < intra_share(1.0) < 0.7


def test_preferential_attachment_concentrates_fan_in(tmp_path):
    def fan_in(power):
        topo = sensors_only(tmp_path, zone_affinity_weight=1.0, preferential_attachment_power=power)
        return Counter(e["dst"] for e in noise(topo))

    uniform, rich = fan_in(0.0), fan_in(8.0)
    assert len(uniform) >= 35 and max(uniform.values()) < 20
    assert len(rich) <= 10 and max(rich.values()) == 20


def test_preferential_attachment_score_is_in_degree_plus_one_to_the_power(tmp_path):
    # S1 is the first noise source; its gateway draw sees G_loaded (in-degree 1 from
    # H1's core edge) and the other gateway (0), so P(loaded) = 2^p / (2^p + 1)
    def loaded_share(power):
        hits = []
        for seed in range(400):
            topo = generate(tmp_path, seed=seed, n_sensors=1, n_hubs=1, n_gateways=2, n_zones=1,
                            noise_scale=5.0, max_extra_out_per_device=1,
                            preferential_attachment_power=power)
            [(_, loaded, _, _)] = [e for e in core(topo) if e[0] == "H1"]
            first = [e["dst"] for e in noise(topo) if e["src"] == "S1"]
            if first:
                hits.append(first[0] == loaded)
        assert len(hits) > 300
        return sum(hits) / len(hits)

    assert loaded_share(0.0) == pytest.approx(0.5, abs=0.05)
    assert loaded_share(2.0) == pytest.approx(0.8, abs=0.05)


def test_protocol_choice_prefers_canonical_pairs():
    rng = default_rng(0)
    for (src, dst), proto in CANONICAL.items():
        assert TopologyGenerator._choose_proto_for_pair(src, dst, rng) == proto
    draws = {TopologyGenerator._choose_proto_for_pair("controller", "gateway", rng) for _ in range(100)}
    assert draws == set(ROLE_PROTOCOLS_TX["controller"])
    assert TopologyGenerator._choose_proto_for_pair("printer", "hub", rng) == ("TCP", 0)
