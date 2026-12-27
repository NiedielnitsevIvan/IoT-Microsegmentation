"""
Functional checks for constants.py, iot_models.py and utils.py: the role and
protocol tables the generator samples from, every device class created via
DeviceFactory, and group_devices_by_role, plus the invariants they must keep
on a generated topology.

Run: python -m pytest tests/test_models.py
"""

import re

import pytest
from matplotlib.colors import is_color_like
from matplotlib.markers import MarkerStyle

from constants import (DEFAULT_SEED, REQUIRED_PATTERNS, ROLE_PAIR_NOISE_BASE, ROLE_PREFIXES_MAP,
                       ROLE_PROTOCOLS_TX, ROLES)
from iot_models import DeviceFactory, IoTDevice
from run_experiment import SCALES
from utils import group_devices_by_role

# role: class, level, criticality, is_isolated_peer, can_receive_commands, (color, marker, zorder)
EXPECTED = {
    "sensor": ("Sensor", 1, 0.4, True, False, ("tab:blue", "o", 2)),
    "camera": ("Camera", 1, 0.3, True, False, ("tab:orange", "p", 2)),
    "actuator": ("Actuator", 1, 0.6, True, True, ("tab:green", "s", 2)),
    "hub": ("Hub", 2, 0.7, False, True, ("tab:red", "D", 3)),
    "nvr": ("NVR", 2, 0.8, False, True, ("tab:brown", "v", 3)),
    "controller": ("Controller", 2, 1.0, False, True, ("tab:purple", "8", 3)),
    "gateway": ("Gateway", 3, 0.95, False, True, ("tab:pink", "h", 4)),
    "cloud": ("Cloud", 4, 0.9, False, True, ("tab:gray", "H", 5)),
}

SCALE_COUNT_KEYS = {"sensor": "n_sensors", "camera": "n_cameras", "actuator": "n_actuators",
                    "hub": "n_hubs", "controller": "n_controllers", "nvr": "n_nvr",
                    "gateway": "n_gateways", "cloud": "n_cloud"}

# gen_topology emits exactly these five as the functional core (the ground truth of
# verify_pruning_neutrality.py); the other two only fix the protocol of noise edges on their pair
CORE_PATTERNS = {("sensor", "hub", "MQTT", 1883), ("hub", "gateway", "MQTT", 1883),
                 ("gateway", "cloud", "HTTPS", 443), ("camera", "nvr", "RTSP", 554),
                 ("controller", "actuator", "CoAP", 5683)}
OPTIONAL_PATTERNS = {("sensor", "gateway", "MQTT", 1883), ("controller", "cloud", "HTTPS", 443)}


def device(role):
    return DeviceFactory.create(role, "X1")


def test_default_seed():
    assert DEFAULT_SEED == 42


def test_every_table_covers_exactly_the_known_roles():
    # the order drives noise target sampling in gen_topology, so it is part of the seeded output
    assert ROLES == ["sensor", "actuator", "camera", "nvr", "controller", "hub", "gateway", "cloud"]
    assert set(ROLES) == set(EXPECTED) == set(ROLE_PROTOCOLS_TX) == set(ROLE_PREFIXES_MAP)
    assert {cls("x").role for cls in DeviceFactory.get_all_classes()} == set(ROLES)


def test_transmit_protocols_per_role():
    # gen_topology picks a noise protocol by index, so the order is part of the seeded output
    assert {r: [p for p, _ in protos] for r, protos in ROLE_PROTOCOLS_TX.items()} == {
        "sensor": ["MQTT", "HTTP", "CoAP"], "camera": ["RTSP", "HTTP"], "actuator": ["CoAP", "HTTP"],
        "hub": ["MQTT", "HTTP"], "controller": ["CoAP", "HTTP", "HTTPS"], "nvr": ["HTTP"],
        "gateway": ["MQTT", "HTTPS", "HTTP"], "cloud": ["HTTPS"]}


def test_protocol_name_always_means_the_same_port():
    ports = {}
    entries = [p for protos in ROLE_PROTOCOLS_TX.values() for p in protos]
    entries += [(proto, port) for _, _, proto, port in REQUIRED_PATTERNS]
    for proto, port in entries:
        assert ports.setdefault(proto, port) == port, proto
    assert ports == {"MQTT": 1883, "HTTP": 80, "CoAP": 5683, "RTSP": 554, "HTTPS": 443}


def test_required_patterns_use_known_roles_and_source_protocols():
    assert len({(s, d) for s, d, _, _ in REQUIRED_PATTERNS}) == len(REQUIRED_PATTERNS) == 7
    assert set(REQUIRED_PATTERNS) == CORE_PATTERNS | OPTIONAL_PATTERNS
    for src, dst, proto, port in REQUIRED_PATTERNS:
        assert (proto, port) in ROLE_PROTOCOLS_TX[src], (src, dst, proto)
        # a required flow is by definition a plausible one
        assert (src, dst) in ROLE_PAIR_NOISE_BASE, (src, dst)


def test_required_patterns_respect_pruning_rules():
    # PolicySynthesizer rules 1 and 4: no peer link between isolated devices, no commands
    # into a read-only device
    for src_role, dst_role, _, _ in REQUIRED_PATTERNS:
        src, dst = device(src_role), device(dst_role)
        assert not (src.level == dst.level and src.is_isolated_peer), (src_role, dst_role)
        assert not (src.level > dst.level and not dst.can_receive_commands), (src_role, dst_role)
    # rules 2 and 3 on the core: no level skip, no cloud access from below the gateway, so
    # pruning never blocks ground truth (premises of the FBR-neutrality lemma)
    for src_role, dst_role, _, _ in CORE_PATTERNS:
        src, dst = device(src_role), device(dst_role)
        assert abs(dst.level - src.level) == 1, (src_role, dst_role)
        assert not (src.level < 3 and dst_role == "cloud"), (src_role, dst_role)


def test_noise_table_roles_and_probabilities():
    for (src, dst), p in ROLE_PAIR_NOISE_BASE.items():
        assert src in ROLES and dst in ROLES
        assert 0 < p <= 1, (src, dst)
    assert {src for src, _ in ROLE_PAIR_NOISE_BASE} == set(ROLES)
    # "higher within plausible pairs": a core source's strongest noise target is its core destination
    for src, dst, _, _ in CORE_PATTERNS:
        weights = {d: p for (s, d), p in ROLE_PAIR_NOISE_BASE.items() if s == src}
        assert max(weights, key=weights.get) == dst, (src, weights)
    # cloud rarely initiates (the generator skips it as a noise source): one weak pair to the gateway
    assert [k for k in ROLE_PAIR_NOISE_BASE if k[0] == "cloud"] == [("cloud", "gateway")]
    assert ROLE_PAIR_NOISE_BASE[("cloud", "gateway")] < min(
        p for (s, _), p in ROLE_PAIR_NOISE_BASE.items() if s == "gateway")


def test_role_prefixes_give_unambiguous_ids():
    # IDs are prefix + counter (S1, CL1): unique alphabetic prefixes keep them unambiguous
    prefixes = list(ROLE_PREFIXES_MAP.values())
    assert len(prefixes) == len(set(prefixes))
    assert all(p.isalpha() and p.isupper() for p in prefixes)
    # the IDs are what reports and the topologies inlined in the tests refer to
    assert ROLE_PREFIXES_MAP == {"sensor": "S", "camera": "C", "actuator": "A", "hub": "H",
                                 "controller": "K", "nvr": "N", "gateway": "G", "cloud": "CL"}


@pytest.mark.parametrize("role", list(EXPECTED))
def test_factory_creates_each_role(role):
    cls_name, level, crit, isolated, commands, (color, marker, zorder) = EXPECTED[role]
    d = DeviceFactory.create(role, "N7", 3)
    assert type(d).__name__ == cls_name and isinstance(d, IoTDevice)
    assert (d.id, d.zone, d.extra_attrs) == ("N7", 3, {})
    assert d.role == role
    assert d.level == level
    assert d.criticality == pytest.approx(crit)
    assert d.is_isolated_peer is isolated
    assert d.can_receive_commands is commands
    assert d.viz_config == {"color": color, "marker": marker, "zorder": zorder}
    assert repr(d) == f"<{cls_name} id=N7 zone=3>"


def test_levels_and_isolation_follow_the_hierarchy():
    for role in ROLES:
        d = device(role)
        assert d.is_isolated_peer == (d.level == 1)
        assert d.viz_config["zorder"] == d.level + 1
        assert 0 < d.criticality <= 1
    assert {r for r in ROLES if device(r).level == 1} == {"sensor", "camera", "actuator"}
    assert max(ROLES, key=lambda r: device(r).criticality) == "controller"


def test_viz_configs_are_distinct_and_valid_for_matplotlib():
    configs = [device(r).viz_config for r in ROLES]
    assert len({c["color"] for c in configs}) == len({c["marker"] for c in configs}) == 8
    for c in configs:
        assert is_color_like(c["color"])
        MarkerStyle(c["marker"])


def test_role_and_level_are_abstract():
    with pytest.raises(TypeError, match="abstract"):
        IoTDevice("X1")
    for attrs, missing in (({"role": "probe"}, "level"), ({"level": 1}, "role")):
        with pytest.raises(TypeError, match=f"abstract method.*{missing}"):
            type("Probe", (IoTDevice,), attrs)("P1")


@pytest.mark.parametrize("level, isolated, crit", [(1, True, 0.25), (2, False, 0.5),
                                                   (3, False, 0.75), (4, False, 1.0)])
def test_base_class_defaults(level, isolated, crit):
    d = type("Probe", (IoTDevice,), {"role": "probe", "level": level})("P1")
    assert d.zone is None and d.extra_attrs == {}
    assert d.is_isolated_peer is isolated
    assert d.can_receive_commands is True
    assert d.criticality == pytest.approx(crit)
    assert d.viz_config == {"color": "tab:gray", "marker": "o", "zorder": 1}
    assert repr(d) == "<Probe id=P1 zone=None>"


def test_factory_role_is_case_insensitive():
    assert type(DeviceFactory.create("SENSOR", "S1")).__name__ == "Sensor"
    assert DeviceFactory.create("Gateway", "G1").role == "gateway"
    assert DeviceFactory.create("nVr", "N1").level == 2


def test_factory_passes_zone_and_extra_attributes():
    d = DeviceFactory.create("hub", "H1", zone=2, vendor="acme", fw=3)
    assert (d.id, d.zone, d.extra_attrs) == ("H1", 2, {"vendor": "acme", "fw": 3})
    a, b = DeviceFactory.create("hub", "H1"), DeviceFactory.create("hub", "H1")
    assert a is not b and a.zone is None
    a.extra_attrs["x"] = 1
    assert b.extra_attrs == {}


@pytest.mark.parametrize("role", ["unknown", "", "sensors", " sensor", "router"])
def test_factory_rejects_unknown_role(role):
    with pytest.raises(ValueError, match=f"^Unknown device role: {re.escape(role)}$"):
        DeviceFactory.create(role, "X1")


def test_get_all_classes_returns_a_copy():
    classes = DeviceFactory.get_all_classes()
    assert [c.__name__ for c in classes] == ["Sensor", "Actuator", "Camera", "NVR", "Controller",
                                             "Hub", "Gateway", "Cloud"]
    assert all(issubclass(c, IoTDevice) for c in classes)
    classes.clear()
    assert len(DeviceFactory.get_all_classes()) == 8


def test_group_devices_by_role():
    ids = ["S2", "C1", "S1", "H1", "S3", "C2"]
    roles = ["sensor", "camera", "sensor", "hub", "sensor", "camera"]
    grouped = group_devices_by_role([DeviceFactory.create(r, i) for r, i in zip(roles, ids)])
    assert grouped == {"sensor": ["S2", "S1", "S3"], "camera": ["C1", "C2"], "hub": ["H1"]}
    assert list(grouped) == ["sensor", "camera", "hub"]
    assert group_devices_by_role([]) == {}


def test_generated_devices_match_tables(make_topology):
    topo, _ = make_topology("small", seed=100, noise=1.0)
    devices = [DeviceFactory.create(n["role"], n["id"], n["zone"]) for n in topo["nodes"]]
    grouped = group_devices_by_role(devices)
    assert {r: len(ids) for r, ids in grouped.items()} == {
        r: SCALES["small"][k] for r, k in SCALE_COUNT_KEYS.items()}
    for role, ids in grouped.items():
        assert ids == [f"{ROLE_PREFIXES_MAP[role]}{i}" for i in range(1, len(ids) + 1)]


@pytest.mark.parametrize("noise", [1.0, 5.0])
def test_generated_edges_use_tabled_protocols_and_pairs(make_topology, noise):
    topo, _ = make_topology("small", seed=100, noise=noise)
    role = {n["id"]: n["role"] for n in topo["nodes"]}
    core = [e for e in topo["edges"] if e.get("extra") != 1]
    extra = [e for e in topo["edges"] if e.get("extra") == 1]
    assert core and extra
    for e in topo["edges"]:
        assert (e["proto"], e["port"]) in ROLE_PROTOCOLS_TX[role[e["src"]]], e
    assert {(role[e["src"]], role[e["dst"]], e["proto"], e["port"]) for e in core} == CORE_PATTERNS
    for e in extra:
        assert (role[e["src"]], role[e["dst"]]) in ROLE_PAIR_NOISE_BASE, e
