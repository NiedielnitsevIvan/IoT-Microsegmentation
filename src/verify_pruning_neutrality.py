"""
Verification of the FBR-neutrality lemma (paper 2, Observation/Lemma 1).

Claim: for every topology emitted by gen_topology.py, none of the four
pruning rules of PolicySynthesizer can remove a functional-core (ground
truth) edge, REGARDLESS of which candidate set the clustering layer passed
through. Hence the final FBR always equals the candidate-layer cut rate.

The proof is by cases over the five core patterns and the level function
(see the paper); this script verifies the premises and the claim itself on
every topology of the grid:

  P1  every ground-truth edge instantiates one of the five core patterns;
  P2  core level deltas are only +1 or -1: no horizontal core edge (rule 1),
      no core edge into the cloud from level < 3 (rule 2), no core edge
      skipping a level (rule 3 fires only on dst.level > src.level + 1);
  P3  the only downstream core pattern targets actuators, which accept
      commands (rule 4);
  C   prune_chain removes zero ground-truth edges from three candidate sets:
      the ground truth alone, the full topology, and ground truth plus a
      random half of the noise edges.

Usage: python src/verify_pruning_neutrality.py
"""

import json
import random
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))

from compare_methods import (  # noqa: E402
    DATA, EXP_SCALES, SEEDS, NOISE_SCALES, K_TRUE, edge_key, prune_chain,
)
from iot_models import DeviceFactory              # noqa: E402
from policy_synthesizer import PolicySynthesizer  # noqa: E402

CORE_PATTERNS = {
    ("sensor", "hub", "MQTT", 1883),
    ("hub", "gateway", "MQTT", 1883),
    ("gateway", "cloud", "HTTPS", 443),
    ("camera", "nvr", "RTSP", 554),
    ("controller", "actuator", "CoAP", 5683),
}


def check_topology(scale, seed, noise_scale):
    noise_str = f"{noise_scale:.2f}".replace(".", "_")
    topo = json.loads((DATA / str(seed) / scale / f"topology_{noise_str}.json").read_text())
    dev = {n["id"]: DeviceFactory.create(role=n["role"], node_id=n["id"], zone=n.get("zone"))
           for n in topo["nodes"]}

    gt = [e for e in topo["edges"] if e.get("extra", 0) != 1]
    noise = [e for e in topo["edges"] if e.get("extra", 0) == 1]
    problems = []

    # ---- premises -----------------------------------------------------------
    for e in gt:
        s, d = dev[e["src"]], dev[e["dst"]]
        pat = (s.role, d.role, e.get("proto"), int(e.get("port") or 0))
        if pat not in CORE_PATTERNS:
            problems.append(f"P1: core edge outside the five patterns: {pat}")
        delta = d.level - s.level
        if delta not in (1, -1):
            problems.append(f"P2: core level delta {delta} for {s.role}->{d.role}")
        if s.level == d.level and s.is_isolated_peer:
            problems.append(f"P2/rule1: horizontal core edge {s.role}->{d.role}")
        if s.level < 3 and d.role == "cloud":
            problems.append(f"P2/rule2: low-level core edge into cloud {s.role}->{d.role}")
        if d.level > s.level + 1:
            problems.append(f"P2/rule3: level-skipping core edge {s.role}->{d.role}")
        if s.level > d.level and not d.can_receive_commands:
            problems.append(f"P3/rule4: downstream core edge into command-less {d.role}")

    # ---- the claim itself, on three candidate sets --------------------------
    ps = PolicySynthesizer("/tmp/verify_neutrality_unused.csv", topo_json=topo,
                           seed=seed, noise_scale=noise_scale, n_clusters=K_TRUE[scale])
    rng = random.Random(seed)
    half_noise = rng.sample(noise, len(noise) // 2) if noise else []
    cases = {
        "gt-only": gt,
        "full-topology": topo["edges"],
        "gt+half-noise": gt + half_noise,
    }
    gt_keys = {edge_key(e) for e in gt}
    for name, candidates in cases.items():
        dedup, seen = [], set()
        for e in candidates:
            k = edge_key(e)
            if k not in seen:
                seen.add(k)
                dedup.append({"src": e["src"], "dst": e["dst"], "proto": e.get("proto"),
                              "port": int(e.get("port") or 0), "required": 1})
        kept = {edge_key(e) for e in prune_chain(ps, dedup)}
        lost = gt_keys - kept
        if lost:
            problems.append(f"C/{name}: pruning removed {len(lost)} ground-truth edges")

    return problems


def main():
    total, bad = 0, 0
    for scale in EXP_SCALES:
        for seed in SEEDS:
            for noise_scale in NOISE_SCALES:
                total += 1
                problems = check_topology(scale, seed, noise_scale)
                if problems:
                    bad += 1
                    for p in problems:
                        print(f"{scale}/{seed}/{noise_scale}: {p}")
    print(f"\n{total - bad}/{total} topologies satisfy every premise and the claim"
          + (" - LEMMA VERIFIED" if bad == 0 else f"; {bad} VIOLATIONS"))


if __name__ == "__main__":
    main()
