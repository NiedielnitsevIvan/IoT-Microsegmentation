"""
What do the segments of a partition consist of? (paper-2, third review round)

Classifies every non-singleton segment by the level-2 devices it contains:

    sensing   one or more hubs (with their sensors), no NVR, no controller
    video     one or more NVRs (with their cameras), no hub, no controller
    control   one or more controllers (with their actuators), no hub, no NVR
    mixed     level-2 devices of more than one kind
    other     no level-2 device at all (leaf devices, or backbone devices, only)

Gateways and the cloud are exempt from the candidate layer, so where they sit
does not affect the policy: they count towards a segment's size but not
towards its kind or its zone statistics. Isolated devices are singleton
segments by convention and are not counted.

For the automatic spectral variant on the grid this shows that the eigengap
selects functional subsystems (hub stars, the video and the control
subsystem), not administrative zones - Sections 6.3 and 7.3 of the paper.

Usage:   python src/segment_roles.py
Output:  reports/comparison/segment_roles.csv + printed summary
"""

import json
import sys
from collections import Counter
from pathlib import Path

import networkx as nx
import pandas as pd

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))

from compare_methods import (  # noqa: E402
    DATA, OUT_DIR, K_TRUE, EXP_SCALES, SEEDS, NOISE_SCALES, HAVE_LEIDEN,
    community_labels, undirected_graph, leiden_labels,
)
from cluster_selection import spectral_labels, eigengap_select_k  # noqa: E402

RESULTS = OUT_DIR / "segment_roles.csv"
KINDS = ("sensing", "video", "control", "mixed", "other")


def classify_segments(topo, labels):
    """Returns (Counter of segment kinds, list of per-segment dicts).
    Isolated devices (singleton segments by convention) are skipped."""
    role = {n["id"]: n["role"].lower() for n in topo["nodes"]}
    zone = {n["id"]: n.get("zone") for n in topo["nodes"]}
    linked = set()
    for e in topo["edges"]:
        if e["src"] != e["dst"]:
            linked.add(e["src"])
            linked.add(e["dst"])
    segs = {}
    for nid, lab in labels.items():
        if nid in linked:
            segs.setdefault(lab, []).append(nid)
    kinds, detail = Counter(), []
    for members in segs.values():
        rc = Counter(role[m] for m in members)
        hubs, nvrs, ctls = rc["hub"], rc["nvr"], rc["controller"]
        present = sum(1 for x in (hubs, nvrs, ctls) if x > 0)
        if present > 1:
            kind = "mixed"
        elif hubs:
            kind = "sensing"
        elif nvrs:
            kind = "video"
        elif ctls:
            kind = "control"
        else:
            kind = "other"
        kinds[kind] += 1
        zc = Counter(zone[m] for m in members if role[m] not in ("gateway", "cloud"))
        detail.append({"kind": kind, "size": len(members), "hubs": hubs, "nvrs": nvrs,
                       "controllers": ctls, "sensors": rc["sensor"], "cameras": rc["camera"],
                       "actuators": rc["actuator"], "zones": len(zc),
                       "top_zone_share": round(max(zc.values()) / sum(zc.values()), 3) if zc else 0.0})
    return kinds, detail


def process_topology(scale, seed, noise_scale):
    noise_str = f"{noise_scale:.2f}".replace(".", "_")
    topo = json.loads((DATA / str(seed) / scale / f"topology_{noise_str}.json").read_text())
    G = undirected_graph(topo)
    k_auto, _ = eigengap_select_k(topo)
    partitions = {
        "spectral_eigengap": spectral_labels(topo, seed, k_auto),
        "spectral_oracle": spectral_labels(topo, seed, K_TRUE[scale]),
        "louvain": community_labels(nx.community.louvain_communities(G, seed=seed)),
        "greedy": community_labels(nx.community.greedy_modularity_communities(G)),
    }
    if HAVE_LEIDEN:
        partitions["leiden"] = leiden_labels(topo, seed)
    n_role = Counter(n["role"].lower() for n in topo["nodes"])
    rows = []
    for method, labels in partitions.items():
        kinds, detail = classify_segments(topo, labels)
        one_hub = sum(1 for d in detail if d["kind"] == "sensing" and d["hubs"] == 1)
        rows.append({
            "scale": scale, "seed": seed, "noise": noise_scale, "method": method,
            "segments": sum(kinds.values()),
            **{f"seg_{k}": kinds[k] for k in KINDS},
            "sensing_one_hub": one_hub,
            "n_hubs": n_role["hub"], "n_nvrs": n_role["nvr"], "n_controllers": n_role["controller"],
            "mean_top_zone_share": round(sum(d["top_zone_share"] for d in detail) / len(detail), 3) if detail else 0.0,
        })
    return rows


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for scale in EXP_SCALES:
        for seed in SEEDS:
            for noise_scale in NOISE_SCALES:
                if noise_scale == 0.0:
                    continue
                rows += process_topology(scale, seed, noise_scale)
                print(f"{scale}/{seed}/{noise_scale}: done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS, index=False)
    print(f"\n[written] {RESULTS} ({len(df)} rows)")

    op = df[df.noise.isin([2.0, 3.0])]
    print("\n=== segment kinds at the operating noise (sigma in {2,3}); totals over 6 topologies per scale ===")
    cols = ["segments"] + [f"seg_{k}" for k in KINDS] + ["sensing_one_hub"]
    print(op.groupby(["scale", "method"])[cols].sum().to_string())
    print("\n=== automatic spectral variant, per topology (sigma in {2,3}) ===")
    eg = op[op.method == "spectral_eigengap"]
    print(eg[["scale", "seed", "noise", "segments"] + [f"seg_{k}" for k in KINDS]
             + ["sensing_one_hub", "n_hubs", "mean_top_zone_share"]].to_string(index=False))
    print("\n=== share of 'mixed' segments over all noisy topologies ===")
    a = df.groupby(["scale", "method"])[["segments", "seg_mixed"]].sum()
    a["mixed_share"] = (a.seg_mixed / a.segments).round(3)
    print(a.to_string())


if __name__ == "__main__":
    main()
