"""
Mechanism breakdown behind Section 7.1, plus the GT7 shortcut-pruning shares
of Section 6.5(iii) (paper-2 revision, second review round).

For the medium and large scales at the operating noise (sigma in {2, 3}),
per clustering variant:
  * which ground-truth pattern the falsely cut flows belong to
    (only sensor->hub, camera->NVR and controller->actuator can be cut -
    the other two core patterns touch the exempt backbone);
  * the boundary-noise share: among non-exempt topology edges that cross
    segments, the fraction that are noise edges (extra = 1) - reported for
    both spectral variants (eigengap k and oracle k) and the modularity ones;
  * for every falsely cut sensor->hub uplink of a modularity partition, the
    delta-Q of moving the sensor into its hub's community (the move set of
    Louvain's phase 1): delta-Q > 0 means the cut is repairable - an
    optimizer failure; delta-Q = 0 a tie; delta-Q < 0 an objective choice -
    together with the null-model term d_u * d_v / 2|E| for those pairs.

Also, once per topology (deterministic - no clustering involved): under the
pruning-only variant, the share of each seven-pattern extra flow family
(sensor->gateway, controller->cloud) removed by the pruning layer.

Usage:   python src/false_block_breakdown.py
Output:  reports/comparison/false_block_breakdown.csv + printed summary
"""

import json
import sys
from pathlib import Path

import networkx as nx
import pandas as pd

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))

from compare_methods import (  # noqa: E402
    DATA, OUT_DIR, K_TRUE, SEEDS, HAVE_LEIDEN, WHITELIST_ROLES,
    edge_key, candidates_from_labels, prune_chain, community_labels,
    undirected_graph, leiden_labels,
)
from cluster_selection import spectral_labels, eigengap_select_k  # noqa: E402
from policy_synthesizer import PolicySynthesizer                  # noqa: E402

RESULTS = OUT_DIR / "false_block_breakdown.csv"
SCALES = ("medium", "large")
NOISES = (2.0, 3.0)
CUTTABLE = (("sensor", "hub"), ("camera", "nvr"), ("controller", "actuator"))
TOL = 1e-12


def delta_q_of_repair(G, labels, u, v):
    """delta-Q (gamma = 1) of moving u into labels[v] - the same formula as
    the node-optimality control's move generator."""
    deg = dict(G.degree())
    m2 = sum(deg.values())
    sum_tot = {}
    for nid, d in deg.items():
        sum_tot[labels[nid]] = sum_tot.get(labels[nid], 0) + d
    own, target, ku = labels[u], labels[v], deg[u]
    links = {}
    for nb in G.neighbors(u):
        links[labels[nb]] = links.get(labels[nb], 0) + 1
    d_own, d_c = links.get(own, 0), links.get(target, 0)
    return (2 * (d_c - d_own) / m2
            - 2 * ku * (sum_tot.get(target, 0) - (sum_tot[own] - ku)) / (m2 ** 2))


def process_topology(scale, seed, noise):
    noise_str = f"{noise:.2f}".replace(".", "_")
    topo = json.loads((DATA / str(seed) / scale / f"topology_{noise_str}.json").read_text())
    role = {n["id"]: n["role"].lower() for n in topo["nodes"]}
    wl = {n["id"] for n in topo["nodes"] if n["role"] in WHITELIST_ROLES}
    extra_of = {edge_key(e): e.get("extra", 0) for e in topo["edges"]}
    topo_set = set(extra_of)
    gt_set = {k for k, x in extra_of.items() if x != 1}
    G = undirected_graph(topo)
    deg = dict(G.degree())
    m2 = sum(deg.values())
    ps = PolicySynthesizer("/tmp/fbb_unused.csv", topo_json=topo, seed=seed,
                           noise_scale=noise, n_clusters=K_TRUE[scale])

    partitions = {
        "louvain": community_labels(nx.community.louvain_communities(G, seed=seed)),
        "greedy": community_labels(nx.community.greedy_modularity_communities(G)),
    }
    if HAVE_LEIDEN:
        partitions["leiden"] = leiden_labels(topo, seed)
    k_auto, _ = eigengap_select_k(topo)
    partitions["spectral_eigengap"] = spectral_labels(topo, seed, k_auto)
    partitions["spectral_oracle"] = spectral_labels(topo, seed, K_TRUE[scale])

    rows = []
    for method, labels in partitions.items():
        cut = [(u, v) for (u, v, _, _) in gt_set
               if labels.get(u) != labels.get(v) and u not in wl and v not in wl]
        pat = {p: 0 for p in CUTTABLE}
        for u, v in cut:
            pat[(role[u], role[v])] = pat.get((role[u], role[v]), 0) + 1
        cross = [k for k in topo_set
                 if labels.get(k[0]) != labels.get(k[1]) and k[0] not in wl and k[1] not in wl]
        noise_share = (sum(extra_of[k] for k in cross) / len(cross)) if cross else 0.0
        row = {"scale": scale, "seed": seed, "noise": noise, "method": method,
               "cut_gt_edges": len(cut), "boundary_edges": len(cross),
               "boundary_noise_share": round(noise_share, 4)}
        for (a, b), cnt in pat.items():
            row[f"cut_{a}_{b}"] = cnt
        uplinks = [(u, v) for u, v in cut if (role[u], role[v]) == ("sensor", "hub")]
        if not method.startswith("spectral") and uplinks:
            cats = {"repairable": 0, "tie": 0, "objective": 0}
            null_terms = []
            for u, v in uplinks:
                dq = delta_q_of_repair(G, labels, u, v)
                cats["repairable" if dq > TOL else ("tie" if dq >= -TOL else "objective")] += 1
                null_terms.append(deg[u] * deg[v] / m2)
            row.update({f"uplink_{k}": c for k, c in cats.items()})
            row["uplink_null_term_mean"] = round(sum(null_terms) / len(null_terms), 4)
        rows.append(row)

    # deterministic pruning-only GT7 shortcut analysis (no clustering)
    all_one = {n["id"]: 0 for n in topo["nodes"]}
    policy = {edge_key(e) for e in prune_chain(ps, candidates_from_labels(topo, all_one))}
    for a, b, label in (("sensor", "gateway", "sensor_gateway"),
                        ("controller", "cloud", "controller_cloud")):
        fam = [k for k in topo_set if (role[k[0]], role[k[1]]) == (a, b)]
        if fam:
            removed = sum(1 for k in fam if k not in policy)
            rows.append({"scale": scale, "seed": seed, "noise": noise,
                         "method": "pruning_only", "cut_gt_edges": removed,
                         "boundary_edges": len(fam),
                         "boundary_noise_share": round(removed / len(fam), 4),
                         "pattern": label})
    return rows


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("[leiden] enabled" if HAVE_LEIDEN else "[leiden] not installed - skipped")
    rows = []
    for scale in SCALES:
        for seed in SEEDS:
            for noise in NOISES:
                rows += process_topology(scale, seed, noise)
                print(f"{scale}/{seed}/{noise}: done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS, index=False)
    print(f"\n[written] {RESULTS} ({len(df)} rows)\n")

    fam = df[df.method != "pruning_only"].copy()
    for c in ["cut_sensor_hub", "cut_camera_nvr", "cut_controller_actuator"]:
        fam[c] = fam.get(c, 0)
    agg = fam.groupby(["scale", "method"])[
        ["cut_gt_edges", "cut_sensor_hub", "cut_camera_nvr", "cut_controller_actuator",
         "boundary_noise_share"]].sum(min_count=1)
    for c in ["cut_sensor_hub", "cut_camera_nvr", "cut_controller_actuator"]:
        agg[c + "_pct"] = (100 * agg[c] / agg.cut_gt_edges).round(1)
    agg["boundary_noise_share"] = fam.groupby(["scale", "method"]).boundary_noise_share.mean().round(3)
    print("=== cut-pattern shares and boundary noise (sigma in {2,3}) ===")
    print(agg[[c for c in agg.columns if c.endswith("_pct") or c == "boundary_noise_share"]].to_string())

    up = fam.dropna(subset=["uplink_repairable"]) if "uplink_repairable" in fam else pd.DataFrame()
    if len(up):
        u = up.groupby(["scale", "method"])[["uplink_repairable", "uplink_tie", "uplink_objective"]].sum()
        u_pct = (100 * u.div(u.sum(axis=1), axis=0)).round(1)
        u_pct["null_term_mean"] = up.groupby(["scale", "method"]).uplink_null_term_mean.mean().round(3)
        print("\n=== cut sensor->hub uplinks: delta-Q category shares (%) ===")
        print(u_pct.to_string())

    po = df[df.method == "pruning_only"]
    if len(po):
        p = po.groupby(["scale", "pattern"]).boundary_noise_share.mean().round(3)
        print("\n=== pruning-only: share of GT7 shortcut flows removed by pruning ===")
        print(p.to_string())


if __name__ == "__main__":
    main()
