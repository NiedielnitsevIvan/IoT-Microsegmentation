"""
Resolution (granularity) sweep for the modularity baselines + matched-k spectral.

Answers the review's fairness question: the spectral variant had its search
bound studied by ablation, while the modularity baselines ran at the default
resolution gamma = 1. This script sweeps gamma for Louvain, greedy CNM and
Leiden (RBConfiguration objective; gamma = 1 coincides with modularity), and
adds a matched-granularity spectral control: spectral clustering at k equal
to Louvain's (gamma = 1) non-singleton community count.

Interpretation note for the paper: a gamma chosen by looking at FBR uses the
ground truth, which no deployment has. The sweep therefore maps the
granularity--safety trade-off of each family; the automatic eigengap
selection remains the only ground-truth-free operating point among them.

Usage (from the repository root, after compare_methods.py has run):
    python src/sweep_resolution.py            # full grid, resume-safe
    python src/sweep_resolution.py large      # subset of scales
    python src/sweep_resolution.py --aggregate

Output: reports/comparison/resolution_sweep.csv (+ _aggregated.csv)
"""

import argparse
import json
import sys
import time
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))

from compare_methods import (  # noqa: E402
    DATA, OUT_DIR, K_TRUE, EXP_SCALES, SEEDS, NOISE_SCALES, HAVE_LEIDEN,
    edge_key, candidates_from_labels, prune_chain, compute_metrics, lmi_pair,
    community_labels, undirected_graph, gt7_set,
)
from cluster_selection import spectral_labels     # noqa: E402
from iot_models import DeviceFactory              # noqa: E402
from policy_synthesizer import PolicySynthesizer  # noqa: E402

if HAVE_LEIDEN:
    import igraph as _ig
    import leidenalg as _leidenalg

RESULTS = OUT_DIR / "resolution_sweep.csv"
AGGREGATED = OUT_DIR / "resolution_sweep_aggregated.csv"

GAMMAS = (0.1, 0.2, 0.3, 0.5, 0.7, 1.0)


def leiden_gamma_labels(topo, seed, gamma):
    node_ids = [n["id"] for n in topo["nodes"]]
    idx = {nid: i for i, nid in enumerate(node_ids)}
    edges = {(min(idx[e["src"]], idx[e["dst"]]), max(idx[e["src"]], idx[e["dst"]]))
             for e in topo["edges"] if e["src"] != e["dst"]}
    g = _ig.Graph(n=len(node_ids), edges=sorted(edges))
    part = _leidenalg.find_partition(g, _leidenalg.RBConfigurationVertexPartition,
                                     resolution_parameter=gamma, seed=seed)
    return {node_ids[i]: int(m) for i, m in enumerate(part.membership)}


def process_topology(scale, seed, noise_scale, jobs):
    noise_str = f"{noise_scale:.2f}".replace(".", "_")
    topo = json.loads((DATA / str(seed) / scale / f"topology_{noise_str}.json").read_text())
    node_ids = [n["id"] for n in topo["nodes"]]
    node_index = {nid: i for i, nid in enumerate(node_ids)}
    crit = np.array([DeviceFactory.create(role=n["role"], node_id=n["id"], zone=n.get("zone")).criticality
                     for n in topo["nodes"]], dtype=float)
    topo_set = {edge_key(e) for e in topo["edges"]}
    gt_set = {edge_key(e) for e in topo["edges"] if e.get("extra", 0) != 1}
    gt7 = gt7_set(topo, gt_set)
    n = len(node_ids)
    lmi_full, wlmi_full = lmi_pair(n, {(node_index[s], node_index[d]) for (s, d, _, _) in topo_set}, crit)
    full_stats = {"w_total": sum(crit[node_index[d]] for (_, d, _, _) in topo_set),
                  "lmi_full": lmi_full, "wlmi_full": wlmi_full}
    ps = PolicySynthesizer("/tmp/sweep_unused.csv", topo_json=topo, seed=seed,
                           noise_scale=noise_scale, n_clusters=K_TRUE[scale])
    G = undirected_graph(topo)
    isolated = sum(1 for nid in G.nodes if G.degree(nid) == 0)

    def eval_labels(labels):
        edges = prune_chain(ps, candidates_from_labels(topo, labels))
        m = compute_metrics(edges, node_index, crit, topo_set, gt_set, full_stats)
        pol = {edge_key(e) for e in edges}
        return m, len(gt7 - pol) / len(gt7)

    rows, louvain_k1 = [], None
    for method, gamma in jobs:
        t0 = time.time()
        if method == "louvain":
            labels = community_labels(nx.community.louvain_communities(G, seed=seed, resolution=gamma))
        elif method == "greedy":
            labels = community_labels(nx.community.greedy_modularity_communities(G, resolution=gamma))
        elif method == "leiden":
            labels = leiden_gamma_labels(topo, seed, gamma)
        elif method == "spectral_matched":
            if louvain_k1 is None:
                base = community_labels(nx.community.louvain_communities(G, seed=seed, resolution=1.0))
                louvain_k1 = max(2, len(set(base.values())) - isolated)
            labels = spectral_labels(topo, seed, louvain_k1)
        else:
            raise ValueError(method)
        # every labeling (community and spectral alike) assigns isolated
        # devices singleton labels, so the non-singleton count subtracts them
        k_nonsing = len(set(labels.values())) - isolated
        m, fbr7 = eval_labels(labels)
        rows.append({
            "scale": scale, "seed": seed, "noise": noise_scale,
            "method": method, "gamma": gamma, "k_nonsingleton": k_nonsing,
            "FBR": m["FBR"], "FBR_gt7": round(fbr7, 4),
            "wLMI_reduction": m["wLMI_reduction"], "PCR": m["PCR"],
            "time_s": round(time.time() - t0, 3),
        })
    return rows


def run(only_scales):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("[leiden] gamma sweep enabled" if HAVE_LEIDEN else
          "[leiden] not installed - swept methods: louvain, greedy, spectral_matched")
    methods = ["louvain", "greedy"] + (["leiden"] if HAVE_LEIDEN else [])
    all_jobs = [(m, g) for m in methods for g in GAMMAS] + [("spectral_matched", 1.0)]

    done = {}
    if RESULTS.exists():
        prev = pd.read_csv(RESULTS)
        for r in prev.itertuples():
            done.setdefault((r.scale, int(r.seed), float(r.noise)), set()).add((r.method, float(r.gamma)))
        print(f"[resume] {len(done)} topologies already present")

    for scale in (only_scales or list(EXP_SCALES)):
        for seed in SEEDS:
            for noise_scale in NOISE_SCALES:
                have = done.get((scale, seed, noise_scale), set())
                jobs = [j for j in all_jobs if j not in have]
                if not jobs:
                    continue
                t0 = time.time()
                rows = process_topology(scale, seed, noise_scale, jobs)
                pd.DataFrame(rows).to_csv(RESULTS, mode="a", header=not RESULTS.exists(), index=False)
                print(f"{scale}/{seed}/{noise_scale}: {len(rows)} rows, {time.time() - t0:.1f}s", flush=True)


def aggregate():
    df = pd.read_csv(RESULTS)
    agg = (df.groupby(["scale", "noise", "method", "gamma"])
           [["k_nonsingleton", "FBR", "FBR_gt7", "wLMI_reduction", "PCR"]]
           .mean().round(4).reset_index())
    order = {name: i for i, name in enumerate(EXP_SCALES)}
    agg = agg.sort_values(["scale", "noise", "method", "gamma"],
                          key=lambda c: c.map(order) if c.name == "scale" else c)
    agg.to_csv(AGGREGATED, index=False)
    print(f"[aggregate] {AGGREGATED} ({len(agg)} rows)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scales", nargs="*", default=[])
    parser.add_argument("--aggregate", action="store_true")
    parser.add_argument("--redo", nargs="+", metavar="METHOD",
                        help="drop these methods' rows from resolution_sweep.csv first, then "
                             "recompute them (e.g. --redo spectral_matched, after the "
                             "non-singleton count fix)")
    args = parser.parse_args()
    unknown = [s for s in args.scales if s not in EXP_SCALES]
    if unknown:
        parser.error(f"unknown scale(s) {unknown}")
    if args.aggregate:
        aggregate()
    else:
        if args.redo:
            known = {"louvain", "greedy", "leiden", "spectral_matched"}
            bad = [m for m in args.redo if m not in known]
            if bad:
                parser.error(f"unknown method(s) {bad}; choose from {sorted(known)}")
            if RESULTS.exists():
                prev = pd.read_csv(RESULTS)
                drop = prev.method.isin(args.redo)
                if args.scales:  # only the scales being rerun lose their rows
                    drop &= prev.scale.isin(args.scales)
                prev[~drop].to_csv(RESULTS, index=False)
                print(f"[redo] dropped {int(drop.sum())} rows ({', '.join(args.redo)}"
                      f"{'; scales ' + ', '.join(args.scales) if args.scales else ''}); "
                      f"recomputing them")
        run(args.scales)
        aggregate()
