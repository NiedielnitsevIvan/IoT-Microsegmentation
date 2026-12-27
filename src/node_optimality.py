"""
Node-optimality control, v2 (paper-2 revision, second review round).

Question: how much of each method's functional-edge cutting is an
optimization artifact, and is the modularity objective aligned with policy
safety at all? Test: take each final partition and greedily apply
single-device moves that STRICTLY INCREASE modularity Q (gamma = 1, the
move set of Louvain's phase 1). Track Q and the candidate-layer functional
cut rate (equal to FBR by the FBR-neutrality lemma) before and after.

v2 changes, following the second adversarial review:
  * SYMMETRIC control: the spectral partitions are Q-polished too, not only
    the modularity ones - if Q-ascent raises their cut rate as well, the
    objective's gradient is misaligned with safety from any starting point.
  * leiden_converged: Leiden run to convergence (n_iterations = -1), since
    leidenalg's default of two iterations does not guarantee node
    optimality; the main experiment's 'leiden' variant keeps the library
    default and is labeled accordingly in the paper.
  * The delta-Q bookkeeping is genuinely self-tested against
    networkx.community.modularity on the initial partition of every
    topology (tolerance 1e-9), and once more after the first accepted move.
  * The printed summary reports BOTH windows: pooled sigma >= 1 and the
    operating range sigma in {2, 3}.
  * An aggregated CSV is written next to the raw one.

Usage: python src/node_optimality.py [scales...]
Outputs: reports/comparison/node_optimality.csv (+ _aggregated.csv)
"""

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
    WHITELIST_ROLES, edge_key, community_labels, undirected_graph, leiden_labels,
)
from cluster_selection import spectral_labels, eigengap_select_k  # noqa: E402

if HAVE_LEIDEN:
    import igraph as _ig
    import leidenalg as _leidenalg

RESULTS = OUT_DIR / "node_optimality.csv"
AGGREGATED = OUT_DIR / "node_optimality_aggregated.csv"
MAX_PASSES = 30

POLISHED = ("louvain", "greedy", "leiden", "leiden_converged",
            "spectral_eigengap", "spectral_oracle")


def modularity_q(G, labels, m2):
    """Q with gamma=1 over the simple undirected graph G (2m = m2)."""
    deg = dict(G.degree())
    sum_in, sum_tot = {}, {}
    for u, v in G.edges():
        if labels[u] == labels[v]:
            sum_in[labels[u]] = sum_in.get(labels[u], 0) + 1
    for nid, d in deg.items():
        sum_tot[labels[nid]] = sum_tot.get(labels[nid], 0) + d
    return sum(2 * sum_in.get(c, 0) / m2 - (sum_tot[c] / m2) ** 2 for c in sum_tot)


def nx_modularity(G, labels):
    comms = {}
    for nid, c in labels.items():
        comms.setdefault(c, set()).add(nid)
    return nx.community.modularity(G, comms.values())


def local_moves(G, labels):
    """Greedy single-node moves that strictly increase Q; returns final
    labels, number of accepted moves, and passes used."""
    labels = dict(labels)
    deg = dict(G.degree())
    m2 = sum(deg.values())
    if m2 == 0:
        return labels, 0, 0
    sum_tot = {}
    for nid, d in deg.items():
        sum_tot[labels[nid]] = sum_tot.get(labels[nid], 0) + d

    moves = 0
    for p in range(MAX_PASSES):
        changed = False
        for nid in G.nodes():
            ki = deg[nid]
            if ki == 0:
                continue
            own = labels[nid]
            links = {}
            for nb in G.neighbors(nid):
                links[labels[nb]] = links.get(labels[nb], 0) + 1
            d_own = links.get(own, 0)
            best_gain, best_c = 0.0, None
            for c, d_c in links.items():
                if c == own:
                    continue
                gain = (2 * (d_c - d_own) / m2
                        - 2 * ki * (sum_tot.get(c, 0) - (sum_tot[own] - ki)) / (m2 ** 2))
                if gain > best_gain + 1e-12:
                    best_gain, best_c = gain, c
            if best_c is not None:
                sum_tot[own] -= ki
                sum_tot[best_c] = sum_tot.get(best_c, 0) + ki
                labels[nid] = best_c
                moves += 1
                changed = True
        if not changed:
            return labels, moves, p + 1
    return labels, moves, MAX_PASSES


def leiden_converged_labels(topo, seed):
    node_ids = [n["id"] for n in topo["nodes"]]
    idx = {nid: i for i, nid in enumerate(node_ids)}
    edges = {(min(idx[e["src"]], idx[e["dst"]]), max(idx[e["src"]], idx[e["dst"]]))
             for e in topo["edges"] if e["src"] != e["dst"]}
    g = _ig.Graph(n=len(node_ids), edges=sorted(edges))
    part = _leidenalg.find_partition(g, _leidenalg.ModularityVertexPartition,
                                     seed=seed, n_iterations=-1)
    return {node_ids[i]: int(m) for i, m in enumerate(part.membership)}


def cut_rate(topo, labels, gt_set, wl_nodes):
    cut = sum(1 for (u, v, _, _) in gt_set
              if labels.get(u) != labels.get(v) and u not in wl_nodes and v not in wl_nodes)
    return cut / len(gt_set) if gt_set else 0.0


def process_topology(scale, seed, noise_scale):
    noise_str = f"{noise_scale:.2f}".replace(".", "_")
    topo = json.loads((DATA / str(seed) / scale / f"topology_{noise_str}.json").read_text())
    gt_set = {edge_key(e) for e in topo["edges"] if e.get("extra", 0) != 1}
    wl_nodes = {nd["id"] for nd in topo["nodes"] if nd["role"] in WHITELIST_ROLES}
    G = undirected_graph(topo)
    m2 = sum(d for _, d in G.degree())

    partitions = {
        "louvain": community_labels(nx.community.louvain_communities(G, seed=seed)),
        "greedy": community_labels(nx.community.greedy_modularity_communities(G)),
    }
    if HAVE_LEIDEN:
        partitions["leiden"] = leiden_labels(topo, seed)
        partitions["leiden_converged"] = leiden_converged_labels(topo, seed)
    k_auto, _ = eigengap_select_k(topo)
    partitions["spectral_eigengap"] = spectral_labels(topo, seed, k_auto)
    partitions["spectral_oracle"] = spectral_labels(topo, seed, K_TRUE[scale])

    rows, checked_move = [], False
    for method, labels in partitions.items():
        q0 = modularity_q(G, labels, m2)
        assert abs(q0 - nx_modularity(G, labels)) < 1e-9, f"Q mismatch vs networkx ({method})"
        c0 = cut_rate(topo, labels, gt_set, wl_nodes)
        new_labels, moves, passes = local_moves(G, labels)
        q1 = modularity_q(G, new_labels, m2)
        if moves and not checked_move:
            assert abs(q1 - nx_modularity(G, new_labels)) < 1e-9, "post-move Q mismatch"
            assert q1 > q0 - 1e-9, f"Q decreased: {q0} -> {q1}"
            checked_move = True
        c1 = cut_rate(topo, new_labels, gt_set, wl_nodes)
        rows.append({"scale": scale, "seed": seed, "noise": noise_scale,
                     "method": method, "Q0": round(q0, 6), "Q1": round(q1, 6),
                     "cut0": round(c0, 4), "cut1": round(c1, 4),
                     "moves": moves, "passes": passes})
    return rows


def main(only_scales):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("[leiden] converged control enabled" if HAVE_LEIDEN else
          "[leiden] not installed - leiden/leiden_converged skipped")
    done = {}
    if RESULTS.exists():
        prev = pd.read_csv(RESULTS)
        for r in prev.itertuples():
            done.setdefault((r.scale, int(r.seed), float(r.noise)), set()).add(r.method)
        print(f"[resume] {len(done)} topologies already present")
    expected = set(POLISHED if HAVE_LEIDEN else
                   [m for m in POLISHED if not m.startswith("leiden")])

    for scale in (only_scales or list(EXP_SCALES)):
        for seed in SEEDS:
            for noise_scale in NOISE_SCALES:
                have = done.get((scale, seed, noise_scale), set())
                if expected.issubset(have):
                    continue
                t0 = time.time()
                rows = [r for r in process_topology(scale, seed, noise_scale)
                        if r["method"] not in have]
                if rows:
                    pd.DataFrame(rows).to_csv(RESULTS, mode="a",
                                              header=not RESULTS.exists(), index=False)
                print(f"{scale}/{seed}/{noise_scale}: {len(rows)} rows, {time.time() - t0:.1f}s",
                      flush=True)

    df = pd.read_csv(RESULTS)
    aggs = []
    for name, flt in [("sigma>=1", df.noise > 0),
                      ("sigma in {2,3}", df.noise.isin([2.0, 3.0]))]:
        a = (df[flt].groupby(["scale", "method"])
             [["Q0", "Q1", "cut0", "cut1", "moves"]].mean().round(4).reset_index())
        a.insert(0, "window", name)
        aggs.append(a)
        print(f"\n=== node-optimality summary ({name}) ===")
        print(a.drop(columns="window").set_index(["scale", "method"]).to_string())
    pd.concat(aggs).to_csv(AGGREGATED, index=False)
    print(f"\n[aggregate] {AGGREGATED}")


if __name__ == "__main__":
    scales = [s for s in sys.argv[1:] if s in EXP_SCALES]
    main(scales)
