"""
Ablation: sensitivity of the eigengap variant to the search bound k_max.

The paper's default bounds the eigengap search by k_max = min(25, round(sqrt(n))).
This script re-runs the hybrid-eigengap variant under three bounds:

    sqrt        min(25, round(sqrt(n)))      - the paper default
    2sqrt       2 * round(sqrt(n))           - a deliberately loose bound
    unbounded   n_connected - 1              - the raw argmax over the whole spectrum

Everything else (clustering configuration, pruning, metrics) is identical to
src/compare_methods.py. One row per topology x mode goes to
reports/comparison/ablation_kmax.csv (resume-safe); the aggregated appendix
table goes to reports/comparison/ablation_kmax_aggregated.csv.

Usage (from the repository root):
    python src/ablation_kmax.py             # full grid
    python src/ablation_kmax.py large       # subset of scales
    python src/ablation_kmax.py --aggregate # only rebuild the aggregate
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))

from cluster_selection import (  # noqa: E402
    connected_adjacency, default_k_max, eigengap_select_k, spectral_labels,
)
from compare_methods import (  # noqa: E402
    DATA, OUT_DIR, K_TRUE, EXP_SCALES, SEEDS, NOISE_SCALES,
    candidates_from_labels, prune_chain, compute_metrics, lmi_pair, edge_key,
)
from iot_models import DeviceFactory              # noqa: E402
from policy_synthesizer import PolicySynthesizer  # noqa: E402

RESULTS = OUT_DIR / "ablation_kmax.csv"
AGGREGATED = OUT_DIR / "ablation_kmax_aggregated.csv"

MODES = ("sqrt", "2sqrt", "unbounded")


def mode_k_max(mode, n_total, n_connected):
    if mode == "sqrt":
        return min(default_k_max(n_total), n_connected - 1)
    if mode == "2sqrt":
        return min(2 * round(np.sqrt(n_total)), n_connected - 1)
    if mode == "unbounded":
        return n_connected - 1
    raise ValueError(mode)


def process_topology(scale, seed, noise_scale, modes):
    noise_str = f"{noise_scale:.2f}".replace(".", "_")
    topo = json.loads((DATA / str(seed) / scale / f"topology_{noise_str}.json").read_text())

    node_ids = [n["id"] for n in topo["nodes"]]
    node_index = {nid: i for i, nid in enumerate(node_ids)}
    crit = np.array([DeviceFactory.create(role=n["role"], node_id=n["id"], zone=n.get("zone")).criticality
                     for n in topo["nodes"]], dtype=float)
    topo_set = {edge_key(e) for e in topo["edges"]}
    gt_set = {edge_key(e) for e in topo["edges"] if e.get("extra", 0) != 1}

    n = len(node_ids)
    lmi_full, wlmi_full = lmi_pair(n, {(node_index[s], node_index[d]) for (s, d, _, _) in topo_set}, crit)
    full_stats = {
        "w_total": sum(crit[node_index[d]] for (_, d, _, _) in topo_set),
        "lmi_full": lmi_full,
        "wlmi_full": wlmi_full,
    }
    ps = PolicySynthesizer("/tmp/ablation_kmax_unused.csv", topo_json=topo, seed=seed,
                           noise_scale=noise_scale, n_clusters=K_TRUE[scale])

    adj_conn, _, _ = connected_adjacency(topo)
    n_connected = len(adj_conn)

    rows = []
    for mode in modes:
        k_max = mode_k_max(mode, n, n_connected)
        t0 = time.time()
        k_auto, info = eigengap_select_k(topo, k_max=k_max)
        labels = spectral_labels(topo, seed, k_auto)
        edges = prune_chain(ps, candidates_from_labels(topo, labels))
        t_total = time.time() - t0
        m = compute_metrics(edges, node_index, crit, topo_set, gt_set, full_stats)
        rows.append({
            "scale": scale, "seed": seed, "noise": noise_scale, "mode": mode,
            "k_max": k_max, "k_auto": k_auto, "k_true": K_TRUE[scale],
            "gap": round(info["gap"], 4), "time_s": round(t_total, 3),
            **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()},
        })
    return rows


def run(only_scales):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    done = {}
    if RESULTS.exists():
        prev = pd.read_csv(RESULTS)
        for r in prev.itertuples():
            done.setdefault((r.scale, int(r.seed), float(r.noise)), set()).add(r.mode)
        print(f"[resume] {len(done)} topologies already present")

    for scale in (only_scales or list(EXP_SCALES)):
        for seed in SEEDS:
            for noise_scale in NOISE_SCALES:
                have = done.get((scale, seed, noise_scale), set())
                modes = [m for m in MODES if m not in have]
                if not modes:
                    continue
                t0 = time.time()
                rows = process_topology(scale, seed, noise_scale, modes)
                pd.DataFrame(rows).to_csv(RESULTS, mode="a", header=not RESULTS.exists(), index=False)
                ks = ", ".join(f"{r['mode']}:k={r['k_auto']}(<= {r['k_max']})" for r in rows)
                print(f"{scale}/{seed}/{noise_scale}: {ks}, {time.time() - t0:.1f}s", flush=True)


def aggregate():
    df = pd.read_csv(RESULTS)
    agg = (df.groupby(["scale", "noise", "mode"])
           .agg(k_max=("k_max", "mean"), k_auto=("k_auto", "mean"),
                k_auto_min=("k_auto", "min"), k_auto_max=("k_auto", "max"),
                wLMI_reduction=("wLMI_reduction", "mean"),
                FBR=("FBR", "mean"), FBR_std=("FBR", "std"),
                PCR=("PCR", "mean"))
           .round(4).reset_index())
    order = {name: i for i, name in enumerate(EXP_SCALES)}
    agg = agg.sort_values(["scale", "noise", "mode"],
                          key=lambda c: c.map(order) if c.name == "scale" else c)
    agg.to_csv(AGGREGATED, index=False)
    print(f"[aggregate] {AGGREGATED} ({len(agg)} rows)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scales", nargs="*", default=[])
    parser.add_argument("--aggregate", action="store_true")
    args = parser.parse_args()
    unknown = [s for s in args.scales if s not in EXP_SCALES]
    if unknown:
        parser.error(f"unknown scale(s) {unknown}; choose from {list(EXP_SCALES)}")
    if args.aggregate:
        aggregate()
    else:
        run(args.scales)
        aggregate()
