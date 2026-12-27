"""
Robustness on fresh seeds (paper-2, third review round).

The main grid has three seeds per cell, which orders the methods but
estimates cell means poorly. This script repeats, on N fresh seeds
(default 1..30; the grid's 100/200/300 are not reused) and with the same
generator parameters, clustering code, pruning rules and metrics:

  (a) the eigengap selection on every noisy topology of the three scales
      (sigma = 1..5), and
  (b) the operating-range policy comparison (medium and large scales,
      sigma in {2, 3}) for the variants of the paper,

plus two controls that need no ground truth:

  * label assignment for the automatic spectral variant at the same k:
    discretize (the paper's configuration) vs k-means vs cluster_qr;
  * matched granularity: spectral clustering at the number of communities
    of Louvain's default run.

Topologies are generated in memory by TopologyGenerator and are not stored;
the run is resume-safe (one CSV row block per topology).

Usage (from the repository root):
    python src/fresh_seeds.py              # seeds 1..30
    python src/fresh_seeds.py --seeds 10   # fewer seeds
    python src/fresh_seeds.py --summary    # only rebuild the summary

Outputs (reports/comparison/):
    fresh_seeds_k.csv          one row per topology: selected k, bound, isolated devices
    fresh_seeds_policies.csv   one row per operating-range topology x variant
    fresh_seeds_summary.csv    means with 95% confidence intervals, paired differences
"""

import argparse
import contextlib
import io
import sys
import tempfile
import time
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.cluster import SpectralClustering

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))

from compare_methods import (  # noqa: E402
    OUT_DIR, K_TRUE, EXP_SCALES, HAVE_LEIDEN,
    edge_key, candidates_from_labels, prune_chain, compute_metrics, lmi_pair,
    community_labels, undirected_graph, leiden_labels, append_rows,
)
from cluster_selection import connected_adjacency, eigengap_select_k, spectral_labels  # noqa: E402
from gen_topology import TopologyGenerator        # noqa: E402
from iot_models import DeviceFactory              # noqa: E402
from policy_synthesizer import PolicySynthesizer  # noqa: E402
from segment_roles import KINDS, classify_segments  # noqa: E402

K_CSV = OUT_DIR / "fresh_seeds_k.csv"
POL_CSV = OUT_DIR / "fresh_seeds_policies.csv"
SUMMARY_CSV = OUT_DIR / "fresh_seeds_summary.csv"

GRID_SEEDS = {100, 200, 300}
SELECT_SIGMAS = (1.0, 2.0, 3.0, 4.0, 5.0)
OP_SIGMAS = (2.0, 3.0)
OP_SCALES = ("medium", "large")
MODULARITY = ["louvain", "greedy"] + (["leiden"] if HAVE_LEIDEN else [])


def fresh_seed_list(n_seeds):
    """Seeds 1..n_seeds without the seeds of the main grid."""
    return [s for s in range(1, n_seeds + 1) if s not in GRID_SEEDS]


def generate(scale, seed, sigma):
    """One topology from the paper's generator, kept in memory only."""
    cfg = EXP_SCALES[scale]
    with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
        return TopologyGenerator(
            str(Path(tmp) / "topology.json"), seed=seed,
            n_sensors=cfg["n_sensors"], n_cameras=cfg["n_cameras"], n_actuators=cfg["n_actuators"],
            n_hubs=cfg["n_hubs"], n_controllers=cfg["n_controllers"], n_nvr=cfg["n_nvr"],
            n_gateways=cfg["n_gateways"], n_cloud=cfg["n_cloud"], n_zones=cfg["n_clusters"],
            noise_scale=float(sigma),
        ).generate_topology()


def spectral_labels_assign(topo, seed, n_clusters, assign):
    """cluster_selection.spectral_labels() with another label-assignment step."""
    adj, node_ids, connected = connected_adjacency(topo)
    sc = SpectralClustering(n_clusters=n_clusters, affinity="precomputed",
                            assign_labels=assign, random_state=seed)
    labels = np.arange(n_clusters, n_clusters + len(node_ids))
    labels[connected] = sc.fit_predict(adj)
    return {nid: int(label) for nid, label in zip(node_ids, labels)}


def policy_rows(scale, seed, sigma, topo, k_auto):
    node_ids = [n["id"] for n in topo["nodes"]]
    node_index = {nid: i for i, nid in enumerate(node_ids)}
    crit = np.array([DeviceFactory.create(role=n["role"], node_id=n["id"], zone=n.get("zone")).criticality
                     for n in topo["nodes"]], dtype=float)
    topo_set = {edge_key(e) for e in topo["edges"]}
    gt_set = {edge_key(e) for e in topo["edges"] if e.get("extra", 0) != 1}
    n = len(node_ids)
    lmi_full, wlmi_full = lmi_pair(n, {(node_index[s], node_index[d]) for (s, d, _, _) in topo_set}, crit)
    full_stats = {"w_total": sum(crit[node_index[d]] for (_, d, _, _) in topo_set),
                  "lmi_full": lmi_full, "wlmi_full": wlmi_full}
    ps = PolicySynthesizer("/tmp/fresh_seeds_unused.csv", topo_json=topo, seed=seed,
                           noise_scale=sigma, n_clusters=K_TRUE[scale])
    G = undirected_graph(topo)
    n_isolated = sum(1 for v in G.nodes if G.degree(v) == 0)

    lab_louvain = community_labels(nx.community.louvain_communities(G, seed=seed))
    k_matched = max(2, len(set(lab_louvain.values())) - n_isolated)
    partitions = {
        "hybrid": spectral_labels(topo, seed, K_TRUE[scale]),
        "hybrid_eigengap": spectral_labels(topo, seed, k_auto),
        "louvain": lab_louvain,
        "greedy": community_labels(nx.community.greedy_modularity_communities(G)),
        "pruning_only": None,
        "spectral_matched": spectral_labels(topo, seed, k_matched),
        "eigengap_kmeans": spectral_labels_assign(topo, seed, k_auto, "kmeans"),
        "eigengap_qr": spectral_labels_assign(topo, seed, k_auto, "cluster_qr"),
    }
    if HAVE_LEIDEN:
        partitions["leiden"] = leiden_labels(topo, seed)

    rows = []
    for variant, labels in partitions.items():
        edges = prune_chain(ps, candidates_from_labels(topo, labels))
        m = compute_metrics(edges, node_index, crit, topo_set, gt_set, full_stats)
        row = {"scale": scale, "seed": seed, "noise": sigma, "variant": variant,
               "segments": 0 if labels is None else len(set(labels.values())) - n_isolated,
               "E_total": len(topo_set), "E_policy": m["E_policy"],
               "FBR": round(m["FBR"], 6), "wLMI_reduction": round(m["wLMI_reduction"], 6),
               "PCR": round(m["PCR"], 6)}
        if labels is not None:
            kinds, _ = classify_segments(topo, labels)
            row.update({f"seg_{k}": kinds[k] for k in KINDS})
        rows.append(row)
    return rows


def run(n_seeds):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    seeds = fresh_seed_list(n_seeds)
    print(f"[fresh seeds] {len(seeds)} seeds; Leiden {'enabled' if HAVE_LEIDEN else 'not installed - skipped'}")
    done_k = set()
    if K_CSV.exists():
        prev = pd.read_csv(K_CSV)
        done_k = {(r.scale, int(r.seed), float(r.noise)) for r in prev.itertuples()}
    done_pol = set()
    if POL_CSV.exists():
        prev = pd.read_csv(POL_CSV)
        done_pol = {(r.scale, int(r.seed), float(r.noise)) for r in prev.itertuples()}
    if done_k or done_pol:
        print(f"[resume] selection rows: {len(done_k)}, policy topologies: {len(done_pol)}")

    for scale in EXP_SCALES:
        for sigma in SELECT_SIGMAS:
            for seed in seeds:
                key = (scale, seed, sigma)
                need_pol = scale in OP_SCALES and sigma in OP_SIGMAS and key not in done_pol
                if key in done_k and not need_pol:
                    continue
                t0 = time.time()
                topo = generate(scale, seed, sigma)
                k_auto, info = eigengap_select_k(topo)
                if key not in done_k:
                    G = undirected_graph(topo)
                    append_rows(K_CSV, [{
                        "scale": scale, "seed": seed, "noise": sigma, "n_devices": len(topo["nodes"]),
                        "n_isolated": sum(1 for v in G.nodes if G.degree(v) == 0),
                        "E_total": len({edge_key(e) for e in topo["edges"]}),
                        "k_true": K_TRUE[scale], "k_auto": k_auto, "k_max": info["k_max"],
                        "gap": round(info["gap"], 6)}])
                if need_pol:
                    append_rows(POL_CSV, policy_rows(scale, seed, sigma, topo, k_auto))
                    print(f"{scale}/{seed}/{sigma}: k_auto={k_auto}, policies done, {time.time() - t0:.1f}s", flush=True)
        print(f"[{scale}] selection done", flush=True)


def ci95(values):
    """Mean and half-width of a normal-approximation 95% confidence interval."""
    x = np.asarray(values, dtype=float)
    return float(x.mean()), float(1.96 * x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else 0.0


def summarize():
    out = []

    def emit(section, scale, item, mean, ci, n, unit):
        out.append({"section": section, "scale": scale, "item": item,
                    "mean": round(mean, 6), "ci95": round(ci, 6), "n": n, "unit": unit})

    ks = pd.read_csv(K_CSV)
    print(f"\n=== eigengap selection on {len(ks)} fresh topologies ===")
    for scale in EXP_SCALES:
        a = ks[ks.scale == scale]
        hits = int((a.k_auto == a.k_true).sum())
        print(f"{scale:6s} k* == k_true on {hits} of {len(a)}; "
              + "; ".join(f"s{int(s)}: k* {int(g.k_auto.min())}-{int(g.k_auto.max())} (median {g.k_auto.median():.0f})"
                          for s, g in a.groupby("noise")))
        emit("selection", scale, "k_auto == k_true (count)", hits, 0.0, len(a), "topologies")
        if scale == "large":
            for s, g in a.groupby("noise"):
                low = int((g.k_auto <= 4).sum())
                print(f"        sigma {int(s)}: k* <= 4 on {low} of {len(g)}")
                emit("selection", scale, f"k_auto <= 4 at sigma {int(s)} (count)", low, 0.0, len(g), "topologies")

    pol = pd.read_csv(POL_CSV)
    piv_f = pol.pivot_table(index=["scale", "seed", "noise"], columns="variant", values="FBR")
    piv_d = pol.pivot_table(index=["scale", "seed", "noise"], columns="variant", values="wLMI_reduction")
    piv_g = pol.pivot_table(index=["scale", "seed", "noise"], columns="variant", values="segments")
    variants = [v for v in ["pruning_only", "hybrid", "hybrid_eigengap", "spectral_matched",
                            "louvain", "greedy", "leiden", "eigengap_kmeans", "eigengap_qr"] if v in piv_f.columns]
    mods = [m for m in ("louvain", "greedy", "leiden") if m in piv_f.columns]
    for scale in OP_SCALES:
        f, d = piv_f.xs(scale, level="scale"), piv_d.xs(scale, level="scale")
        g_ = piv_g.xs(scale, level="scale")
        n = len(f)
        print(f"\n=== {scale}: operating range, {n} fresh topologies (mean +/- 95% CI) ===")
        for v in variants:
            mf, cf = ci95(f[v])
            md, cd = ci95(d[v])
            ms_, cs_ = ci95(g_[v])
            print(f"  {v:17s} FBR {mf:.3f} +/- {cf:.3f}   reduction {md:.3f} +/- {cd:.3f}   segments {ms_:.1f} +/- {cs_:.1f}")
            emit("level", scale, f"FBR {v}", mf, cf, n, "fraction")
            emit("level", scale, f"wLMI_reduction {v}", md, cd, n, "fraction")
            emit("level", scale, f"segments {v}", ms_, cs_, n, "segments")
        wins = int((f["hybrid_eigengap"] < f[mods].min(axis=1)).sum())
        print(f"  automatic spectral FBR below every modularity baseline ({', '.join(mods)}) on {wins} of {n}")
        emit("ordering", scale, "eigengap FBR < all modularity baselines (count)", wins, 0.0, n, "topologies")
        for m in mods:
            w = int((f["hybrid_eigengap"] < f[m]).sum())
            print(f"    below {m} on {w} of {n}")
            emit("ordering", scale, f"eigengap FBR < {m} (count)", w, 0.0, n, "topologies")
        w = int((f["hybrid_eigengap"] < f["hybrid"]).sum())
        t = int((f["hybrid_eigengap"] == f["hybrid"]).sum())
        print(f"    below the oracle variant on {w} of {n}, tied on {t}")
        emit("ordering", scale, "eigengap FBR < oracle (count)", w, 0.0, n, "topologies")
        emit("ordering", scale, "eigengap FBR == oracle (count)", t, 0.0, n, "topologies")
        print("  paired differences (pp):")
        pairs = [("hybrid_eigengap", "hybrid")] + [("hybrid_eigengap", m) for m in mods] \
            + [("hybrid_eigengap", "pruning_only"), ("spectral_matched", "hybrid_eigengap"),
               ("eigengap_kmeans", "hybrid_eigengap"), ("eigengap_qr", "hybrid_eigengap")]
        for a, b in pairs:
            mf, cf = ci95((f[a] - f[b]) * 100)
            md, cd = ci95((d[a] - d[b]) * 100)
            print(f"    {a} - {b}: FBR {mf:+.1f} +/- {cf:.1f}   reduction {md:+.1f} +/- {cd:.1f}")
            emit("paired", scale, f"FBR {a} - {b}", mf, cf, n, "pp")
            emit("paired", scale, f"wLMI_reduction {a} - {b}", md, cd, n, "pp")
        sd = pol[pol.scale == scale].groupby(["noise", "variant"]).wLMI_reduction.std()
        for s in OP_SIGMAS:
            cell = sd.xs(s, level="noise")
            print(f"  sigma {int(s)}: within-cell SD of the reduction {cell.min():.3f}-{cell.max():.3f} "
                  f"-> a three-seed mean has a 95% half-width of about {100 * 1.96 * cell.mean() / np.sqrt(3):.1f} pp")
            emit("spread", scale, f"within-cell SD of wLMI_reduction at sigma {int(s)} (mean over variants)",
                 float(cell.mean()), 0.0, int((pol[(pol.scale == scale) & (pol.noise == s)].seed.nunique())), "fraction")
        seg_cols = [c for c in pol.columns if c.startswith("seg_")]
        eg = pol[(pol.scale == scale) & (pol.variant == "hybrid_eigengap")]
        if seg_cols and len(eg):
            tot = eg[seg_cols].sum()
            print(f"  automatic spectral segments by kind (total over {len(eg)} topologies): "
                  + ", ".join(f"{c[4:]} {int(tot[c])}" for c in seg_cols))
            for c in seg_cols:
                emit("segments", scale, f"eigengap segments of kind {c[4:]} (total)", float(tot[c]), 0.0, len(eg), "segments")
            clean = int((eg.seg_mixed == 0).sum())
            print(f"  automatic spectral partition without a mixed segment on {clean} of {len(eg)} topologies")
            emit("segments", scale, "eigengap partitions without a mixed segment (count)", clean, 0.0, len(eg), "topologies")

        kk = ks[(ks.scale == scale) & ks.noise.isin(OP_SIGMAS)].set_index(["seed", "noise"]).k_auto
        kk = kk[kk.index.isin(f.index)]
        mode = int(kk.mode().iloc[0])
        print(f"  selected k at the operating range: {int(kk.min())}-{int(kk.max())}, most often {mode} "
              f"({int((kk == mode).sum())} of {len(kk)})")
        emit("selection", scale, f"k_auto == {mode} at the operating range (count)", int((kk == mode).sum()), 0.0, len(kk), "topologies")
        low = kk[kk <= 4].index
        emit("collapse", scale, "operating-range topologies with k_auto <= 4 (count)", len(low), 0.0, len(kk), "topologies")
        if len(low):
            fl, dl = f.loc[f.index.isin(low)], d.loc[d.index.isin(low)]
            print(f"  collapsed selection (k* <= 4) on {len(low)} of {len(kk)} operating-range topologies:")
            for v in ("hybrid_eigengap", "hybrid", "pruning_only"):
                mf, cf = ci95(fl[v])
                md, cd = ci95(dl[v])
                print(f"    {v:17s} FBR {mf:.3f} +/- {cf:.3f}   reduction {md:.3f} +/- {cd:.3f}")
                emit("collapse", scale, f"FBR {v} where k_auto <= 4", mf, cf, len(low), "fraction")
                emit("collapse", scale, f"wLMI_reduction {v} where k_auto <= 4", md, cd, len(low), "fraction")
            rest = f.index.difference(low)
            if len(rest):
                for v in ("hybrid_eigengap", "hybrid"):
                    mf, cf = ci95(f.loc[rest, v])
                    md, cd = ci95(d.loc[rest, v])
                    print(f"    elsewhere: {v:17s} FBR {mf:.3f} +/- {cf:.3f}   reduction {md:.3f} +/- {cd:.3f}")
                    emit("collapse", scale, f"FBR {v} where k_auto > 4", mf, cf, len(rest), "fraction")
                    emit("collapse", scale, f"wLMI_reduction {v} where k_auto > 4", md, cd, len(rest), "fraction")

    pd.DataFrame(out).to_csv(SUMMARY_CSV, index=False)
    print(f"\n[summary] {SUMMARY_CSV} ({len(out)} rows)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, default=30, help="number of fresh seeds (1..N), default 30")
    parser.add_argument("--summary", action="store_true", help="only rebuild the summary from the stored CSVs")
    args = parser.parse_args()
    if not args.summary:
        run(args.seeds)
    summarize()
