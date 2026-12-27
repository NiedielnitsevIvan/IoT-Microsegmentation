"""
Comparative experiment: clustering strategies for IoT micro-segmentation.

Compares six policy-construction variants on the same topology grid and with
the same pruning rules, so that only the candidate (clustering) layer differs:

    hybrid          spectral clustering with the ground-truth k + pruning
                    (the pipeline of the companion paper)
    hybrid_eigengap spectral clustering with k selected automatically by the
                    eigengap heuristic (src/cluster_selection.py) + pruning
    spectral_only   spectral clustering (ground-truth k), no pruning
    pruning_only    no clustering: every topology edge is a candidate + pruning
    louvain         Louvain communities + pruning
    greedy          greedy modularity (Clauset-Newman-Moore) + pruning
    leiden          Leiden communities (modularity objective) + pruning -
                    optional: enabled when the `igraph` and `leidenalg`
                    packages are installed (pip install igraph leidenalg)

For every variant it records the security metric suite (wASR, LMI/wLMI with
reductions, FB/FBR, PCR) plus partition-alignment diagnostics against the
ground-truth zones (ARI, NMI, and the share of ground-truth edges rejected
already by the candidate layer). For the eigengap variant it also stores the
inspected Laplacian spectrum of every topology.

Metrics are computed with a fast boolean-matrix reachability closure that is
bit-compatible with src/metrics.py (`--validate` cross-checks a random sample
against MetricsAnalyzer).

Prerequisite: the topology grid must exist in data/ - run
`python src/run_experiment.py` once beforehand.

Usage (from the repository root):
    python src/compare_methods.py                 # full grid, with resume
    python src/compare_methods.py large           # subset of scales
    python src/compare_methods.py --aggregate     # only (re)build the summary
    python src/compare_methods.py --validate 6    # cross-check vs MetricsAnalyzer

Outputs (reports/comparison/):
    results.csv     one row per topology x variant; n_clusters is the k given
                    to spectral clustering (isolated devices come on top as
                    singletons) and the community count, isolated devices
                    included, for louvain/greedy
    spectra.csv     leading Laplacian eigenvalues per topology
    aggregated.csv  mean/std over seeds per scale x noise x variant

Schema v2 (paper-2 revision): adds FBR_gt7/cut_gt7 (seven-pattern ground
truth sensitivity; the two extra patterns have whitelisted endpoints, so
FBR_gt7 - cut_gt7 is exactly the pruning layer's contribution), GT7,
wLMI_reduction_bidir (symmetrized-reachability threat model), and ARI_core
(agreement with the functional-core components). A v1 results.csv cannot be
resumed - move it aside and compare with src/diff_runs.py.
"""

import argparse
import json
import random
import sys
import tempfile
import time
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

try:  # optional third modularity baseline
    import igraph as _ig
    import leidenalg as _leidenalg
    HAVE_LEIDEN = True
except ImportError:
    HAVE_LEIDEN = False

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))

from cluster_selection import eigengap_select_k, spectral_labels  # noqa: E402
from iot_models import DeviceFactory        # noqa: E402
from policy_synthesizer import PolicySynthesizer  # noqa: E402
from run_experiment import SCALES as EXP_SCALES, SEEDS, NOISE_SCALES  # noqa: E402

ROOT = SRC.parent
DATA = ROOT / "data"
OUT_DIR = ROOT / "reports" / "comparison"
RESULTS = OUT_DIR / "results.csv"
SPECTRA = OUT_DIR / "spectra.csv"
AGGREGATED = OUT_DIR / "aggregated.csv"

K_TRUE = {name: cfg["n_clusters"] for name, cfg in EXP_SCALES.items()}
WHITELIST_ROLES = PolicySynthesizer.DEFAULT_WHITELIST_ROLES
N_SPECTRUM_STORED = 26
BASE_VARIANTS = ("hybrid", "hybrid_eigengap", "spectral_only",
                 "pruning_only", "louvain", "greedy")

# The two REQUIRED_PATTERNS of constants.py that the generator emits only as
# noise (never as core). GT7 = the five core patterns plus noise edges
# matching these two; both have a whitelisted endpoint, so the candidate
# layer never cuts them and FBR_gt7 - cut_gt7 isolates the pruning layer's
# contribution under the wider ground truth (sensitivity analysis, paper 2).
EXTRA_GT_PATTERNS = {
    ("sensor", "gateway", "MQTT", 1883),
    ("controller", "cloud", "HTTPS", 443),
}
SCHEMA_V2_COLUMNS = {"FBR_gt7", "cut_gt7", "wLMI_reduction_bidir", "ARI_core"}


def expected_variants():
    return set(BASE_VARIANTS) | ({"leiden"} if HAVE_LEIDEN else set())


# ---------------------------------------------------------------- helpers

def edge_key(e):
    return (e["src"], e["dst"], e.get("proto"), int(e.get("port") or 0))


def candidates_from_labels(topo, node_cluster):
    """Candidate layer: keep intra-cluster edges and edges touching a
    whitelist node - the same rule as
    PolicySynthesizer.generate_spectral_candidates()."""
    wl = {n["id"] for n in topo["nodes"] if n["role"] in WHITELIST_ROLES}
    seen, out = set(), []
    for e in topo["edges"]:
        k = edge_key(e)
        if k in seen:
            continue
        seen.add(k)
        u, v = e["src"], e["dst"]
        if node_cluster is None or node_cluster.get(u) == node_cluster.get(v) \
                or u in wl or v in wl:
            out.append({"src": u, "dst": v, "proto": e.get("proto"),
                        "port": int(e.get("port") or 0), "required": 1})
    return out


def prune_chain(ps, edges):
    edges, _ = ps.prune_horizontal_links(list(edges))
    edges, _ = ps.prune_direct_cloud_access(edges)
    edges, _ = ps.prune_transitive_jumps(edges)
    edges, _ = ps.prune_invalid_downstream(edges)
    return edges


def community_labels(communities):
    return {n: i for i, c in enumerate(communities) for n in c}


def leiden_labels(topo, seed):
    """Leiden communities with the modularity objective, so the comparison
    against Louvain/greedy is apples-to-apples. Isolated devices become
    singleton communities, matching the convention of the other variants."""
    node_ids = [n["id"] for n in topo["nodes"]]
    idx = {nid: i for i, nid in enumerate(node_ids)}
    edges = {(min(idx[e["src"]], idx[e["dst"]]), max(idx[e["src"]], idx[e["dst"]]))
             for e in topo["edges"] if e["src"] != e["dst"]}
    g = _ig.Graph(n=len(node_ids), edges=sorted(edges))
    part = _leidenalg.find_partition(g, _leidenalg.ModularityVertexPartition, seed=seed)
    return {node_ids[i]: int(m) for i, m in enumerate(part.membership)}


def undirected_graph(topo):
    g = nx.Graph()
    g.add_nodes_from(n["id"] for n in topo["nodes"])
    g.add_edges_from((e["src"], e["dst"]) for e in topo["edges"])
    return g


# ---------------------------------------------------------------- metrics

def reach_closure(n, pairs):
    """Boolean reachability (paths of length >= 1) via repeated squaring.
    The diagonal is cleared to match nx.descendants (source excluded).

    The product is taken in float32: it then runs in BLAS, about two orders
    of magnitude faster than an integer product, and it stays exact - an
    entry is a count of two-step paths, an integer of at most n, and float32
    represents every integer below 2**24 exactly. (A uint8 product would wrap
    around at 256 paths and could report a reachable pair as unreachable.)"""
    if n >= 2 ** 24:
        raise ValueError("reach_closure: the float32 product is exact only below 2**24 nodes")
    A = np.zeros((n, n), dtype=bool)
    for u, v in pairs:
        A[u, v] = True
    R = A.copy()
    while True:
        F = R.astype(np.float32)
        R2 = R | ((F @ F) > 0)
        if (R2 == R).all():
            break
        R = R2
    np.fill_diagonal(R, False)
    return R


def lmi_pair(n, pairs, crit):
    R = reach_closure(n, pairs)
    lmi = R.sum() / (n * (n - 1))
    reach_risk = R @ crit
    possible = crit.sum() - crit
    wlmi = float((reach_risk / possible).mean())
    return lmi, wlmi


def compute_metrics(policy_edges, node_index, crit, topo_set, gt_set, full_stats):
    pol_set = {edge_key(e) for e in policy_edges}
    n = len(node_index)
    lmi, wlmi = lmi_pair(n, {(node_index[s], node_index[d]) for (s, d, _, _) in pol_set}, crit)

    w_pol = sum(crit[node_index[d]] for (_, d, _, _) in pol_set)
    wasr = 1.0 - (w_pol / full_stats["w_total"]) if full_stats["w_total"] else 0.0
    fb = len(gt_set - pol_set)
    pcr = len(pol_set) / len(topo_set)
    return {
        "E_policy": len(pol_set),
        "ASR": 1.0 - pcr,
        "wASR": wasr,
        "LMI_policy": lmi,
        "wLMI_policy": wlmi,
        "LMI_reduction": 1 - lmi / full_stats["lmi_full"] if full_stats["lmi_full"] > 0 else 0.0,
        "wLMI_reduction": 1 - wlmi / full_stats["wlmi_full"] if full_stats["wlmi_full"] > 0 else 0.0,
        "FB": fb,
        "FBR": fb / len(gt_set) if gt_set else 0.0,
        "PCR": pcr,
    }


def alignment(topo, node_cluster, gt_set, core_labels=None):
    """ARI/NMI vs ground-truth zones, ARI vs the functional-core components,
    and the share of ground-truth edges the candidate layer rejects."""
    if node_cluster is None:
        return {"ARI": np.nan, "NMI": np.nan, "ARI_core": np.nan, "gt_cut_rate": 0.0}
    zones = {n["id"]: n.get("zone") for n in topo["nodes"]}
    zoned = [nid for nid, z in zones.items() if z is not None]
    ari = adjusted_rand_score([zones[nid] for nid in zoned],
                              [node_cluster.get(nid, -1) for nid in zoned])
    nmi = normalized_mutual_info_score([zones[nid] for nid in zoned],
                                       [node_cluster.get(nid, -1) for nid in zoned])
    ari_core = np.nan
    if core_labels is not None:
        ids = list(core_labels)
        ari_core = adjusted_rand_score([core_labels[nid] for nid in ids],
                                       [node_cluster.get(nid, -1) for nid in ids])
    wl = {n["id"] for n in topo["nodes"] if n["role"] in WHITELIST_ROLES}
    cut = sum(1 for (u, v, _, _) in gt_set
              if node_cluster.get(u) != node_cluster.get(v) and u not in wl and v not in wl)
    return {"ARI": round(ari, 4), "NMI": round(nmi, 4),
            "ARI_core": round(float(ari_core), 4) if ari_core == ari_core else np.nan,
            "gt_cut_rate": round(cut / len(gt_set), 4) if gt_set else 0.0}


def core_component_labels(topo, gt_set):
    """Reference partition for ARI_core: connected components of the
    (undirected) functional-core graph; devices without a core edge are
    singletons."""
    g = nx.Graph()
    g.add_nodes_from(n["id"] for n in topo["nodes"])
    g.add_edges_from((u, v) for (u, v, _, _) in gt_set)
    labels = {}
    for i, comp in enumerate(nx.connected_components(g)):
        for nid in comp:
            labels[nid] = i
    return labels


def gt7_set(topo, gt_set):
    """The seven-pattern ground truth of the sensitivity analysis."""
    role = {n["id"]: n["role"] for n in topo["nodes"]}
    extra = {edge_key(e) for e in topo["edges"] if e.get("extra", 0) == 1
             and (role[e["src"]], role[e["dst"]], e.get("proto"),
                  int(e.get("port") or 0)) in EXTRA_GT_PATTERNS}
    return gt_set | extra


def bidir_wlmi(node_index, crit, pairs):
    """wLMI over the symmetrized edge set (stateful-enforcement threat model)."""
    sym = pairs | {(b, a) for (a, b) in pairs}
    _, wlmi = lmi_pair(len(node_index), sym, crit)
    return wlmi


# ---------------------------------------------------------------- experiment

def process_topology(scale, seed, noise_scale, only_variants=None):
    """Compute result rows for one topology.

    only_variants: names to (re)compute, or None for the full set. Labels are
    computed lazily, so repairing one missing variant does not re-cluster the
    others. The spectrum row is always returned (it is cheap).
    """
    noise_str = f"{noise_scale:.2f}".replace(".", "_")
    topo = json.loads((DATA / str(seed) / scale / f"topology_{noise_str}.json").read_text())

    node_ids = [n["id"] for n in topo["nodes"]]
    node_index = {nid: i for i, nid in enumerate(node_ids)}
    crit = np.array([DeviceFactory.create(role=n["role"], node_id=n["id"], zone=n.get("zone")).criticality
                     for n in topo["nodes"]], dtype=float)
    topo_set = {edge_key(e) for e in topo["edges"]}
    gt_set = {edge_key(e) for e in topo["edges"] if e.get("extra", 0) != 1}
    gt7 = gt7_set(topo, gt_set)
    core_labels = core_component_labels(topo, gt_set)
    wl_nodes = {nd["id"] for nd in topo["nodes"] if nd["role"] in WHITELIST_ROLES}

    n = len(node_ids)
    full_pairs = {(node_index[s], node_index[d]) for (s, d, _, _) in topo_set}
    lmi_full, wlmi_full = lmi_pair(n, full_pairs, crit)
    wlmi_full_bidir = bidir_wlmi(node_index, crit, full_pairs)
    # FBR=0 ceiling: any policy that keeps the whole functional core cannot
    # exceed this symmetrized reduction (used by the threat-model sensitivity)
    core_pairs = {(node_index[s], node_index[d]) for (s, d, _, _) in gt_set}
    wlmi_core_bidir = bidir_wlmi(node_index, crit, core_pairs)
    bidir_ceiling = 1 - wlmi_core_bidir / wlmi_full_bidir if wlmi_full_bidir > 0 else 0.0
    full_stats = {
        "w_total": sum(crit[node_index[d]] for (_, d, _, _) in topo_set),
        "lmi_full": lmi_full,
        "wlmi_full": wlmi_full,
    }

    ps = PolicySynthesizer("/tmp/compare_methods_unused.csv", topo_json=topo, seed=seed,
                           noise_scale=noise_scale, n_clusters=K_TRUE[scale])

    want = expected_variants() if only_variants is None else set(only_variants)

    # ---- candidate layers (computed lazily) --------------------------------
    variants = {}

    if want & {"hybrid", "spectral_only"}:
        t0 = time.time()
        lab_oracle = spectral_labels(topo, seed, K_TRUE[scale])
        t_spectral = time.time() - t0
        if "hybrid" in want:
            variants["hybrid"] = (lab_oracle, True, K_TRUE[scale], t_spectral)
        if "spectral_only" in want:
            variants["spectral_only"] = (lab_oracle, False, K_TRUE[scale], t_spectral)

    t0 = time.time()
    k_auto, eig_info = eigengap_select_k(topo, n_spectrum=N_SPECTRUM_STORED)
    if "hybrid_eigengap" in want:
        lab_auto = spectral_labels(topo, seed, k_auto)
        variants["hybrid_eigengap"] = (lab_auto, True, k_auto, time.time() - t0)

    if "pruning_only" in want:
        variants["pruning_only"] = (None, True, 0, 0.0)

    # community counts are reported net of isolated-device singletons, so the
    # column is comparable with the spectral k (which never includes them)
    G_und = undirected_graph(topo)
    n_isolated = sum(1 for v in G_und.nodes if G_und.degree(v) == 0)

    def nonsingleton(labels):
        return len(set(labels.values())) - n_isolated

    if want & {"louvain", "greedy"}:
        if "louvain" in want:
            t0 = time.time()
            lab_louvain = community_labels(nx.community.louvain_communities(G_und, seed=seed))
            variants["louvain"] = (lab_louvain, True, nonsingleton(lab_louvain), time.time() - t0)
        if "greedy" in want:
            t0 = time.time()
            lab_greedy = community_labels(nx.community.greedy_modularity_communities(G_und))
            variants["greedy"] = (lab_greedy, True, nonsingleton(lab_greedy), time.time() - t0)

    if "leiden" in want and HAVE_LEIDEN:
        t0 = time.time()
        lab_leiden = leiden_labels(topo, seed)
        variants["leiden"] = (lab_leiden, True, nonsingleton(lab_leiden), time.time() - t0)

    rows = []
    for name, (labels, do_prune, n_clusters, t_cluster) in variants.items():
        edges = candidates_from_labels(topo, labels)
        if do_prune:
            edges = prune_chain(ps, edges)
        m = compute_metrics(edges, node_index, crit, topo_set, gt_set, full_stats)

        # ---- schema-v2 extras: GT7 sensitivity, bidirectional wLMI --------
        pol_set = {edge_key(e) for e in edges}
        fbr_gt7 = len(gt7 - pol_set) / len(gt7) if gt7 else 0.0
        if labels is None:
            cut_gt7 = 0.0
        else:
            cut_gt7 = sum(1 for (u, v, _, _) in gt7
                          if labels.get(u) != labels.get(v)
                          and u not in wl_nodes and v not in wl_nodes) / len(gt7)
        pol_pairs = {(node_index[s], node_index[d]) for (s, d, _, _) in pol_set}
        wlmi_pol_bidir = bidir_wlmi(node_index, crit, pol_pairs)
        red_bidir = 1 - wlmi_pol_bidir / wlmi_full_bidir if wlmi_full_bidir > 0 else 0.0

        rows.append({
            "scale": scale, "seed": seed, "noise": noise_scale, "variant": name,
            "n_clusters": n_clusters, "k_true": K_TRUE[scale],
            "cluster_time_s": round(t_cluster, 3),
            "E_total": len(topo_set), "N_devices": n,
            "LMI_full": round(lmi_full, 4), "wLMI_full": round(wlmi_full, 4),
            **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()},
            **alignment(topo, labels, gt_set, core_labels),
            "GT7": len(gt7), "FBR_gt7": round(fbr_gt7, 4), "cut_gt7": round(cut_gt7, 4),
            "wLMI_reduction_bidir": round(red_bidir, 4),
            "bidir_ceiling": round(bidir_ceiling, 4),
        })

    spectrum_row = make_spectrum_row(scale, seed, noise_scale, n, k_auto, eig_info)
    return rows, spectrum_row


def make_spectrum_row(scale, seed, noise_scale, n_devices, k_auto, eig_info):
    return {
        "scale": scale, "seed": seed, "noise": noise_scale, "n_devices": n_devices,
        "k_true": K_TRUE[scale], "k_auto": k_auto,
        "k_max": eig_info["k_max"], "gap": round(eig_info["gap"], 4),
        **{f"lam{i + 1}": round(v, 6)
           for i, v in enumerate(eig_info["spectrum"][:N_SPECTRUM_STORED])},
    }


def spectrum_row_only(scale, seed, noise_scale):
    """Recompute just the spectrum row for a topology whose results already
    exist (cheap: one eigendecomposition, no clustering)."""
    noise_str = f"{noise_scale:.2f}".replace(".", "_")
    topo = json.loads((DATA / str(seed) / scale / f"topology_{noise_str}.json").read_text())
    k_auto, eig_info = eigengap_select_k(topo, n_spectrum=N_SPECTRUM_STORED)
    return make_spectrum_row(scale, seed, noise_scale, len(topo["nodes"]), k_auto, eig_info)


def append_rows(path, rows):
    """Append rows to a CSV, keeping the file's own column order. If the new
    rows introduce columns the file predates (a schema extension such as
    bidir_ceiling), the file is migrated in place first: existing rows keep
    their order and gain the new columns (empty), which land after the old
    ones; the fresh rows are then appended aligned to that header."""
    new = pd.DataFrame(rows)
    if not path.exists():
        new.to_csv(path, index=False)
        return
    head_cols = list(pd.read_csv(path, nrows=0).columns)
    extra = [c for c in new.columns if c not in head_cols]
    if extra:
        full = pd.read_csv(path)
        head_cols = head_cols + extra
        full.reindex(columns=head_cols).to_csv(path, index=False)
        print(f"[schema] {path.name}: added column(s) {', '.join(extra)} "
              f"(older rows empty until recomputed or backfilled)")
    new.reindex(columns=head_cols).to_csv(path, mode="a", header=False, index=False)


def backfill_topology_constants():
    """bidir_ceiling depends only on the topology (ground-truth core +
    full-mesh wLMI), not on the clustering variant, so any recomputed row of
    a topology supplies the value for that topology's older rows. Rows of
    topologies never revisited after the schema extension stay empty."""
    if not RESULTS.exists():
        return
    df = pd.read_csv(RESULTS)
    if "bidir_ceiling" not in df.columns or not df.bidir_ceiling.isna().any():
        return
    df["bidir_ceiling"] = (df.groupby(["scale", "seed", "noise"])["bidir_ceiling"]
                           .transform(lambda s: s.fillna(s.max())))
    df.to_csv(RESULTS, index=False)
    left = int(df.bidir_ceiling.isna().sum())
    print("[backfill] bidir_ceiling propagated within topologies"
          + (f" ({left} rows still empty - topologies not revisited)" if left else ""))


def run(only_scales):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("[leiden] enabled (igraph + leidenalg found)" if HAVE_LEIDEN else
          "[leiden] skipped - install with: pip install igraph leidenalg")

    done_variants = {}  # (scale, seed, noise) -> set of variant names present
    if RESULTS.exists():
        prev = pd.read_csv(RESULTS)
        if not SCHEMA_V2_COLUMNS.issubset(prev.columns):
            print(f"[resume] {RESULTS} is a schema-v1 file (missing {sorted(SCHEMA_V2_COLUMNS - set(prev.columns))}).\n"
                  f"         Move the old directory aside (e.g. reports/comparison_v1) and rerun;\n"
                  f"         then use src/diff_runs.py to compare the shared columns of both runs.")
            sys.exit(1)
        for r in prev.itertuples():
            done_variants.setdefault((r.scale, int(r.seed), float(r.noise)), set()).add(r.variant)
        print(f"[resume] {len(done_variants)} topologies already in results.csv")

    done_spectra = set()
    if SPECTRA.exists():
        try:
            prev = pd.read_csv(SPECTRA)
            done_spectra = {(r.scale, int(r.seed), float(r.noise)) for r in prev.itertuples()}
        except Exception as exc:  # e.g. ragged rows from a pre-fix version
            print(f"[resume] spectra.csv unreadable ({exc}); rebuilding it from scratch")
            SPECTRA.unlink()

    expected = expected_variants()
    for scale in (only_scales or list(EXP_SCALES)):
        for seed in SEEDS:
            for noise_scale in NOISE_SCALES:
                key = (scale, seed, noise_scale)
                have = done_variants.get(key, set())
                missing = expected - have
                need_spectrum = key not in done_spectra
                if not missing and not need_spectrum:
                    continue
                t0 = time.time()
                if missing:
                    rows, spectrum = process_topology(
                        scale, seed, noise_scale,
                        only_variants=None if not have else missing)
                    if rows:
                        append_rows(RESULTS, rows)
                    what = "full" if not have else f"variants: {', '.join(sorted(missing))}"
                else:
                    spectrum = spectrum_row_only(scale, seed, noise_scale)
                    what = "spectrum only"
                if need_spectrum:
                    append_rows(SPECTRA, [spectrum])
                print(f"{scale}/{seed}/{noise_scale}: k_auto={spectrum['k_auto']} "
                      f"(true {spectrum['k_true']}), {what}, {time.time() - t0:.1f}s", flush=True)


def aggregate():
    df = pd.read_csv(RESULTS)
    agg = (df.groupby(["scale", "noise", "variant"])
           .agg(n_clusters=("n_clusters", "mean"),
                wASR=("wASR", "mean"), wASR_std=("wASR", "std"),
                wLMI_reduction=("wLMI_reduction", "mean"),
                wLMI_reduction_std=("wLMI_reduction", "std"),
                FBR=("FBR", "mean"), FBR_std=("FBR", "std"),
                PCR=("PCR", "mean"), PCR_std=("PCR", "std"),
                ARI=("ARI", "mean"), NMI=("NMI", "mean"),
                ARI_core=("ARI_core", "mean"),
                gt_cut_rate=("gt_cut_rate", "mean"),
                FBR_gt7=("FBR_gt7", "mean"), cut_gt7=("cut_gt7", "mean"),
                wLMI_reduction_bidir=("wLMI_reduction_bidir", "mean"),
                bidir_ceiling=("bidir_ceiling", "mean"))
           .round(4).reset_index())
    order = {name: i for i, name in enumerate(EXP_SCALES)}
    agg = agg.sort_values(["scale", "noise", "variant"],
                          key=lambda c: c.map(order) if c.name == "scale" else c)
    agg.to_csv(AGGREGATED, index=False)
    print(f"[aggregate] {AGGREGATED} ({len(agg)} rows)")


def validate(n_samples):
    """Cross-check the fast metric implementation against MetricsAnalyzer."""
    from metrics import MetricsAnalyzer

    df = pd.read_csv(RESULTS)
    sample = df.sample(n=min(n_samples, len(df)), random_state=0)
    checked = ["E_policy", "wASR", "wLMI_policy", "wLMI_reduction", "FBR", "PCR"]
    fails = 0
    for _, row in sample.iterrows():
        noise_str = f"{row.noise:.2f}".replace(".", "_")
        topo_path = DATA / str(int(row.seed)) / row.scale / f"topology_{noise_str}.json"
        topo = json.loads(topo_path.read_text())
        ps = PolicySynthesizer("/tmp/compare_methods_unused.csv", topo_json=topo,
                               seed=int(row.seed), noise_scale=float(row.noise),
                               n_clusters=max(int(row.n_clusters), 1))
        if row.variant in ("hybrid", "spectral_only"):
            labels = spectral_labels(topo, int(row.seed), K_TRUE[row.scale])
        elif row.variant == "hybrid_eigengap":
            labels = spectral_labels(topo, int(row.seed), int(row.n_clusters))
        elif row.variant == "louvain":
            labels = community_labels(nx.community.louvain_communities(
                undirected_graph(topo), seed=int(row.seed)))
        elif row.variant == "greedy":
            labels = community_labels(nx.community.greedy_modularity_communities(
                undirected_graph(topo)))
        elif row.variant == "leiden":
            if not HAVE_LEIDEN:
                print(f"skip {row.scale}/{int(row.seed)}/{row.noise}/leiden: leidenalg not installed")
                continue
            labels = leiden_labels(topo, int(row.seed))
        else:
            labels = None
        edges = candidates_from_labels(topo, labels)
        if row.variant != "spectral_only":
            edges = prune_chain(ps, edges)

        with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as tf:
            pd.DataFrame(edges).to_csv(tf.name, index=False)
            ref = MetricsAnalyzer(str(topo_path), tf.name).compute_all_metrics()
        for c in checked:
            ok = abs(float(row[c]) - float(ref[c])) <= 1e-3
            fails += 0 if ok else 1
            print(f"{row.scale}/{int(row.seed)}/{row.noise}/{row.variant} {c}: "
                  f"fast={row[c]} ref={ref[c]} {'OK' if ok else 'MISMATCH'}")
    print("[validate] ALL OK" if fails == 0 else f"[validate] {fails} MISMATCHES")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scales", nargs="*", default=[],
                        help=f"subset of scales to run (default: all of {list(EXP_SCALES)})")
    parser.add_argument("--aggregate", action="store_true",
                        help="only (re)build reports/comparison/aggregated.csv")
    parser.add_argument("--validate", type=int, metavar="N",
                        help="cross-check N random rows against MetricsAnalyzer")
    parser.add_argument("--redo", nargs="+", metavar="VARIANT",
                        help="drop these variants' rows from results.csv first, "
                             "then recompute them (e.g. --redo louvain greedy leiden)")
    args = parser.parse_args()
    unknown = [s for s in args.scales if s not in EXP_SCALES]
    if unknown:
        parser.error(f"unknown scale(s) {unknown}; choose from {list(EXP_SCALES)}")

    random.seed(0)
    if args.validate:
        validate(args.validate)
    elif args.aggregate:
        aggregate()
    else:
        if args.redo:
            bad = [v for v in args.redo if v not in expected_variants()]
            if bad:
                parser.error(f"unknown variant(s) {bad}; choose from {sorted(expected_variants())}")
            if RESULTS.exists():
                prev = pd.read_csv(RESULTS)
                drop = prev.variant.isin(args.redo)
                if args.scales:  # only the scales being rerun lose their rows
                    drop &= prev.scale.isin(args.scales)
                kept = prev[~drop]
                kept.to_csv(RESULTS, index=False)
                print(f"[redo] dropped {int(drop.sum())} rows "
                      f"({', '.join(args.redo)}"
                      f"{'; scales ' + ', '.join(args.scales) if args.scales else ''}); "
                      f"recomputing them")
        run(args.scales)
        backfill_topology_constants()
        aggregate()
