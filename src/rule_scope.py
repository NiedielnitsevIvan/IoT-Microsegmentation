"""
Rule-scope control (paper 2).

How much of the clustering layer's lateral-movement reduction is specific to
clustering, and how much would a wider pruning rule deliver without it?

Rule R1 of the pipeline removes horizontal links between level-1 devices
only. The generator's noise catalogue also holds horizontal pairs above
level 1 (NVR -> controller, controller -> controller, hub -> hub, gateway ->
gateway; on the medium and large scales only the first two occur), which no
rule covers, so under the four published rules only the candidate layer can
remove them. This script measures what that is worth. For every topology
and every variant it reports

  * the policy under the four published rules (the paper's main results);
  * the policy with R1 extended to every level ("R1 at all levels"). No
    ground-truth pattern is horizontal, so the extension is FBR-neutral by
    the same argument as the lemma; the script checks that on every row;
  * what the four-rule policy keeps of two families of noise edges: "twins"
    (noise edges that repeat a core role pair) and upper-level horizontal
    edges;
  * three counterfactual reductions of the four-rule policy: with the
    upper-level horizontal noise edges put back, with the twins put back,
    and with its falsely blocked ground-truth flows put back;
  * how far the video subsystem reaches into the control subsystem under
    either policy (the mechanism behind the effect): the share of cameras
    that reach a controller, the numbers of controllers and actuators a
    camera reaches, and the share of the policy's wLMI that starts at
    cameras and NVRs.

Usage (from the repository root):
    python src/rule_scope.py                 # the grid, sigma >= 1 (needs data/)
    python src/rule_scope.py --fresh         # operating range on fresh seeds 1..30
    python src/rule_scope.py --fresh --seeds 10
    python src/rule_scope.py --summary       # only rebuild the summary

Outputs (reports/comparison/):
    rule_scope.csv           one row per grid topology x variant
    rule_scope_fresh.csv     the same for the fresh-seed topologies
    rule_scope_summary.csv   operating-range means, 95% confidence intervals,
                             paired margins over pruning-only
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
    reach_closure, community_labels, undirected_graph, leiden_labels, append_rows,
)
from cluster_selection import eigengap_select_k, spectral_labels  # noqa: E402
from fresh_seeds import OP_SCALES, OP_SIGMAS, ci95, fresh_seed_list, generate  # noqa: E402
from iot_models import DeviceFactory              # noqa: E402
from policy_synthesizer import PolicySynthesizer  # noqa: E402

GRID_CSV = OUT_DIR / "rule_scope.csv"
FRESH_CSV = OUT_DIR / "rule_scope_fresh.csv"
SUMMARY_CSV = OUT_DIR / "rule_scope_summary.csv"

CORE_PAIRS = {("sensor", "hub"), ("hub", "gateway"), ("gateway", "cloud"),
              ("camera", "nvr"), ("controller", "actuator")}
VARIANTS = ["pruning_only", "hybrid", "hybrid_eigengap", "louvain", "greedy"] + (["leiden"] if HAVE_LEIDEN else [])


def prune_chain_r1_all(ps, edges, level):
    """compare_methods.prune_chain() with R1 extended from level 1 to every level."""
    edges = [e for e in edges if level[e["src"]] != level[e["dst"]]]
    edges, _ = ps.prune_direct_cloud_access(edges)
    edges, _ = ps.prune_transitive_jumps(edges)
    edges, _ = ps.prune_invalid_downstream(edges)
    return edges


def control_exposure(keys, node_index, crit, roles):
    """How far the video subsystem reaches into the control subsystem under the
    policy `keys`: the share of cameras that reach at least one controller, the
    mean numbers of controllers and of actuators a camera reaches, and the share
    of the policy's wLMI that starts at cameras and NVRs (the per-source terms
    of the wLMI average, summed over those sources)."""
    R = reach_closure(len(node_index), {(node_index[s], node_index[d]) for (s, d, _, _) in keys})
    cameras = R[roles == "camera"]
    to_controllers = cameras[:, roles == "controller"].sum(axis=1)
    to_actuators = cameras[:, roles == "actuator"].sum(axis=1)
    per_source = (R @ crit) / (crit.sum() - crit)
    total = per_source.sum()
    video = (roles == "camera") | (roles == "nvr")
    return {"cameras_reaching_controller": float((to_controllers > 0).mean()) if len(cameras) else np.nan,
            "controllers_per_camera": float(to_controllers.mean()) if len(cameras) else np.nan,
            "actuators_per_camera": float(to_actuators.mean()) if len(cameras) else np.nan,
            "video_share_of_wLMI": float(per_source[video].sum() / total) if total > 0 else np.nan}


def process_topology(scale, seed, sigma, topo):
    """Rows of one topology, one per variant."""
    devices = {n["id"]: DeviceFactory.create(role=n["role"], node_id=n["id"], zone=n.get("zone"))
               for n in topo["nodes"]}
    node_ids = [n["id"] for n in topo["nodes"]]
    node_index = {nid: i for i, nid in enumerate(node_ids)}
    crit = np.array([devices[nid].criticality for nid in node_ids], dtype=float)
    level = {nid: d.level for nid, d in devices.items()}
    role = {nid: d.role for nid, d in devices.items()}
    roles = np.array([role[nid] for nid in node_ids])

    extra = {edge_key(e): e.get("extra", 0) for e in topo["edges"]}
    topo_set = set(extra)
    gt_set = {k for k, x in extra.items() if x != 1}
    noise = topo_set - gt_set
    twins = {k for k in noise if (role[k[0]], role[k[1]]) in CORE_PAIRS}
    upper = {k for k in noise if level[k[0]] == level[k[1]] >= 2}      # horizontal, outside R1's scope
    bridges = {k for k in upper if (role[k[0]], role[k[1]]) == ("nvr", "controller")}
    lmi_full, wlmi_full = lmi_pair(len(node_ids), {(node_index[s], node_index[d]) for (s, d, _, _) in topo_set}, crit)
    full_stats = {"w_total": sum(crit[node_index[d]] for (_, d, _, _) in topo_set),
                  "lmi_full": lmi_full, "wlmi_full": wlmi_full}
    ps = PolicySynthesizer("/tmp/rule_scope_unused.csv", topo_json=topo, seed=seed,
                           noise_scale=sigma, n_clusters=K_TRUE[scale])

    def metrics(keys):
        edges = [{"src": s, "dst": d, "proto": p, "port": q} for (s, d, p, q) in keys]
        return compute_metrics(edges, node_index, crit, topo_set, gt_set, full_stats)

    G = undirected_graph(topo)
    n_isolated = sum(1 for v in G.nodes if G.degree(v) == 0)
    k_auto, _ = eigengap_select_k(topo)
    partitions = {
        "pruning_only": None,
        "hybrid": spectral_labels(topo, seed, K_TRUE[scale]),
        "hybrid_eigengap": spectral_labels(topo, seed, k_auto),
        "louvain": community_labels(nx.community.louvain_communities(G, seed=seed)),
        "greedy": community_labels(nx.community.greedy_modularity_communities(G)),
    }
    if HAVE_LEIDEN:
        partitions["leiden"] = leiden_labels(topo, seed)

    rows = []
    for variant, labels in partitions.items():
        candidates = candidates_from_labels(topo, labels)
        four = {edge_key(e) for e in prune_chain(ps, candidates)}
        wide = {edge_key(e) for e in prune_chain_r1_all(ps, candidates, level)}
        m4, m5 = metrics(four), metrics(wide)
        x4, x5 = control_exposure(four, node_index, crit, roles), control_exposure(wide, node_index, crit, roles)
        rows.append({
            "scale": scale, "seed": seed, "noise": sigma, "variant": variant,
            "segments": 0 if labels is None else len(set(labels.values())) - n_isolated,
            "E_total": len(topo_set), "n_noise": len(noise), "n_twins": len(twins), "n_upper_horizontal": len(upper),
            "n_nvr_controller": len(bridges),
            "E_policy": m4["E_policy"], "FB": m4["FB"], "FBR": round(m4["FBR"], 6),
            "wLMI_reduction": round(m4["wLMI_reduction"], 6), "PCR": round(m4["PCR"], 6),
            "E_policy_r1all": m5["E_policy"], "FB_r1all": m5["FB"], "FBR_r1all": round(m5["FBR"], 6),
            "wLMI_reduction_r1all": round(m5["wLMI_reduction"], 6), "PCR_r1all": round(m5["PCR"], 6),
            "twins_kept": round(len(twins & four) / len(twins), 6) if twins else np.nan,
            "upper_horizontal_kept": round(len(upper & four) / len(upper), 6) if upper else np.nan,
            "nvr_controller_kept": round(len(bridges & four) / len(bridges), 6) if bridges else np.nan,
            "wLMI_reduction_upper_restored": round(metrics(four | upper)["wLMI_reduction"], 6),
            "wLMI_reduction_twins_restored": round(metrics(four | twins)["wLMI_reduction"], 6),
            "wLMI_reduction_repaired": round(metrics(four | gt_set)["wLMI_reduction"], 6),
            "cameras_reaching_controller": round(x4["cameras_reaching_controller"], 6),
            "controllers_per_camera": round(x4["controllers_per_camera"], 6),
            "actuators_per_camera": round(x4["actuators_per_camera"], 6),
            "video_share_of_wLMI": round(x4["video_share_of_wLMI"], 6),
            "cameras_reaching_controller_r1all": round(x5["cameras_reaching_controller"], 6),
            "video_share_of_wLMI_r1all": round(x5["video_share_of_wLMI"], 6),
        })
    return rows


def grid_topologies():
    for scale in EXP_SCALES:
        for seed in SEEDS:
            for sigma in NOISE_SCALES:
                if sigma == 0.0:
                    continue
                name = f"topology_{sigma:.2f}".replace(".", "_") + ".json"
                yield scale, seed, sigma, lambda p=DATA / str(seed) / scale / name: json.loads(p.read_text())


def fresh_topologies(n_seeds):
    for scale in OP_SCALES:
        for sigma in OP_SIGMAS:
            for seed in fresh_seed_list(n_seeds):
                yield scale, seed, sigma, lambda a=scale, b=seed, c=sigma: generate(a, b, c)


def run(path, topologies):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    done = set()
    if path.exists():
        prev = pd.read_csv(path)
        done = {(r.scale, int(r.seed), float(r.noise)) for r in prev.itertuples()}
        print(f"[resume] {len(done)} topologies already in {path.name}")
    for scale, seed, sigma, load in topologies:
        if (scale, seed, sigma) in done:
            continue
        t0 = time.time()
        append_rows(path, process_topology(scale, seed, sigma, load()))
        print(f"{scale}/{seed}/{sigma}: done, {time.time() - t0:.1f}s", flush=True)


def summarize():
    out = []

    def emit(source, scale, variant, item, values, unit):
        mean, half = ci95(values)
        out.append({"source": source, "scale": scale, "variant": variant, "item": item,
                    "mean": round(mean, 6), "ci95": round(half, 6), "n": len(values), "unit": unit})
        return mean, half

    for source, path in (("grid", GRID_CSV), ("fresh", FRESH_CSV)):
        if not path.exists():
            continue
        df = pd.read_csv(path)
        broken = df[(df.FB_r1all != df.FB)]
        print(f"\n=== {source}: {df.groupby(['scale', 'seed', 'noise']).ngroups} topologies; "
              f"R1 at all levels removed a ground-truth flow on {len(broken)} of {len(df)} rows ===")
        op = df[df.noise.isin(OP_SIGMAS) & df.scale.isin(OP_SCALES)]
        for scale in OP_SCALES:
            g = op[op.scale == scale]
            if g.empty:
                continue
            piv = {c: g.pivot_table(index=["seed", "noise"], columns="variant", values=c)
                   for c in ("wLMI_reduction", "wLMI_reduction_r1all", "FBR", "twins_kept", "upper_horizontal_kept", "nvr_controller_kept",
                             "wLMI_reduction_upper_restored", "wLMI_reduction_twins_restored", "wLMI_reduction_repaired",
                             "cameras_reaching_controller", "controllers_per_camera", "actuators_per_camera",
                             "video_share_of_wLMI", "cameras_reaching_controller_r1all", "video_share_of_wLMI_r1all")}
            n = len(piv["FBR"])
            topo = g.drop_duplicates(["seed", "noise"])
            emit(source, scale, "-", "upper-level horizontal noise edges per topology", topo.n_upper_horizontal, "edges")
            emit(source, scale, "-", "NVR -> controller noise edges per topology", topo.n_nvr_controller, "edges")
            emit(source, scale, "-", "twins, share of the noise edges", topo.n_twins / topo.n_noise, "fraction")
            print(f"\n--- {scale}: operating range, {n} topologies; upper-level horizontal noise edges per topology "
                  f"{topo.n_upper_horizontal.min()}-{topo.n_upper_horizontal.max()} (mean {topo.n_upper_horizontal.mean():.1f}), "
                  f"of them NVR -> controller {topo.n_nvr_controller.mean():.1f}")
            print(f"    {'variant':16s} {'four rules':>11s} {'R1 all':>8s} {'FBR':>6s} {'margin over pruning-only, pp':>29s} "
                  f"{'twins kept':>11s} {'upper kept':>11s} {'loss if restored, pp: upper / twins / false blocks':>52s}")
            for v in VARIANTS + (["leiden"] if "leiden" in piv["FBR"].columns and "leiden" not in VARIANTS else []):
                if v not in piv["FBR"].columns:
                    continue
                r4, r5 = piv["wLMI_reduction"][v], piv["wLMI_reduction_r1all"][v]
                m4, _ = emit(source, scale, v, "wLMI_reduction, four rules", r4, "fraction")
                m5, _ = emit(source, scale, v, "wLMI_reduction, R1 at all levels", r5, "fraction")
                fb, _ = emit(source, scale, v, "FBR", piv["FBR"][v], "fraction")
                d4, c4 = emit(source, scale, v, "margin over pruning-only, four rules",
                              100 * (r4 - piv["wLMI_reduction"]["pruning_only"]), "pp")
                d5, c5 = emit(source, scale, v, "margin over pruning-only, R1 at all levels",
                              100 * (r5 - piv["wLMI_reduction_r1all"]["pruning_only"]), "pp")
                tk, _ = emit(source, scale, v, "twins kept by the four-rule policy", piv["twins_kept"][v].dropna(), "fraction")
                uk, _ = emit(source, scale, v, "upper-level horizontal noise edges kept", piv["upper_horizontal_kept"][v].dropna(), "fraction")
                if piv["nvr_controller_kept"][v].notna().any():
                    emit(source, scale, v, "NVR -> controller noise edges kept", piv["nvr_controller_kept"][v].dropna(), "fraction")
                lu, _ = emit(source, scale, v, "reduction lost when upper-level horizontal edges are restored",
                             100 * (r4 - piv["wLMI_reduction_upper_restored"][v]), "pp")
                lt, _ = emit(source, scale, v, "reduction lost when twins are restored",
                             100 * (r4 - piv["wLMI_reduction_twins_restored"][v]), "pp")
                lf, _ = emit(source, scale, v, "reduction lost when false blocks are restored",
                             100 * (r4 - piv["wLMI_reduction_repaired"][v]), "pp")
                for column, item, unit in (
                        ("cameras_reaching_controller", "cameras that reach a controller, four rules", "fraction"),
                        ("cameras_reaching_controller_r1all", "cameras that reach a controller, R1 at all levels", "fraction"),
                        ("controllers_per_camera", "controllers a camera reaches, four rules", "devices"),
                        ("actuators_per_camera", "actuators a camera reaches, four rules", "devices"),
                        ("video_share_of_wLMI", "share of the policy's wLMI that starts at cameras and NVRs, four rules", "fraction"),
                        ("video_share_of_wLMI_r1all", "share of the policy's wLMI that starts at cameras and NVRs, R1 at all levels", "fraction")):
                    emit(source, scale, v, item, piv[column][v].dropna(), unit)
                print(f"    {v:16s} {m4:11.3f} {m5:8.3f} {fb:6.3f} {d4:+11.1f} +/- {c4:4.1f} -> {d5:+5.1f} +/- {c5:4.1f} "
                      f"{tk:11.3f} {uk:11.3f} {lu:24.1f} / {lt:5.1f} / {lf:5.1f}")

    pd.DataFrame(out).to_csv(SUMMARY_CSV, index=False)
    print(f"\n[summary] {SUMMARY_CSV} ({len(out)} rows)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fresh", action="store_true", help="fresh seeds (operating range) instead of the grid")
    parser.add_argument("--seeds", type=int, default=30, help="number of fresh seeds (1..N), default 30")
    parser.add_argument("--summary", action="store_true", help="only rebuild the summary from the stored CSVs")
    args = parser.parse_args()
    if not args.summary:
        if args.fresh:
            run(FRESH_CSV, fresh_topologies(args.seeds))
        else:
            run(GRID_CSV, grid_topologies())
    summarize()
