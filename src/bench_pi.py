#!/usr/bin/env python3
"""Synthesis cost of one policy on the large scale (951 devices), measured with the code of the paper-2 branch.

Run from the repository root:
    python src/bench_pi.py --quick     # one topology, one repeat: a check that everything works
    python src/bench_pi.py             # sigma 2 and 3, seeds 100/200/300, three repeats

Every measurement runs in its own process. Timed: choice of k (eigengap only), partition, candidate layer
(Eq. 1), pruning (R1-R4). Not timed: imports, topology generation, metrics. Each policy is compared with
reports/comparison/results.csv, so a wrong setup shows up at once.
Writes pi_raw.csv, pi_summary.csv and pi_env.txt to the current folder.
"""
import argparse, csv, json, os, platform, resource, statistics, subprocess, sys, time
from pathlib import Path

ROOT = Path.cwd()
VARIANTS = ["hybrid_eigengap", "hybrid", "louvain", "greedy", "leiden"]
STAGES = ["select_s", "partition_s", "candidate_s", "prune_s", "total_s"]


def rss_mb():
    v = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return v / (1024 * 1024 if sys.platform == "darwin" else 1024)


def child(variant, seed, sigma):
    sys.path.insert(0, str(ROOT / "src"))
    import networkx as nx
    import compare_methods as cm
    from cluster_selection import eigengap_select_k, spectral_labels
    from fresh_seeds import generate

    def partition(topo, scale):
        if variant in ("hybrid", "hybrid_eigengap"):
            t = time.perf_counter()
            k = eigengap_select_k(topo)[0] if variant == "hybrid_eigengap" else cm.K_TRUE[scale]
            sel = time.perf_counter() - t
            t = time.perf_counter()
            return spectral_labels(topo, seed, k), sel, time.perf_counter() - t
        t = time.perf_counter()
        if variant == "leiden":
            lab = cm.leiden_labels(topo, seed)
        else:
            g = cm.undirected_graph(topo)
            com = (nx.community.louvain_communities(g, seed=seed) if variant == "louvain"
                   else nx.community.greedy_modularity_communities(g))
            lab = cm.community_labels(com)
        return lab, 0.0, time.perf_counter() - t

    partition(generate("small", seed, sigma), "small")  # warm-up: lazy imports, BLAS threads
    topo = generate("large", seed, sigma)
    base = rss_mb()

    lab, sel, part = partition(topo, "large")
    t = time.perf_counter()
    cand = cm.candidates_from_labels(topo, lab)
    c = time.perf_counter() - t
    t = time.perf_counter()
    ps = cm.PolicySynthesizer(os.devnull, topo_json=topo, seed=seed, noise_scale=sigma, n_clusters=1)
    policy = cm.prune_chain(ps, cand)
    p = time.perf_counter() - t
    peak = rss_mb()

    pol = {cm.edge_key(e) for e in policy}
    gt = {cm.edge_key(e) for e in topo["edges"] if e.get("extra", 0) != 1}
    print("@@" + json.dumps({
        "variant": variant, "seed": seed, "sigma": sigma, "select_s": sel, "partition_s": part,
        "candidate_s": c, "prune_s": p, "total_s": sel + part + c + p,
        "peak_rss_mb": peak, "rss_before_mb": base, "E_policy": len(pol), "FB": len(gt - pol)}))


def reference():
    with open(ROOT / "reports/comparison/results.csv") as f:
        return {(r["variant"], int(r["seed"]), float(r["noise"])): (int(r["E_policy"]), int(r["FB"]))
                for r in csv.DictReader(f) if r["scale"] == "large"}


def sh(*cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=20).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return "n/a"


def environment():
    from importlib.metadata import PackageNotFoundError, version
    out = [f"python {platform.python_version()}  {platform.platform()}", f"cpus {os.cpu_count()}"]
    model = Path("/proc/device-tree/model")
    if model.exists():
        out.append("model " + model.read_text().strip("\0\n"))
    for p in ("numpy", "scipy", "scikit-learn", "networkx", "igraph", "leidenalg"):
        try:
            out.append(f"{p} {version(p)}")
        except PackageNotFoundError:
            out.append(f"{p} NOT INSTALLED")
    try:
        from threadpoolctl import threadpool_info
        import numpy, scipy.linalg  # noqa: F401
        out += [f"blas {i['internal_api']} {i.get('version')} threads={i['num_threads']} {i.get('architecture', '')}"
                for i in threadpool_info()]
    except ImportError:
        pass
    out += ["", sh("free", "-m"), "", "commit " + sh("git", "rev-parse", "--short", "HEAD")]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--child", nargs=3)
    a = ap.parse_args()
    if a.child:
        return child(a.child[0], int(a.child[1]), float(a.child[2]))
    if not (ROOT / "src/compare_methods.py").exists():
        sys.exit("Run this from the repository root, on the paper-2 branch.")

    env = environment()
    print(env, "\n")
    jobs = [(v, s, g, r) for r in range(1 if a.quick else 3) for g in ((2.0,) if a.quick else (2.0, 3.0))
            for s in ((100,) if a.quick else (100, 200, 300)) for v in VARIANTS]
    ref, rows, bad = reference(), [], 0
    for i, (v, s, g, rep) in enumerate(jobs, 1):
        p = subprocess.run([sys.executable, __file__, "--child", v, str(s), str(g)], capture_output=True, text=True)
        line = next((l for l in p.stdout.splitlines() if l.startswith("@@")), None)
        if p.returncode or line is None:
            sys.exit(f"{v} seed={s} sigma={g} failed:\n{p.stderr[-2000:]}")
        row = {"repeat": rep + 1, **json.loads(line[2:])}
        row["matches_paper"] = (row["E_policy"], row["FB"]) == ref[(v, s, g)]
        bad += not row["matches_paper"]
        rows.append(row)
        print(f"[{i}/{len(jobs)}] {v:16s} seed={s} sigma={g:.0f} total={row['total_s']:.2f}s "
              f"peak={row['peak_rss_mb']:.0f}MB {'ok' if row['matches_paper'] else 'DIFFERS FROM results.csv'}", flush=True)

    with open("pi_raw.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys()); w.writeheader()
        w.writerows({k: round(x, 4) if isinstance(x, float) else x for k, x in r.items()} for r in rows)
    print(f"\n{'variant':16s} " + " ".join(f"{s[:-2]:>10s}" for s in STAGES) + f" {'min..max':>15s} {'peak MB':>8s}")
    summary = []
    for v in VARIANTS:
        rs = [r for r in rows if r["variant"] == v]
        m = {s: statistics.median(r[s] for r in rs) for s in STAGES}
        lo, hi, pk = min(r["total_s"] for r in rs), max(r["total_s"] for r in rs), max(r["peak_rss_mb"] for r in rs)
        summary.append({"variant": v, "runs": len(rs), **{s: round(x, 4) for s, x in m.items()},
                        "total_min_s": round(lo, 4), "total_max_s": round(hi, 4), "peak_rss_mb": round(pk, 1)})
        print(f"{v:16s} " + " ".join(f"{m[s]:10.3f}" for s in STAGES) + f" {f'{lo:.2f}..{hi:.2f}':>15s} {pk:8.0f}")
    with open("pi_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, summary[0].keys()); w.writeheader(); w.writerows(summary)

    thr = sh("vcgencmd", "get_throttled")
    Path("pi_env.txt").write_text(f"{env}\n\nafter the run: {thr}  {sh('vcgencmd', 'measure_temp')}\n")
    print(f"\npolicies that differ from results.csv: {bad} of {len(rows)}")
    print(f"throttling: {thr} (throttled=0x0 means the Pi kept full speed)")


if __name__ == "__main__":
    main()
