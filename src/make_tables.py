"""
Print the paper's result tables straight from the canonical CSVs.

Every cell is rounded once (half-up) to the printed precision, with no
intermediate rounding:

  * FBR and PCR are recomputed from the stored integer counts
    (FB / |E_GT| and E_policy / E_total), so they are exact;
  * the other metrics are means of the stored per-row values, which carry
    four decimals. Where such a mean lies within the stored precision of a
    rounding boundary, the printed last digit is not determined by the CSV;
    those cells are marked with '~' and listed at the end.

Usage:   python src/make_tables.py
Reads:   reports/comparison/results.csv, node_optimality.csv, ablation_kmax.csv,
         rule_scope.csv, rule_scope_fresh.csv, fresh_seeds_summary.csv
Prints:  Table 4 (operating range), Table 5 (partition agreement), the
         headline numbers quoted in the text, the node-optimality summary,
         Table 8 (rule scope), Table 9 (fresh seeds) and Table A1
         (search-bound ablation).
"""

import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))

from compare_methods import OUT_DIR  # noqa: E402

OP = [2.0, 3.0]
LABEL = {"hybrid": "spectral (oracle k)", "hybrid_eigengap": "spectral (eigengap k)",
         "spectral_only": "spectral-only", "louvain": "Louvain", "greedy": "CNM",
         "leiden": "Leiden", "pruning_only": "pruning-only"}
ORDER = ["hybrid", "hybrid_eigengap", "louvain", "greedy", "leiden", "spectral_only", "pruning_only"]
MOD = ["louvain", "greedy", "leiden"]
STORED_HALF_STEP = 5e-5        # the per-row values are stored with four decimals
AMBIGUOUS = []                 # cells whose last printed digit the CSV does not determine


def fmt(x, nd=3):
    """Half-up rounding; values below 1 are printed without the leading zero."""
    d = Decimal(repr(round(float(x), 10))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP)
    s = str(d)
    if nd and abs(d) < 1:
        s = ("-" if d < 0 else "") + s.lstrip("-").replace("0.", ".", 1)
    return s


def fmt_pp(x, nd=1, signed=True):
    """Percentage points, rounded half-up; signed values carry an explicit sign."""
    d = Decimal(repr(round(float(x), 10))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP)
    if d == 0:
        d = abs(d)                      # no "-0.0"
    return f"{d:+}" if signed and d != 0 else str(d)


def cell(x, where, nd=3, exact=False):
    """fmt() plus a '~' mark when the stored precision does not fix the last digit."""
    out = fmt(x, nd)
    if not exact:
        y = abs(float(x)) * 10 ** nd
        if abs((y - np.floor(y)) - 0.5) / 10 ** nd <= STORED_HALF_STEP * 1.0001:
            AMBIGUOUS.append(f"{where}: stored mean {float(x):.6f}")
            out += "~"
    return out


def add_exact_rates(df):
    """Adds FBR_x = FB / |E_GT| and PCR_x = E_policy / E_total.

    |E_GT| is not stored; it is the same for every noise level and variant of
    a (scale, seed) pair - the functional core does not depend on the noise -
    and is recovered from the row with the most false blocks, then checked
    against every stored FBR of that pair.
    """
    df = df.copy()
    gt = {}
    for key, g in df.groupby(["scale", "seed"]):
        top = g.loc[g.FB.idxmax()]
        if top.FB == 0:
            raise SystemExit(f"cannot recover |E_GT| for {key}: no false block in any row")
        n_gt = int(round(top.FB / top.FBR))
        if (g.FB / n_gt - g.FBR).abs().max() > STORED_HALF_STEP * 1.01:
            raise SystemExit(f"|E_GT| = {n_gt} for {key} is inconsistent with the stored FBR values")
        gt[key] = n_gt
    df["GT"] = [gt[(a, b)] for a, b in zip(df.scale, df.seed)]
    df["FBR_x"] = df.FB / df.GT
    df["PCR_x"] = df.E_policy / df.E_total
    return df


def table4(df):
    print("Table 4. Operating range (means over the grid seeds)")
    print(f"{'scale, sigma':14s} {'variant':22s} {'segments':>8s} {'dwLMI':>7s} {'FBR':>6s} {'PCR':>6s} {'wASR':>7s}")
    for scale in ("medium", "large"):
        for s in OP:
            g = df[(df.scale == scale) & (df.noise == s)]
            for v in ORDER:
                a = g[g.variant == v]
                if a.empty:
                    continue
                w = f"Table 4, {scale} sigma={int(s)}, {LABEL[v]}"
                seg = "-" if v == "pruning_only" else fmt(a.n_clusters.mean(), 1)
                print(f"{scale + ', ' + str(int(s)):14s} {LABEL[v]:22s} {seg:>8s} {cell(a.wLMI_reduction.mean(), w + ', dwLMI'):>7s} "
                      f"{fmt(a.FBR_x.mean()):>6s} {fmt(a.PCR_x.mean()):>6s} {cell(a.wASR.mean(), w + ', wASR'):>7s}")


def table5(df):
    print("\nTable 5. Partition agreement vs cut behavior, operating range")
    print(f"{'scale':7s} {'variant':22s} {'ARI':>7s} {'NMI':>7s} {'ARIcore':>8s} {'FBR':>6s}")
    for scale in ("medium", "large"):
        g = df[(df.scale == scale) & df.noise.isin(OP)]
        for v in ["hybrid_eigengap", "hybrid"] + MOD:
            a = g[g.variant == v]
            if a.empty:
                continue
            w = f"Table 5, {scale}, {LABEL[v]}"
            print(f"{scale:7s} {LABEL[v]:22s} {cell(a.ARI.mean(), w + ', ARI'):>7s} {cell(a.NMI.mean(), w + ', NMI'):>7s} "
                  f"{cell(a.ARI_core.mean(), w + ', ARI_core'):>8s} {fmt(a.FBR_x.mean()):>6s}")


def headline(df):
    print("\nHeadline numbers")
    cells = (df[df.scale.isin(["medium", "large"]) & df.noise.isin(OP)]
             .groupby(["scale", "noise", "variant"])[["FBR_x", "wLMI_reduction"]].mean())
    eg = cells.xs("hybrid_eigengap", level="variant")
    mod = cells[cells.index.get_level_values("variant").isin(MOD)]
    print(f"  FBR over the four operating-range cells: automatic spectral {fmt(eg.FBR_x.min())}-{fmt(eg.FBR_x.max())}, "
          f"modularity baselines {fmt(mod.FBR_x.min())}-{fmt(mod.FBR_x.max())}")
    for scale in ("medium", "large"):
        gaps = []
        for s in OP:
            mods = [cells.loc[(scale, s, v)].wLMI_reduction for v in MOD if (scale, s, v) in cells.index]
            if mods and (scale, s, "hybrid_eigengap") in cells.index:
                gaps.append(100 * (max(mods) - cells.loc[(scale, s, "hybrid_eigengap")].wLMI_reduction))
        if gaps:
            print(f"  {scale}: reduction below the best modularity baseline by {min(gaps):.1f}-{max(gaps):.1f} pp")
    p = df.pivot_table(index=["scale", "seed", "noise"], columns="variant", values="wLMI_reduction")
    d = (p["hybrid_eigengap"] - p["hybrid"]) * 100
    f = df.pivot_table(index=["scale", "seed", "noise"], columns="variant", values="FBR_x")
    present = set(d.index.get_level_values("scale"))
    for scale in ("small", "medium", "large"):
        if scale not in present:
            continue
        a = d.xs(scale, level="scale")
        noisy = a[a.index.get_level_values("noise") > 0]
        op = a[a.index.get_level_values("noise").isin(OP)]
        print(f"  automatic vs oracle k, {scale}: reduction {noisy.mean():+.2f} pp over sigma>=1, {op.mean():+.2f} pp at the operating range")
    for scale in ("medium", "large"):
        if scale not in present:
            continue
        a = f.xs(scale, level="scale")
        a = a[a.index.get_level_values("noise").isin(OP)]
        dd = a.hybrid_eigengap - a.hybrid
        print(f"  automatic vs oracle k, {scale}: FBR {fmt(a.hybrid_eigengap.mean())} vs {fmt(a.hybrid.mean())}; lower on {int((dd < 0).sum())}, "
              f"equal on {int((dd == 0).sum())}, higher on {int((dd > 0).sum())} of {len(a)} (differences {100 * dd.min():+.1f} to {100 * dd.max():+.1f} pp)")
    for gt, col in (("GT5", "FBR_x"), ("GT7", "FBR_gt7")):
        q = df.pivot_table(index=["scale", "seed", "noise"], columns="variant", values=col)
        q = q[q.index.get_level_values("scale").isin(["medium", "large"])]
        best = q[[m for m in MOD if m in q.columns]].min(axis=1)
        op = q.index.get_level_values("noise").isin(OP)
        ge2 = q.index.get_level_values("noise") >= 2
        print(f"  {gt}: automatic spectral below every modularity baseline on {int((q[op].hybrid_eigengap < best[op]).sum())} of {int(op.sum())} "
              f"operating-range topologies; {int((q[ge2].hybrid_eigengap < best[ge2]).sum())} of {int(ge2.sum())} at sigma>=2")
    noisy = f[f.index.get_level_values("noise") > 0]
    if {"leiden", "louvain"} <= set(noisy.columns):
        print(f"  Leiden vs Louvain FBR on the noisy topologies: lower on {int((noisy.leiden < noisy.louvain).sum())}, "
              f"tied on {int((noisy.leiden == noisy.louvain).sum())}, higher on {int((noisy.leiden > noisy.louvain).sum())}")


def node_optimality():
    path = OUT_DIR / "node_optimality.csv"
    if not path.exists():
        return
    no = pd.read_csv(path)
    o = no[no.noise.isin(OP) & no.scale.isin(["medium", "large"])].copy()
    o["d"] = o.cut1 - o.cut0
    print("\nNode-optimality control, operating range (cut rate before -> after Q-ascent; four stored decimals)")
    for (scale, method), g in o.groupby(["scale", "method"]):
        w = f"node optimality, {scale}, {method}"
        print(f"  {scale:6s} {method:18s} {cell(g.cut0.mean(), w + ', cut before'):>6s} -> {cell(g.cut1.mean(), w + ', cut after'):<6s} "
              f"falls on {int((g.d < -1e-9).sum())}, rises on {int((g.d > 1e-9).sum())}, unchanged on {int((g.d.abs() <= 1e-9).sum())} of {len(g)};  "
              f"Q {cell(g.Q0.mean(), w + ', Q before')} -> {cell(g.Q1.mean(), w + ', Q after')};  moves {g.moves.mean():.1f}")


def rule_scope_rows(df, scale):
    """Table 8 rows of one scale from rule_scope.csv or rule_scope_fresh.csv:
    (variant code, reduction under the four rules, reduction with R1 at all
    levels, the two margins over pruning-only in pp, FBR), operating range."""
    g = df[(df.scale == scale) & df.noise.isin(OP)]
    red4 = g.pivot_table(index=["seed", "noise"], columns="variant", values="wLMI_reduction")
    red5 = g.pivot_table(index=["seed", "noise"], columns="variant", values="wLMI_reduction_r1all")
    fbr = g.pivot_table(index=["seed", "noise"], columns="variant", values="FBR")
    rows = []
    for v in ["pruning_only", "hybrid", "hybrid_eigengap", "louvain", "greedy", "leiden"]:
        if v not in red4.columns:
            continue
        m4 = 100 * (red4[v] - red4["pruning_only"]).mean()
        m5 = 100 * (red5[v] - red5["pruning_only"]).mean()
        margins = ("—", "—") if v == "pruning_only" else (fmt_pp(m4), fmt_pp(m5))
        rows.append((v, fmt(red4[v].mean()), fmt(red5[v].mean()), *margins, fmt(fbr[v].mean())))
    return rows


def table8():
    for name, label in (("rule_scope.csv", "the grid"), ("rule_scope_fresh.csv", "fresh seeds")):
        path = OUT_DIR / name
        if not path.exists():
            print(f"\nTable 8 ({label}): reports/comparison/{name} not found - run python src/rule_scope.py"
                  + (" --fresh" if "fresh" in name else ""))
            continue
        df = pd.read_csv(path)
        lost = int((df.FB_r1all != df.FB).sum())
        print(f"\nTable 8. Rule scope, operating range, {label} (R1 at all levels removed a ground-truth flow on {lost} of {len(df)} rows)")
        print(f"{'scale':7s} {'variant':22s} {'dwLMI 4 rules':>14s} {'dwLMI R1 all':>13s} {'margin 4 rules':>15s} {'margin R1 all':>14s} {'FBR':>6s}")
        for scale in ("medium", "large"):
            for v, r4, r5, m4, m5, fb in rule_scope_rows(df, scale):
                print(f"{scale:7s} {LABEL[v]:22s} {r4:>14s} {r5:>13s} {m4:>15s} {m5:>14s} {fb:>6s}")


def fresh_rows(summary, scale):
    """Table 9 rows of one scale from fresh_seeds_summary.csv: (variant code,
    segments, reduction, FBR, paired reduction, paired FBR) as printable strings.
    Paired differences are automatic spectral minus the row's variant, in pp."""
    a = summary[summary.scale == scale].set_index(["section", "item"])

    def level(item):
        r = a.loc[("level", item)]
        return f"{fmt(r['mean'])} ± {fmt(r['ci95'])}" if r["ci95"] > 0 else fmt(r["mean"])

    def paired(metric, v):
        if ("paired", f"{metric} hybrid_eigengap - {v}") in a.index:
            r = a.loc[("paired", f"{metric} hybrid_eigengap - {v}")]
            return f"{fmt_pp(r['mean'])} ± {fmt_pp(r['ci95'], signed=False)}"
        return "—"

    rows = []
    for v in ["hybrid", "hybrid_eigengap", "louvain", "greedy", "leiden", "pruning_only"]:
        if ("level", f"FBR {v}") not in a.index:
            continue
        seg = a.loc[("level", f"segments {v}")]
        segments = "—" if v == "pruning_only" else (
            f"{fmt_pp(seg['mean'], signed=False)} ± {fmt_pp(seg['ci95'], signed=False)}" if seg["ci95"] > 0
            else fmt_pp(seg["mean"], signed=False))
        rows.append((v, segments, level(f"wLMI_reduction {v}"), level(f"FBR {v}"),
                     paired("wLMI_reduction", v), paired("FBR", v)))
    return rows


def table9():
    path = OUT_DIR / "fresh_seeds_summary.csv"
    if not path.exists():
        print("\nTable 9: reports/comparison/fresh_seeds_summary.csv not found - run python src/fresh_seeds.py")
        return
    summary = pd.read_csv(path)
    print("\nTable 9. Operating range on fresh seeds (mean ± 95% CI; paired = automatic spectral minus the variant, pp)")
    print(f"{'scale':7s} {'variant':22s} {'segments':>11s} {'dwLMI':>13s} {'FBR':>13s} {'paired dwLMI':>13s} {'paired FBR':>12s}")
    for scale in ("medium", "large"):
        if scale not in set(summary.scale):
            continue
        for v, seg, red, fbr, d_red, d_fbr in fresh_rows(summary, scale):
            print(f"{scale:7s} {LABEL[v]:22s} {seg:>11s} {red:>13s} {fbr:>13s} {d_red:>13s} {d_fbr:>12s}")
        n = summary[(summary.scale == scale) & (summary.section == "ordering")].set_index("item")
        if "eigengap FBR < all modularity baselines (count)" in n.index:
            r = n.loc["eigengap FBR < all modularity baselines (count)"]
            print(f"{'':7s} automatic spectral FBR below every modularity baseline on {int(r['mean'])} of {int(r['n'])} topologies")


def table_a1(df):
    path = OUT_DIR / "ablation_kmax.csv"
    if not path.exists():
        print("\nTable A1: reports/comparison/ablation_kmax.csv not found - run python src/ablation_kmax.py")
        return
    ab = pd.read_csv(path)
    gt = df.drop_duplicates(["scale", "seed"]).set_index(["scale", "seed"]).GT
    ab["FBR_x"] = ab.FB / [gt[(a, b)] for a, b in zip(ab.scale, ab.seed)]
    ab = ab[ab.noise >= 1]
    name = {"sqrt": "sqrt(n)", "2sqrt": "2 sqrt(n)", "unbounded": "unbounded"}
    print("\nTable A1. Eigengap search-bound ablation (pooled sigma >= 1)")
    print(f"{'scale':7s} {'bound':10s} {'mean k*':>8s} {'dwLMI':>7s} {'FBR':>6s} {'FBRmax':>7s} {'PCR':>7s}")
    for scale in ("small", "medium", "large"):
        for mode in ("sqrt", "2sqrt", "unbounded"):
            a = ab[(ab.scale == scale) & (ab["mode"] == mode)]
            if a.empty:
                continue
            w = f"Table A1, {scale}, {name[mode]}"
            print(f"{scale:7s} {name[mode]:10s} {fmt(a.k_auto.mean(), 1):>8s} {cell(a.wLMI_reduction.mean(), w + ', dwLMI'):>7s} "
                  f"{fmt(a.FBR_x.mean()):>6s} {fmt(a.FBR_x.max()):>7s} {cell(a.PCR.mean(), w + ', PCR'):>7s}")


if __name__ == "__main__":
    results = add_exact_rates(pd.read_csv(OUT_DIR / "results.csv"))
    table4(results)
    table5(results)
    headline(results)
    node_optimality()
    table8()
    table9()
    table_a1(results)
    if AMBIGUOUS:
        print("\nCells marked '~': the stored four-decimal values do not determine the last printed digit")
        for line in AMBIGUOUS:
            print("  " + line)
