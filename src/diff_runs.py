"""
Compare two compare_methods result files on their shared columns.

Purpose (paper-2 revision): after the reach_closure dtype fix and the
schema-v2 extension, the canonical grid is re-run into a fresh directory.
This script verifies that every metric the two runs share is unchanged -
i.e., that the uint8 wraparound never affected a published number.

Usage: python src/diff_runs.py reports/comparison_v1/results.csv reports/comparison/results.csv
"""

import sys

import pandas as pd

KEY = ["scale", "seed", "noise", "variant"]


def main(old_path, new_path):
    old = pd.read_csv(old_path)
    new = pd.read_csv(new_path)
    o = old.set_index(KEY).sort_index()
    n = new.set_index(KEY).sort_index()
    shared_rows = o.index.intersection(n.index)
    shared_cols = [c for c in o.columns if c in n.columns and c != "cluster_time_s"
                   and pd.api.types.is_numeric_dtype(o[c]) and pd.api.types.is_numeric_dtype(n[c])]
    print(f"rows: old {len(o)}, new {len(n)}, shared {len(shared_rows)}")
    print(f"shared numeric columns: {len(shared_cols)}")
    total_bad = 0
    for c in shared_cols:
        d = (o.loc[shared_rows, c] - n.loc[shared_rows, c]).abs()
        bad = int((d > 1e-9).sum())
        total_bad += bad
        if bad:
            worst = d.idxmax()
            print(f"  {c:24s} {bad:4d} rows differ, max |delta| = {d.max():.6f} at {worst}")
    if total_bad == 0:
        print("VERDICT: all shared metrics identical - the closure dtype fix changed nothing.")
    else:
        print(f"VERDICT: {total_bad} differing cells. Differences reflect whatever changed "
              f"between the two runs (the closure dtype fix, and any other code or convention "
              f"change in between); inspect the columns above before drawing conclusions.")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(1)
    main(sys.argv[1], sys.argv[2])
