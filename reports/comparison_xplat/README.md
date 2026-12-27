# Second-environment reruns

The tables in this directory were produced by the same code as `reports/comparison/`, run in a second
environment, to check which results depend on the platform and on library versions.

| | Reference machine (`reports/comparison/`) | Second environment (this directory) |
|---|---|---|
| OS, BLAS | macOS, Accelerate | Linux x86-64 (glibc 2.39), OpenBLAS 0.3.34 |
| Python | 3.14.0 | 3.13.18 |
| numpy / scipy | 2.4.0 / 1.16.3 | 2.5.3 / 1.18.1 |
| scikit-learn | 1.8.0 | 1.9.1 |
| networkx | 3.6.1 | 3.7 |
| pandas | 2.3.3 | 3.0.5 |
| igraph / leidenalg | 1.0.0 / 0.12.0 | not installed (no Leiden rows) |

There are two sets of tables.

- **This directory: the environment as installed (NetworkX 3.7).** `results.csv` and `spectra.csv` from
  `python src/compare_methods.py`; `fresh_seeds_k.csv`, `fresh_seeds_policies.csv` and
  `fresh_seeds_summary.csv` from `python src/fresh_seeds.py` (21 November 2026).
- **`louvain_nx361/`: the same environment with the Louvain module of NetworkX 3.6.1.** The wrapper
  `louvain_nx361/run_with_louvain_361.py` loads `louvain.py` and `quality.py` of NetworkX 3.6.1 in place
  of the installed Louvain functions and runs a repository script unchanged, so the run differs from the
  reference machine in everything except the Louvain code. All paper-2 tables were produced this way in a
  separate working copy (22 November 2026): `compare_methods.py`, `fresh_seeds.py`, `rule_scope.py`
  (grid and `--fresh`), `segment_roles.py`, `false_block_breakdown.py`, `ablation_kmax.py`,
  `sweep_resolution.py`, `node_optimality.py`.

Compare with the reference tables:

```bash
python src/diff_runs.py reports/comparison/results.csv reports/comparison_xplat/results.csv
python src/diff_runs.py reports/comparison/results.csv reports/comparison_xplat/louvain_nx361/results.csv
```

Findings on the main grid (324 shared rows, six variants):

- The topology generator reproduces all 54 grid topologies exactly.
- Policy metrics are identical on all 270 rows of `hybrid`, `hybrid_eigengap`, `spectral_only`,
  `greedy` and `pruning_only`.
- `louvain` as installed (NetworkX 3.7) differs on 22 of 54 rows (by up to 0.025 in FBR and 0.040 in
  weighted LMI reduction); its cell means move by at most 0.010 in FBR and 0.016 in reduction. The cause
  is the library version, not the platform: NetworkX's Louvain is pure Python, so the BLAS cannot affect
  it, and its code changed between 3.6.1 and 3.7. With the Louvain module of 3.6.1 (`louvain_nx361/`) all
  54 Louvain rows coincide with the reference machine's, in the policy metrics and in the partition
  diagnostics, so the policy metrics of all 324 rows agree.
- The stored eigenvalues agree to all stored decimals. The selected `k_auto` is identical for every
  noisy topology and differs only on the three noiseless large-scale topologies, whose spectra have
  dozens of numerically zero eigenvalues.
- The partition diagnostics (ARI, NMI, ARI_core) of the spectral partitions differ on noiseless
  topologies and on one sigma = 1 topology of the small scale (25 rows), without any change in the
  policy.

Findings on the control tables (`louvain_nx361/` against `reports/comparison/`, rows both have):

- `false_block_breakdown.csv`: identical on all 71 shared rows.
- `node_optimality.csv`: cut rates and move counts identical on all 216 shared rows; the modularity
  values Q0 and Q1 of the spectral partitions differ on 13 rows (noiseless topologies and the same
  sigma = 1 topology of the small scale).
- `resolution_sweep.csv`: identical on 699 of 702 shared rows; the three differing rows are the
  matched-granularity spectral control on two noiseless large-scale topologies and on one sigma = 1
  topology of the medium scale.
- `ablation_kmax.csv`: the bounded arms are identical on every noisy topology; the unbounded arm, whose
  argmax falls among near-equal bulk gaps, differs on 14 of 45 noisy rows, and its pooled means move by
  up to 0.003.

Findings on the fresh-seed and rule-scope tables (`louvain_nx361/` against the reference-machine run of
23 November 2026, rows both have):

- `fresh_seeds_k.csv`: byte-identical (450 topologies: sizes, isolated devices, selected `k_auto`, gap).
- `fresh_seeds_policies.csv`: identical on 949 of 960 shared rows. The rows of `hybrid`,
  `hybrid_eigengap`, `louvain`, `greedy`, `pruning_only` and `eigengap_qr` are all identical; the k-means
  label assignment (`eigengap_kmeans`) differs on 10 of the 120 topologies and `spectral_matched` on one.
- `rule_scope.csv` and `rule_scope_fresh.csv`: identical on all 225 and 600 shared rows.
- `segment_roles.csv`: identical on 179 of 180 shared rows; the exception is the oracle partition of the
  same sigma = 1 topology of the small scale.

The reference machine adds the Leiden rows to all of these tables; this environment cannot produce them.
