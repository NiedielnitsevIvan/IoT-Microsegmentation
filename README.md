# IoT Micro-Segmentation

Automated micro-segmentation of IoT networks for Zero Trust architectures: **spectral clustering + role-based heuristic pruning**, with a synthetic topology generator and a suite of weighted security metrics.

Companion code for the paper:

> Niedielnitsev, I., & Antipov, I. (2026). Micro-Segmentation of IoT Networks in the Zero Trust Architecture. *Cybersecurity: Education, Science, Technique*, 2(34), 417–429. https://doi.org/10.28925/2663-4023.2026.34.1336

and for the follow-up study of the clustering layer (spectral clustering with automatic cluster-count selection versus modularity-based community detection; manuscript in preparation). The repository state that accompanies the first paper is tagged `paper-1-kbont-2026`.

## Motivation

Large heterogeneous IoT deployments accumulate redundant network connectivity that expands the attack surface and enables lateral movement after a single node is compromised. Manually maintaining access policies for hundreds of devices is infeasible. This project automates policy synthesis: it discovers functional communities in the network graph and prunes structurally dangerous edges, producing compact allow-list policies aligned with Zero Trust principles.

## Pipeline

1. **Topology generation** — `src/gen_topology.py`
   Builds a role-aware IoT graph (sensors, cameras, actuators, hubs, NVRs, controllers, gateways, cloud) with a deterministic functional core (protocol-driven edges: MQTT, RTSP, CoAP, HTTP/HTTPS) and controlled noise: preferential attachment ("rich get richer") + zone affinity, scaled by noise intensity σ.

2. **Policy synthesis** — `src/policy_synthesizer.py`
   Spectral clustering of the adjacency graph (scikit-learn, `discretize` label assignment; isolated devices are left out of the embedding as singleton clusters) with a gateway/cloud whitelist, followed by heuristic pruning rules: peer-to-peer isolation at the edge level, blocking direct cloud access from low levels, removal of transitive shortcut jumps, and rejection of invalid downstream commands.

3. **Metrics** — `src/metrics.py`
   ASR / wASR (weighted attack-surface reduction), LMI / wLMI (weighted lateral-movement index) with reduction values, FB / FBR (false blocks against the generated ground truth), PC (policy complexity), PCR (policy compression ratio, equal to 1 − ASR). Weights are driven by per-role node criticality (`src/iot_models.py`).

4. **Experiments** — `src/run_experiment.py`
   Full grid: 3 network scales (~30 / ~330 / ~950 devices) × noise σ ∈ {0…5} × seeds {100, 200, 300}; afterwards it runs `src/metrics_collector.py` (merges per-run metrics into summary tables) and `src/analytics.py` (per-seed diagnostic plots). `src/scientific_plotting.py` renders the publication figures (mean ± 95% CI across seeds).

5. **Automatic cluster count & method comparison** — `src/cluster_selection.py`, `src/compare_methods.py`
   `cluster_selection.py` selects the number of spectral clusters automatically with the eigengap heuristic (von Luxburg, 2007, sec. 8.3) over the normalized-Laplacian spectrum, with the search bounded by `min(25, round(sqrt(n)))`; pass `n_clusters=None` to `PolicySynthesizer` to use it. `compare_methods.py` runs the comparative experiment behind the follow-up paper: seven candidate-layer variants (hybrid with ground-truth k, hybrid with eigengap k, spectral-only, pruning-only, and Louvain / greedy CNM / Leiden community detection + pruning) on the same topology grid and pruning rules, reporting the full metric suite plus partition-alignment diagnostics (ARI, NMI, ARI against the functional core's components, share of ground-truth edges rejected by the candidate layer, seven-pattern ground-truth sensitivity, symmetrized-reachability wLMI with its FBR-zero ceiling) and per-topology Laplacian spectra. Results land in `reports/comparison/`; `--redo VARIANT...` recomputes selected variants in place.

6. **Paper-2 controls and verification** — sensitivity and mechanism scripts behind the follow-up paper, all resume-safe and writing to `reports/comparison/`:
   `src/verify_pruning_neutrality.py` (machine-checks the FBR-neutrality lemma on all topologies), `src/ablation_kmax.py` (eigengap search-bound ablation), `src/sweep_resolution.py` (resolution-parameter sweep for the modularity baselines plus a matched-granularity spectral control; `--redo METHOD...` supported), `src/node_optimality.py` (symmetric node-optimality control: greedy Q-increasing moves applied to modularity *and* spectral partitions, with a Leiden-to-convergence variant), `src/false_block_breakdown.py` (per-pattern false-block attribution, delta-Q repairability of cut uplinks, boundary-noise shares for the modularity and both spectral partitions, GT7 shortcut pruning shares), `src/segment_roles.py` (what each segment consists of: sensing, video, control, mixed or leaf-only, by the aggregation devices it contains), `src/rule_scope.py` (rule-scope control: every policy recomputed with the horizontal-link rule extended from level 1 to all levels, which removes no ground-truth flow; what each policy keeps of the noise that repeats core role pairs and of the level-2 horizontal noise; three counterfactual reductions; how far cameras reach into the control subsystem; `--fresh` repeats it on the 30 fresh seeds), and `src/diff_runs.py` (column-wise comparison of two result files).

7. **Robustness on fresh seeds, the paper's tables and figures** — `src/fresh_seeds.py`, `src/make_tables.py`, `src/paper2_figures.py`
   `fresh_seeds.py` repeats the eigengap selection on every noisy topology of 30 fresh seeds (1–30; the grid's 100/200/300 are not reused) and the operating-range policy comparison (medium and large scales, σ ∈ {2, 3}) with the same generator parameters, clustering code, pruning rules and metrics. It adds two controls — label assignment at the selected k (`discretize` / `kmeans` / `cluster_qr`) and spectral clustering at the community count of Louvain's default run — and writes means with 95% confidence intervals and paired differences. Topologies are generated in memory and not stored; the run is resume-safe (`--seeds N` for fewer seeds, `--summary` to rebuild the summary only). `make_tables.py` prints Tables 4, 5, 8 (rule scope), 9 (fresh seeds) and A1 and the numbers quoted in the text straight from the CSVs, rounding once (half-up); FBR and PCR are recomputed from the stored integer counts, and cells whose last digit the four-decimal CSV does not determine are marked. `paper2_figures.py` draws Figures 1–4 of the follow-up paper from `results.csv`, `spectra.csv` and `resolution_sweep.csv` into `reports/paper2_figures/` (vector PDF with embedded fonts and PNG at 300 dpi). It computes nothing new: every mark is a row or a mean of those tables, with FBR taken from the integer counts as in `make_tables.py`. The axes of Figures 1, 2 and 4 are fixed so that the panels compare, and the script stops rather than cut off a point that falls outside them; a table without Leiden rows gives figures without a Leiden path.

8. **Synthesis cost on edge hardware** — `src/bench_pi.py`
   Times the synthesis of one policy for a 951-device topology (choice of k, partition, candidate layer, pruning) for the five variants that combine clustering with pruning, on the six large-scale topologies at σ ∈ {2, 3}, three repeats each, every run in its own process. Each policy is compared with `reports/comparison/results.csv` by the number of its edges and of falsely blocked flows. The measurements from a Raspberry Pi 4 are in `reports/comparison_pi/`: the median is 1.23 s for the automatic spectral variant, 0.26 s for Louvain, 1.46 s for CNM and 0.19 s for Leiden. The script writes its three files to the current folder; `--quick` is a one-topology check.

## Quick start

Requires Python 3.11+.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python src/run_experiment.py      # full experiment grid (topologies -> policies -> metrics -> plots)
python src/scientific_plotting.py # aggregated publication figures
python src/compare_methods.py     # clustering-method comparison (requires the grid above)
```

Controls, robustness and tables of the follow-up study (each script is resume-safe and needs the grid and `compare_methods.py` above):

```bash
python src/verify_pruning_neutrality.py   # FBR-neutrality lemma, machine-checked on all topologies
python src/ablation_kmax.py               # eigengap search-bound ablation (Table A1)
python src/sweep_resolution.py            # resolution sweep + matched-granularity spectral control
python src/node_optimality.py             # Q-ascent applied to modularity and spectral partitions
python src/false_block_breakdown.py       # where false blocks come from
python src/segment_roles.py               # what the segments consist of
python src/fresh_seeds.py                 # 30 fresh seeds per cell (a few minutes)
python src/rule_scope.py                  # rule-scope control on the grid (about a minute)
python src/rule_scope.py --fresh          # ... and on the 30 fresh seeds (a few minutes)
python src/make_tables.py                 # the paper's tables from the CSVs
python src/paper2_figures.py              # Figures 1-4 from the CSVs (a few seconds; `1 3` draws only those)
python src/bench_pi.py                    # synthesis cost of one policy (generates its topologies itself)
```

Outputs: `data/` (generated topologies, synthesized policies, and per-run topology renders), `reports/` (per-run and merged metrics CSV, per-seed diagnostic plots), `reports/paper_figures/` (figures used in the paper), `reports/paper2_figures/` (Figures 1–4 of the follow-up paper).

Tests (functional, a minute or two; they write only to temporary directories and need no generated data):

```bash
pip install -r requirements-dev.txt
python -m pytest
```

## Key results

For large-scale networks the hybrid method reduces the weighted lateral-movement index by **72–88%** at noise intensities σ ≥ 2, keeps the false block rate at or below **≈3%** for σ ≤ 3 (≈1.5% at σ = 2), and produces compact policies (**PCR 0.71–0.83** at σ ≥ 3). See the paper for details.

## Notes and limitations

- **Isolated devices and the published per-run files.** Since the follow-up study the spectral step clusters only the devices that have at least one link; isolated devices become singleton segments. In the first paper the full adjacency matrix was clustered, where the embedding rows of isolated devices are numerical noise that can shift the labels of the other devices. The change alters the hybrid policy on 12 of the 54 grid topologies (all of them topologies with isolated devices; at most 0.011 in FBR and 0.032 in weighted LMI reduction on a single topology, e.g. the large-scale mean FBR at σ = 2 moves from 1.45% to 1.75%), so the per-run files under `reports/<seed>/` differ slightly from those published with the first paper; check out `paper-1-kbont-2026` for the latter. The new convention also makes the spectral results more reproducible across platforms, though not completely at σ = 1 (see below).
- **Reproducibility across platforms and library versions.** All reported numbers except the synthesis timings in `reports/comparison_pi/` come from one reference machine (macOS, Accelerate BLAS, the versions pinned in `requirements.txt`). `reports/comparison_xplat/` holds reruns in a second environment (Linux, OpenBLAS, scikit-learn 1.9.1, NetworkX 3.7; Leiden not installed): the policy metrics of the spectral variants, greedy CNM and pruning-only are identical on all 270 rows, while Louvain differs on 22 of 54 rows (cell means move by at most 0.010 in FBR). The cause is the NetworkX version, not the platform: NetworkX's Louvain is pure Python and its code changed between 3.6.1 and 3.7. With the Louvain module of 3.6.1 loaded into the second environment (`reports/comparison_xplat/louvain_nx361/`) all 54 Louvain rows coincide and the policy metrics of all 324 rows agree, so keep NetworkX at the pinned version to reproduce the Louvain rows. The spectral rows are not fully platform-independent at σ = 1: in a separate run on Linux with single-threaded OpenBLAS and the pinned versions (its tables are not included here) two topologies gave a different policy, `hybrid_eigengap` on small / seed 200 (FBR 0.200 instead of 0.240) and `hybrid` on medium / seed 100 (0.007 instead of 0.000), while all spectral rows at σ ≥ 2 coincide. Leiden was checked on a second platform only for the six large-scale topologies at σ ∈ {2, 3}: on a Raspberry Pi 4 with the pinned versions its policies, like those of the other four variants timed there, have the same number of edges and of falsely blocked flows as in `reports/comparison/results.csv`. The topology generator reproduces all 54 grid topologies exactly in both environments.
- In the paper-1 pipeline the number of spectral clusters is set equal to the ground-truth number of zones used by the topology generator (a single `--n_clusters` argument feeds both). Automatic selection via the eigengap heuristic is implemented in `src/cluster_selection.py` (pass `n_clusters=None`); its behaviour and limits are studied by `src/compare_methods.py`.
- The noise intensity σ enters generation twice: it scales the per-device budget of noise-edge attempts and the acceptance probability of each attempt. Since base role-pair probabilities are capped at 0.30, the acceptance component saturates around σ ≈ 3.3, so noise growth at high σ comes mostly from the attempt budget.
- Small networks (~30 devices) are markedly more sensitive to noise due to graph sparsity; see the paper's discussion of FBR variance.

## Repository layout

| Path | Purpose |
|---|---|
| `src/main.py` | Single-run entry point: topology → policy → metrics → plots |
| `src/iot_models.py` | Device model hierarchy: roles, levels, criticality |
| `src/constants.py` | Protocol patterns and role-pair noise priors |
| `src/gen_topology.py` | Role-aware topology generator with controlled noise |
| `src/policy_synthesizer.py` | Spectral clustering + pruning rules |
| `src/cluster_selection.py` | Automatic cluster count (eigengap heuristic) |
| `src/metrics.py` | Security and efficiency metrics |
| `src/run_experiment.py` | Experiment grid runner |
| `src/compare_methods.py` | Clustering-method comparison experiment (paper 2) |
| `src/verify_pruning_neutrality.py`, `src/ablation_kmax.py`, `src/sweep_resolution.py`, `src/node_optimality.py`, `src/false_block_breakdown.py`, `src/segment_roles.py`, `src/rule_scope.py` | Paper-2 controls and mechanism analyses |
| `src/fresh_seeds.py` | Robustness run on 30 fresh seeds with confidence intervals |
| `src/make_tables.py` | Prints the paper's tables from the result CSVs |
| `src/paper2_figures.py` | Draws Figures 1–4 of the follow-up paper from the result CSVs |
| `src/bench_pi.py` | Synthesis cost of one policy on edge hardware (Raspberry Pi 4) |
| `src/diff_runs.py` | Column-wise comparison of two result files |
| `src/metrics_collector.py` | Merges per-run metrics into summary tables |
| `src/scientific_plotting.py` | Publication figures (mean ± 95% CI) |
| `src/plot_topology.py`, `src/plot_metrics.py`, `src/analytics.py` | Auxiliary visualization |
| `reports/` | Metrics tables and paper figures |
| `reports/comparison/` | Paper-2 result tables (reference machine) |
| `reports/paper2_figures/` | Figures 1–4 of the follow-up paper (PDF and PNG) |
| `reports/comparison_v1/` | The same comparison before the schema extension, kept for `diff_runs.py` |
| `reports/comparison_xplat/` | The paper-2 tables rerun in a second environment (as installed, and with the pinned Louvain module) |
| `reports/comparison_pi/` | Raspberry Pi 4 timings: raw runs, medians and the environment |
| `tests/` | Functional test suite (`python -m pytest`) |

## Citing

If you use this tool in your research, please cite the paper above (see `CITATION.cff`).

## Authors

- **Ivan Niedielnitsev** — PhD student, Kharkiv National University of Radio Electronics ([ORCID 0009-0004-5265-3561](https://orcid.org/0009-0004-5265-3561))
- Scientific supervisor: **Prof. Ivan Antipov**, Dr.Sc., Kharkiv National University of Radio Electronics ([ORCID 0000-0002-9754-4412](https://orcid.org/0000-0002-9754-4412))

## License

[MIT](LICENSE)
