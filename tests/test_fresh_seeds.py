"""
Functional tests for src/fresh_seeds.py: the in-memory generator (it must be
the grid's generator), the label-assignment control, the policy rows (checked
against compare_methods.process_topology on the same topology), the resumable
run and the summary statistics.

Run: python -m pytest tests/test_fresh_seeds.py
"""

import json
import tempfile

import numpy as np
import pandas as pd
import pytest

import compare_methods as cm
import fresh_seeds as fs
from cluster_selection import spectral_labels
from run_experiment import SCALES

VARIANTS = ["hybrid", "hybrid_eigengap", "louvain", "greedy", "pruning_only", "spectral_matched",
            "eigengap_kmeans", "eigengap_qr"] + (["leiden"] if cm.HAVE_LEIDEN else [])
SHARED = ["hybrid", "hybrid_eigengap", "louvain", "greedy", "pruning_only"] + (["leiden"] if cm.HAVE_LEIDEN else [])


def test_fresh_seed_list_skips_the_grid_seeds():
    assert fs.fresh_seed_list(3) == [1, 2, 3] and fs.fresh_seed_list(0) == []
    seeds = fs.fresh_seed_list(300)
    assert len(seeds) == 297 and not set(seeds) & {100, 200, 300} and seeds[98:100] == [99, 101]


def test_generate_is_the_grid_generator(make_topology, capsys, tmp_path, monkeypatch):
    topo, _ = make_topology("small", 100, 2.0)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    capsys.readouterr()
    assert fs.generate("small", 100, 2.0) == topo                      # same parameters as run_experiment.py
    assert capsys.readouterr().out == "" and list(tmp_path.iterdir()) == []   # silent, nothing left on disk
    assert fs.generate("small", 7, 2.0) == fs.generate("small", 7, 2.0)
    assert fs.generate("small", 7, 2.0) != fs.generate("small", 8, 2.0)
    assert len(fs.generate("medium", 7, 1.0)["nodes"]) == 327


def test_label_assignment_keeps_isolated_devices_out(make_topology):
    topo, _ = make_topology("small", 100, 1.0)
    g = cm.undirected_graph(topo)
    isolated = [v for v in g.nodes if g.degree(v) == 0]
    assert isolated
    assert fs.spectral_labels_assign(topo, 100, 3, "discretize") == spectral_labels(topo, 100, 3)
    for assign in ("kmeans", "cluster_qr"):
        labels = fs.spectral_labels_assign(topo, 100, 3, assign)
        assert set(labels) == {n["id"] for n in topo["nodes"]}
        clustered = {labels[v] for v in g.nodes if g.degree(v) > 0}
        assert clustered <= {0, 1, 2} and len(clustered) >= 2
        assert sorted(labels[v] for v in isolated) == sorted(set(labels[v] for v in isolated))   # singletons
        assert not clustered & {labels[v] for v in isolated}


def test_policy_rows_match_the_main_experiment(tmp_path, monkeypatch, make_topology):
    topo, _ = make_topology("small", 100, 1.0)           # a topology with isolated devices
    g = cm.undirected_graph(topo)
    assert any(g.degree(v) == 0 for v in g.nodes)
    path = tmp_path / "data" / "100" / "small" / "topology_1_00.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(topo))
    monkeypatch.setattr(cm, "DATA", tmp_path / "data")
    reference, spectrum = cm.process_topology("small", 100, 1.0)
    ref = {r["variant"]: r for r in reference}

    rows = fs.policy_rows("small", 100, 1.0, topo, spectrum["k_auto"])
    by = {r["variant"]: r for r in rows}
    assert list(by) == VARIANTS
    for v in SHARED:
        assert (by[v]["scale"], by[v]["seed"], by[v]["noise"]) == ("small", 100, 1.0)
        assert by[v]["segments"] == ref[v]["n_clusters"]
        assert (by[v]["E_total"], by[v]["E_policy"]) == (ref[v]["E_total"], ref[v]["E_policy"])
        for c in ("FBR", "wLMI_reduction", "PCR"):                     # the main experiment stores four decimals
            assert by[v][c] == pytest.approx(ref[v][c], abs=5.1e-5), (v, c)
    po = by["pruning_only"]
    assert po["segments"] == 0 and po["FBR"] == 0.0 and not any(k.startswith("seg_") for k in po)
    for v in VARIANTS:
        if v != "pruning_only":
            assert sum(by[v][f"seg_{k}"] for k in fs.KINDS) == by[v]["segments"] > 0
    # matched granularity: spectral clustering at the size of Louvain's default partition
    assert by["spectral_matched"]["segments"] == max(2, by["louvain"]["segments"])
    # the label-assignment controls use the eigengap-selected k
    assert by["eigengap_kmeans"]["segments"] == by["hybrid_eigengap"]["segments"] == spectrum["k_auto"]
    assert 2 <= by["eigengap_qr"]["segments"] <= spectrum["k_auto"]


@pytest.fixture
def small_only(tmp_path, monkeypatch):
    out = tmp_path / "out"
    for name, value in {"OUT_DIR": out, "K_CSV": out / "k.csv", "POL_CSV": out / "policies.csv",
                        "SUMMARY_CSV": out / "summary.csv", "EXP_SCALES": {"small": SCALES["small"]},
                        "OP_SCALES": ("small",)}.items():
        monkeypatch.setattr(fs, name, value)
    return out


def test_run_is_resumable(small_only, capsys):
    fs.run(2)
    k, pol = pd.read_csv(fs.K_CSV), pd.read_csv(fs.POL_CSV)
    assert list(k.columns) == ["scale", "seed", "noise", "n_devices", "n_isolated", "E_total", "k_true",
                               "k_auto", "k_max", "gap"]
    assert len(k) == 10 and sorted(k.seed.unique()) == [1, 2] and sorted(k.noise.unique()) == [1, 2, 3, 4, 5]
    assert (k.n_devices == 31).all() and (k.k_true == 2).all() and (k.k_max == 6).all()
    assert ((k.k_auto >= 2) & (k.k_auto <= k.k_max)).all() and (k.gap > 0).all()
    assert len(pol) == 4 * len(VARIANTS) and sorted(pol.noise.unique()) == [2.0, 3.0]
    assert pol.groupby(["seed", "noise"]).variant.apply(list).map(lambda v: v == VARIANTS).all()
    merged = pol[pol.variant == "hybrid_eigengap"].merge(k, on=["scale", "seed", "noise"])
    assert (merged.segments == merged.k_auto).all() and (merged.E_total_x == merged.E_total_y).all()
    out = capsys.readouterr().out
    assert out.count("policies done") == 4 and "[small] selection done" in out and "[resume]" not in out

    before = (fs.K_CSV.read_bytes(), fs.POL_CSV.read_bytes())
    fs.run(2)                                                          # nothing left to do
    assert (fs.K_CSV.read_bytes(), fs.POL_CSV.read_bytes()) == before
    out = capsys.readouterr().out
    assert "[resume] selection rows: 10, policy topologies: 4" in out and "policies done" not in out

    fs.run(3)                                                          # a third seed is appended
    k3, pol3 = pd.read_csv(fs.K_CSV), pd.read_csv(fs.POL_CSV)
    assert len(k3) == 15 and len(pol3) == 6 * len(VARIANTS)
    assert set(k3[~k3.seed.isin([1, 2])].seed) == {3}
    pd.testing.assert_frame_equal(k3[k3.seed != 3].sort_values(["noise", "seed"]).reset_index(drop=True),
                                  k.sort_values(["noise", "seed"]).reset_index(drop=True))
    assert capsys.readouterr().out.count("small/3/") == 2

    # an interrupted run that lost one policy block recomputes that block only
    lost = (pol3.seed == 3) & (pol3.noise == 3.0)
    pol3[~lost].to_csv(fs.POL_CSV, index=False)
    selection = fs.K_CSV.read_bytes()
    fs.run(3)
    out = capsys.readouterr().out
    assert out.count("policies done") == 1 and "small/3/3.0: k_auto=" in out
    assert fs.K_CSV.read_bytes() == selection
    cols = list(pol3.columns)
    again = pd.read_csv(fs.POL_CSV)
    pd.testing.assert_frame_equal(again.sort_values(["seed", "noise", "variant"]).reset_index(drop=True)[cols],
                                  pol3.sort_values(["seed", "noise", "variant"]).reset_index(drop=True))


def test_ci95():
    mean, half = fs.ci95([1, 2, 3, 4])
    assert mean == 2.5 and half == pytest.approx(1.96 * np.std([1, 2, 3, 4], ddof=1) / 2)
    assert fs.ci95([0.3]) == (0.3, 0.0) and fs.ci95([5, 5, 5]) == (5.0, 0.0)


def hand_made_tables():
    """Four operating-range topologies (seeds 1, 2 x sigma 2, 3) of one scale."""
    keys = [(1, 2.0), (2, 2.0), (1, 3.0), (2, 3.0)]
    k_auto = dict(zip(keys, (7, 7, 3, 8)))                              # one collapsed selection
    k = [{"scale": "small", "seed": seed, "noise": noise, "n_devices": 31, "n_isolated": 0, "E_total": 60,
          "k_true": 2, "k_auto": k_auto.get((seed, noise), 2), "k_max": 6, "gap": 0.3}
         for noise in (1.0, 2.0, 3.0, 4.0, 5.0) for seed in (1, 2)]
    fbr = {"pruning_only": (0, 0, 0, 0), "hybrid": (.03, .03, .03, .03), "hybrid_eigengap": (.01, .02, .03, .04),
           "spectral_matched": (.02, .02, .02, .02), "louvain": (.11, .12, .13, .02), "greedy": (.2, .2, .2, .2),
           "eigengap_kmeans": (.01, .02, .03, .04), "eigengap_qr": (.02, .03, .04, .05)}
    red = {"pruning_only": .2, "hybrid": .6, "hybrid_eigengap": .5, "spectral_matched": .55, "louvain": .55,
           "greedy": .6, "eigengap_kmeans": .5, "eigengap_qr": .5}
    pol = []
    for i, (seed, noise) in enumerate(keys):
        for v in fbr:
            row = {"scale": "small", "seed": seed, "noise": noise, "variant": v,
                   "segments": 0 if v == "pruning_only" else (k_auto[(seed, noise)] if "eigengap" in v else 4),
                   "E_total": 60, "E_policy": 50, "FBR": fbr[v][i], "wLMI_reduction": red[v] + (0.1 if noise == 3.0 else 0),
                   "PCR": 0.8}
            if v != "pruning_only":
                row.update({"seg_sensing": 3, "seg_video": 1, "seg_control": 1,
                            "seg_mixed": int(v == "hybrid_eigengap" and i == 2), "seg_other": 0})
            pol.append(row)
    return pd.DataFrame(k), pd.DataFrame(pol)


def test_summarize_hand_made_tables(small_only, capsys):
    small_only.mkdir()
    k, pol = hand_made_tables()
    k.to_csv(fs.K_CSV, index=False)
    pol.to_csv(fs.POL_CSV, index=False)
    fs.summarize()
    out = capsys.readouterr().out
    s = pd.read_csv(fs.SUMMARY_CSV)
    assert list(s.columns) == ["section", "scale", "item", "mean", "ci95", "n", "unit"]

    def item(section, name):
        [row] = s[(s.section == section) & (s["item"] == name)].itertuples()
        return row.mean, row.ci95, row.n

    assert item("selection", "k_auto == k_true (count)") == (6, 0, 10)          # the sigma 1, 4, 5 rows
    half = round(1.96 * float(np.std([.01, .02, .03, .04], ddof=1)) / 2, 6)
    assert item("level", "FBR hybrid_eigengap") == (0.025, half, 4)
    assert item("level", "FBR pruning_only") == (0, 0, 4)
    assert item("level", "wLMI_reduction hybrid")[0] == 0.65
    assert item("level", "segments hybrid_eigengap")[0] == 6.25 and item("level", "segments louvain") == (4, 0, 4)
    # lower than Louvain on three topologies, lower than CNM on all four -> below both on three
    assert item("ordering", "eigengap FBR < all modularity baselines (count)") == (3, 0, 4)
    assert item("ordering", "eigengap FBR < louvain (count)")[0] == 3
    assert item("ordering", "eigengap FBR < greedy (count)")[0] == 4
    assert item("ordering", "eigengap FBR < oracle (count)")[0] == 2 and item("ordering", "eigengap FBR == oracle (count)")[0] == 1
    # paired differences in percentage points; the between-topology spread cancels
    assert item("paired", "wLMI_reduction hybrid_eigengap - hybrid") == (-10, 0, 4)
    assert item("paired", "wLMI_reduction hybrid_eigengap - pruning_only") == (30, 0, 4)
    mean, ci, n = item("paired", "FBR hybrid_eigengap - louvain")
    diffs = [-10, -10, -10, 2]
    assert (mean, n) == (-7, 4) and ci == round(1.96 * float(np.std(diffs, ddof=1)) / 2, 6)
    assert item("paired", "FBR eigengap_qr - hybrid_eigengap") == (1, 0, 4)
    # the unpaired spread of the reduction inside one cell (two seeds per sigma here: identical values)
    assert item("spread", "within-cell SD of wLMI_reduction at sigma 2 (mean over variants)") == (0, 0, 2)
    # segment kinds of the automatic spectral partition, and the collapsed selection
    assert item("segments", "eigengap segments of kind sensing (total)") == (12, 0, 4)
    assert item("segments", "eigengap segments of kind mixed (total)")[0] == 1
    assert item("segments", "eigengap partitions without a mixed segment (count)") == (3, 0, 4)
    assert item("selection", "k_auto == 7 at the operating range (count)") == (2, 0, 4)
    assert item("collapse", "operating-range topologies with k_auto <= 4 (count)") == (1, 0, 4)
    assert item("collapse", "FBR hybrid_eigengap where k_auto <= 4") == (0.03, 0, 1)
    assert item("collapse", "wLMI_reduction hybrid where k_auto <= 4") == (0.7, 0, 1)
    assert item("collapse", "FBR hybrid_eigengap where k_auto > 4")[::2] == (round((.01 + .02 + .04) / 3, 6), 3)
    assert "automatic spectral FBR below every modularity baseline (louvain, greedy) on 3 of 4" in out
    assert "collapsed selection (k* <= 4) on 1 of 4 operating-range topologies" in out
    assert "eigengap selection on 10 fresh topologies" in out and f"[summary] {fs.SUMMARY_CSV}" in out


def test_summary_only_rebuilds_from_the_stored_tables(small_only, capsys):
    fs.run(2)
    fs.summarize()
    first = fs.SUMMARY_CSV.read_bytes()
    tables = (fs.K_CSV.read_bytes(), fs.POL_CSV.read_bytes())
    fs.SUMMARY_CSV.unlink()
    capsys.readouterr()
    fs.summarize()
    assert fs.SUMMARY_CSV.read_bytes() == first and (fs.K_CSV.read_bytes(), fs.POL_CSV.read_bytes()) == tables
    out = capsys.readouterr().out
    assert "=== small: operating range, 4 fresh topologies (mean +/- 95% CI) ===" in out
    s = pd.read_csv(fs.SUMMARY_CSV)
    assert s[(s.section == "level") & (s["item"] == "FBR pruning_only")]["mean"].tolist() == [0.0]
