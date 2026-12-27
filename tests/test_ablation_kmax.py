"""
Functional tests for src/ablation_kmax.py: the per-mode search bound, the
result rows of one topology (hand-computed on a ring of six hub+two-sensor
triangles), the resumable grid run, the aggregate table and the CLI.

Run: python -m pytest tests/test_ablation_kmax.py
"""

import json
import os
import re
import shutil
import subprocess
import sys

import networkx as nx
import numpy as np
import pandas as pd
import pytest

import ablation_kmax as ak
import compare_methods as cm
from run_experiment import NOISE_SCALES, SCALES, SEEDS

COLUMNS = ["scale", "seed", "noise", "mode", "k_max", "k_auto", "k_true", "gap", "time_s",
           "E_policy", "ASR", "wASR", "LMI_policy", "wLMI_policy", "LMI_reduction",
           "wLMI_reduction", "FB", "FBR", "PCR"]
AGG_COLUMNS = ["scale", "noise", "mode", "k_max", "k_auto", "k_auto_min", "k_auto_max",
               "wLMI_reduction", "FBR", "FBR_std", "PCR"]
METRICS = COLUMNS[9:]

# Ring of triangles, criticality: sensor 0.4, hub 0.7 (sum 9.0). Full topology:
# S<i>a reaches S<i>b + all 6 hubs, S<i>b the 6 hubs, a hub the 5 other hubs.
W_LMI_FULL = (6 * (4.6 / 8.6 + 4.2 / 8.6 + 3.5 / 8.3)) / 18
W_LMI_K6 = 12 * (0.7 / 8.6) / 18                      # every sensor reaches only its hub
W_LMI_K3 = 3 * (4.2 / 8.6 + 0.7 / 8.3) / 18           # pairs of triangles joined by one ring edge
RING_K6 = {"E_policy": 12, "ASR": 0.5, "wASR": 0.44, "LMI_policy": round(12 / 306, 4),
           "wLMI_policy": round(W_LMI_K6, 4), "LMI_reduction": round(1 - 12 / 108, 4),
           "wLMI_reduction": round(1 - W_LMI_K6 / W_LMI_FULL, 4), "FB": 0, "FBR": 0.0, "PCR": 0.5}
RING_K3 = {"E_policy": 15, "ASR": 0.375, "wASR": 0.3, "LMI_policy": round(21 / 306, 4),
           "wLMI_policy": round(W_LMI_K3, 4), "LMI_reduction": round(1 - 21 / 108, 4),
           "wLMI_reduction": round(1 - W_LMI_K3 / W_LMI_FULL, 4), "FB": 0, "FBR": 0.0, "PCR": 0.625}


def ring_of_triangles(ring_extra=1, isolated=()):
    """Six zones: sensors S<i>a, S<i>b -> hub H<i> (ground truth), a noise
    edge S<i>a -> S<i>b and a hub ring H<i> -> H<i+1> (noise by default)."""
    nodes, edges = [], []
    for i in range(1, 7):
        h, a, b = f"H{i}", f"S{i}a", f"S{i}b"
        nodes += [{"id": h, "role": "hub", "zone": i}, {"id": a, "role": "sensor", "zone": i},
                  {"id": b, "role": "sensor", "zone": i}]
        edges += [{"src": a, "dst": h, "proto": "MQTT", "port": 1883},
                  {"src": b, "dst": h, "proto": "MQTT", "port": 1883},
                  {"src": a, "dst": b, "proto": "HTTP", "port": 80, "extra": 1},
                  {"src": h, "dst": f"H{i % 6 + 1}", "proto": "HTTP", "port": 80, "extra": ring_extra}]
    nodes += [{"id": nid, "role": "camera", "zone": 1} for nid in isolated]
    return {"nodes": nodes, "edges": edges}


def write_topology(data, topo, scale="small", seed=100, noise=1.0):
    path = data / str(seed) / scale / (f"topology_{noise:.2f}".replace(".", "_") + ".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(topo))


def by_mode(rows):
    return {r["mode"]: r for r in rows}


@pytest.fixture
def data(monkeypatch, tmp_path):
    out = tmp_path / "reports" / "comparison"
    monkeypatch.setattr(ak, "DATA", tmp_path / "data")
    monkeypatch.setattr(ak, "OUT_DIR", out)
    monkeypatch.setattr(ak, "RESULTS", out / "ablation_kmax.csv")
    monkeypatch.setattr(ak, "AGGREGATED", out / "ablation_kmax_aggregated.csv")
    return tmp_path / "data"


@pytest.fixture
def grid(monkeypatch, make_topology, data):
    """Restrict the run grid and write the generated topologies it needs."""
    def use(scales=("small",), seeds=(100,), noises=(2.0,)):
        monkeypatch.setattr(ak, "EXP_SCALES", {s: SCALES[s] for s in scales})
        monkeypatch.setattr(ak, "SEEDS", list(seeds))
        monkeypatch.setattr(ak, "NOISE_SCALES", list(noises))
        for scale in scales:
            for seed in seeds:
                for noise in noises:
                    write_topology(data, make_topology(scale, seed, noise)[0], scale, seed, noise)
    return use


# ------------------------------------------------------------------ mode_k_max

@pytest.mark.parametrize("mode, n_total, n_connected, expected", [
    ("sqrt", 100, 100, 10),
    ("sqrt", 10_000, 10_000, 25),     # capped
    ("sqrt", 40, 4, 3),               # clamped to n_connected - 1
    ("sqrt", 4, 10, 3),               # floor of default_k_max: k_min + 1
    ("sqrt", 100, 50, 10),            # the bound counts isolated devices too
    ("2sqrt", 100, 100, 20),
    ("2sqrt", 951, 951, 62),          # no cap of 25
    ("2sqrt", 100, 12, 11),
    ("2sqrt", 100, 50, 20),
    ("unbounded", 100, 60, 59),
])
def test_mode_k_max(mode, n_total, n_connected, expected):
    assert ak.mode_k_max(mode, n_total, n_connected) == expected


def test_mode_k_max_rejects_unknown_mode():
    with pytest.raises(ValueError, match="3sqrt"):
        ak.mode_k_max("3sqrt", 100, 100)


# ------------------------------------------------------------ process_topology

def test_process_topology_hand_computed_ring(data):
    write_topology(data, ring_of_triangles())
    rows = ak.process_topology("small", 100, 1.0, ak.MODES)
    assert [r["mode"] for r in rows] == list(ak.MODES)
    assert all(list(r) == COLUMNS for r in rows)
    assert all((r["scale"], r["seed"], r["noise"], r["k_true"]) == ("small", 100, 1.0, 2) for r in rows)
    rows = by_mode(rows)
    # 18 devices: the sqrt bound (4) hides the six-triangle structure
    assert [(rows[m]["k_max"], rows[m]["k_auto"], rows[m]["gap"]) for m in ak.MODES] == \
        [(4, 3, 0.1404), (8, 6, 0.7071), (17, 6, 0.7071)]
    assert {k: rows["sqrt"][k] for k in METRICS} == RING_K3
    assert {k: rows["2sqrt"][k] for k in METRICS} == RING_K6
    assert {k: rows["unbounded"][k] for k in METRICS} == RING_K6


def test_process_topology_counts_cut_ground_truth_as_false_blocks(data):
    # the hub ring is now ground truth (18 edges): every cluster border cuts one
    write_topology(data, ring_of_triangles(ring_extra=0))
    rows = by_mode(ak.process_topology("small", 100, 1.0, ak.MODES))
    assert [(rows[m]["FB"], rows[m]["FBR"]) for m in ak.MODES] == [(3, 0.1667), (6, 0.3333), (6, 0.3333)]


def test_process_topology_isolated_devices_and_mode_subset(data):
    write_topology(data, ring_of_triangles(isolated=("C1",)))
    rows = ak.process_topology("small", 100, 1.0, ["unbounded", "sqrt"])
    assert [r["mode"] for r in rows] == ["unbounded", "sqrt"]
    un = rows[0]
    # the unbounded search stops at the 18 linked devices, LMI counts all 19
    assert (un["k_max"], un["k_auto"]) == (17, 6)
    assert (un["E_policy"], un["wASR"], un["LMI_policy"]) == (12, 0.44, round(12 / (19 * 18), 4))
    assert rows[1]["k_max"] == 4


def test_process_topology_missing_file(data):
    with pytest.raises(FileNotFoundError, match="topology_1_00.json"):
        ak.process_topology("small", 100, 1.0, ak.MODES)


# on medium/5.0 the k=7 partition depends on the spectral seed
@pytest.mark.parametrize("scale, noise", [("small", 3.0), ("medium", 5.0)])
def test_sqrt_mode_equals_compare_methods_eigengap_variant(monkeypatch, make_topology, data, scale, noise):
    # the docstring promise: same configuration as hybrid_eigengap in compare_methods
    monkeypatch.setattr(cm, "DATA", data)
    write_topology(data, make_topology(scale, 100, noise)[0], scale=scale, noise=noise)
    row = by_mode(ak.process_topology(scale, 100, noise, ["sqrt"]))["sqrt"]
    (ref,), spectrum = cm.process_topology(scale, 100, noise, only_variants={"hybrid_eigengap"})
    assert (row["k_auto"], row["k_max"], row["gap"]) == (ref["n_clusters"], spectrum["k_max"], spectrum["gap"])
    assert {k: row[k] for k in METRICS} == {k: ref[k] for k in METRICS}


def test_unbounded_search_overshoots_on_medium(make_topology, data):
    write_topology(data, make_topology("medium", 100, 5.0)[0], scale="medium", noise=5.0)
    rows = by_mode(ak.process_topology("medium", 100, 5.0, ak.MODES))
    assert [(rows[m]["k_max"], rows[m]["k_auto"], rows[m]["k_true"]) for m in ak.MODES] == \
        [(18, 7, 4), (36, 7, 4), (321, 64, 4)]
    assert rows["unbounded"]["FB"] > rows["sqrt"]["FB"] == rows["2sqrt"]["FB"]
    assert rows["unbounded"]["E_policy"] < rows["sqrt"]["E_policy"]


@pytest.mark.parametrize("seed", SEEDS)
def test_process_topology_invariants_on_generated_grid(make_topology, data, seed):
    for noise in NOISE_SCALES:
        topo = make_topology("small", seed, noise)[0]
        write_topology(data, topo, seed=seed, noise=noise)
        g = nx.Graph((e["src"], e["dst"]) for e in topo["edges"] if e["src"] != e["dst"])
        n_gt = len({cm.edge_key(e) for e in topo["edges"] if e.get("extra", 0) != 1})
        n_edges = len({cm.edge_key(e) for e in topo["edges"]})
        rows = by_mode(ak.process_topology("small", seed, noise, ak.MODES))
        assert rows["unbounded"]["k_max"] == g.number_of_nodes() - 1
        assert rows["sqrt"]["k_max"] <= rows["2sqrt"]["k_max"] <= rows["unbounded"]["k_max"]
        # nested search ranges: a looser bound can only find a larger gap
        assert rows["sqrt"]["gap"] <= rows["2sqrt"]["gap"] <= rows["unbounded"]["gap"]
        for r in rows.values():
            assert 2 <= r["k_auto"] <= r["k_max"]
            assert 0 <= r["FB"] <= n_gt and r["FBR"] == round(r["FB"] / n_gt, 4)
            assert 0 < r["E_policy"] <= n_edges and r["PCR"] == round(r["E_policy"] / n_edges, 4)
            assert r["ASR"] == pytest.approx(1 - r["PCR"], abs=1e-4)


# ------------------------------------------------------------------------ run

def read_results():
    return pd.read_csv(ak.RESULTS)


def test_run_writes_one_row_per_topology_and_mode(grid, capsys):
    grid(seeds=(100, 200), noises=(2.0, 3.0))
    ak.run(["small"])
    df = read_results()
    assert list(df.columns) == COLUMNS
    assert sorted(zip(df.seed, df.noise, df["mode"])) == sorted(
        (s, n, m) for s in (100, 200) for n in (2.0, 3.0) for m in ak.MODES)
    assert not ak.AGGREGATED.exists()
    out = capsys.readouterr().out
    assert "[resume]" not in out
    for (seed, noise), g in df.groupby(["seed", "noise"]):
        ks = ", ".join(f"{m}:k={k}(<= {k_max})" for m, k, k_max in zip(g["mode"], g.k_auto, g.k_max))
        assert re.search(rf"^small/{seed}/{noise}: {re.escape(ks)}, \d+\.\ds$", out, re.M)


def test_run_resume_skips_finished_topologies(grid, capsys):
    grid(seeds=(100, 200), noises=(2.0,))
    ak.run(["small"])
    first = ak.RESULTS.read_text()
    capsys.readouterr()
    ak.run(["small"])
    assert ak.RESULTS.read_text() == first
    assert capsys.readouterr().out == "[resume] 2 topologies already present\n"


def test_run_recomputes_only_missing_modes(grid):
    grid(seeds=(100, 200), noises=(2.0,))
    ak.run(["small"])
    full = read_results()
    missing = (full.seed == 200) & (full["mode"] == "2sqrt")
    full[~missing].to_csv(ak.RESULTS, index=False)
    ak.run(["small"])
    df = read_results()
    assert len(df) == 6 and not df.duplicated(["seed", "noise", "mode"]).any()
    assert "mode" not in set(df["mode"])  # header written once
    key = ["seed", "noise", "mode"]
    redo = df.sort_values(key).drop(columns="time_s").reset_index(drop=True)
    assert redo.equals(full.sort_values(key).drop(columns="time_s").reset_index(drop=True))


def test_run_restricts_to_requested_scales(grid, monkeypatch):
    grid(scales=("small",))
    monkeypatch.setattr(ak, "EXP_SCALES", SCALES)  # no medium/large data on disk
    ak.run(["small"])
    assert set(read_results().scale) == {"small"}


def test_run_without_scales_covers_every_scale(grid):
    grid(scales=("small", "medium"), noises=(5.0,))
    ak.run([])
    df = read_results()
    assert sorted(zip(df.scale, df["mode"])) == sorted((s, m) for s in ("small", "medium") for m in ak.MODES)


# ------------------------------------------------------------------ aggregate

def result_row(scale, seed, noise, mode, k_max, k_auto, wlmi_red, fbr, pcr):
    return {"scale": scale, "seed": seed, "noise": noise, "mode": mode, "k_max": k_max,
            "k_auto": k_auto, "wLMI_reduction": wlmi_red, "FBR": fbr, "PCR": pcr}


def test_aggregate_hand_computed(data, capsys):
    ak.OUT_DIR.mkdir(parents=True)
    pd.DataFrame([
        result_row("large", 100, 1.0, "sqrt", 20, 10, 0.5, 0.1, 0.4),
        result_row("large", 200, 1.0, "sqrt", 25, 12, 0.6, 0.3, 0.5),
        result_row("large", 300, 1.0, "sqrt", 27, 17, 1.0, 0.8, 0.9),
        result_row("small", 100, 1.0, "sqrt", 6, 5, 0.2, 0.0, 0.9),
        result_row("medium", 100, 5.0, "unbounded", 321, 64, 0.9, 0.6, 0.2),
        result_row("small", 100, 0.0, "unbounded", 28, 6, 0.0, 0.0, 1.0),
        result_row("small", 100, 0.0, "2sqrt", 12, 6, 0.0, 0.0, 1.0),
        result_row("small", 100, 0.0, "sqrt", 6, 6, 0.0, 0.0, 1.0),
    ]).to_csv(ak.RESULTS, index=False)
    ak.aggregate()
    agg = pd.read_csv(ak.AGGREGATED)
    assert list(agg.columns) == AGG_COLUMNS
    # scales in experiment order (not alphabetical), then noise, then mode
    assert list(zip(agg.scale, agg.noise, agg["mode"])) == [
        ("small", 0.0, "2sqrt"), ("small", 0.0, "sqrt"), ("small", 0.0, "unbounded"),
        ("small", 1.0, "sqrt"), ("medium", 5.0, "unbounded"), ("large", 1.0, "sqrt")]
    large = agg.iloc[-1]
    # skewed seeds, so a median or max would differ from the mean
    assert (large.k_max, large.k_auto, large.k_auto_min, large.k_auto_max) == (24, 13, 10, 17)
    assert (large.wLMI_reduction, large.FBR, large.FBR_std, large.PCR) == (0.7, 0.4, 0.3606, 0.6)
    assert agg.FBR_std.iloc[:-1].isna().all()  # a single seed has no spread
    assert capsys.readouterr().out == f"[aggregate] {ak.AGGREGATED} (6 rows)\n"


def test_aggregate_after_run(grid):
    grid(seeds=(100, 200, 300), noises=(2.0, 3.0))
    ak.run(["small"])
    ak.aggregate()
    agg = pd.read_csv(ak.AGGREGATED)
    assert list(zip(agg.noise, agg["mode"])) == [(n, m) for n in (2.0, 3.0) for m in sorted(ak.MODES)]
    # all 31 devices are linked at noise 2 and 3, for every seed
    assert set(zip(agg["mode"], agg.k_max)) == {("sqrt", 6), ("2sqrt", 12), ("unbounded", 30)}
    assert ((agg.k_auto_min <= agg.k_auto) & (agg.k_auto <= agg.k_auto_max)).all()
    assert agg.FBR_std.notna().all()


# ------------------------------------------------------------------------ CLI

def run_cli(src_dir, root, *args):
    """Run the script from a copy of src/, so DATA and OUT_DIR resolve under root."""
    shutil.copytree(src_dir, root / "src", ignore=shutil.ignore_patterns("__pycache__"))
    return subprocess.run([sys.executable, str(root / "src" / "ablation_kmax.py"), *args],
                          cwd=root, capture_output=True, text=True,
                          env={**os.environ, "MPLBACKEND": "Agg"})


def test_cli_runs_scale_grid_and_aggregates(src_dir, tmp_path, make_topology):
    for seed in SEEDS:
        for noise in NOISE_SCALES:
            write_topology(tmp_path / "data", make_topology("small", seed, noise)[0], seed=seed, noise=noise)
    proc = run_cli(src_dir, tmp_path, "small")
    assert proc.returncode == 0, proc.stderr
    out = tmp_path / "reports" / "comparison"
    df = pd.read_csv(out / "ablation_kmax.csv")
    agg = pd.read_csv(out / "ablation_kmax_aggregated.csv")
    assert len(df) == len(SEEDS) * len(NOISE_SCALES) * len(ak.MODES)
    assert list(agg.columns) == AGG_COLUMNS and len(agg) == len(NOISE_SCALES) * len(ak.MODES)
    assert np.array_equal(agg.noise.unique(), NOISE_SCALES)
    assert f"({len(agg)} rows)" in proc.stdout


def test_cli_aggregate_only(src_dir, tmp_path):
    out = tmp_path / "reports" / "comparison"
    out.mkdir(parents=True)
    results = out / "ablation_kmax.csv"
    pd.DataFrame([result_row("small", s, 1.0, "sqrt", 6, k, 0.1, 0.0, 0.9)
                  for s, k in ((100, 4), (200, 6))]).to_csv(results, index=False)
    before = results.read_text()
    proc = run_cli(src_dir, tmp_path, "--aggregate")  # no data/ at all: nothing is recomputed
    assert proc.returncode == 0, proc.stderr
    assert results.read_text() == before
    agg = pd.read_csv(out / "ablation_kmax_aggregated.csv")
    assert (len(agg), agg.k_auto[0], agg.k_auto_min[0], agg.k_auto_max[0]) == (1, 5, 4, 6)


def test_cli_rejects_unknown_scale(src_dir, tmp_path):
    proc = run_cli(src_dir, tmp_path, "small", "huge")
    assert proc.returncode == 2
    assert "unknown scale(s) ['huge']" in proc.stderr
    assert not (tmp_path / "reports").exists()
