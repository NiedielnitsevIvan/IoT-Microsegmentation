"""
Functional tests for the pipeline entry points: main.py as a CLI (topology ->
policy -> metrics + plots), run_experiment (one config for real, the full
__main__ sweep with the process boundary recorded), run_subprocess and the
metrics_collector merges.

The tiny network (19 devices, seed 7, noise 1.0, 2 clusters) is connected and
its policy is the same for every clustering seed tried (0, 1, 7, 42, 43, 99,
123, 2024); connectivity alone does not guarantee that. With the default whitelist the
required flow S2 -> H1 crosses the two clusters and is filtered out (FB = 1);
whitelisting "hub" keeps it.

Run: python -m pytest tests/test_pipeline.py
"""

import json
import runpy
import struct
import subprocess
import sys
from collections import Counter
from itertools import product

import pandas as pd
import pytest

import metrics_collector
import run_experiment as rexp
from gen_topology import TopologyGenerator
from metrics import MetricsAnalyzer
from metrics_collector import load_data, merge_metrics_by_noise, merge_metrics_by_scale
from policy_synthesizer import PolicySynthesizer

PNG = b"\x89PNG\r\n\x1a\n"
TINY_COUNTS = dict(n_sensors=6, n_cameras=3, n_actuators=3, n_hubs=2,
                   n_controllers=2, n_nvr=1, n_gateways=1, n_cloud=1)
TINY_ARGS = ["--seed", "7", "--noise_scale", "1.0", "--n_clusters", "2"] + [
    arg for k, v in TINY_COUNTS.items() for arg in (f"--{k}", str(v))]
METRICS = ["E_total", "E_policy", "ASR", "wASR", "LMI_full", "LMI_policy", "wLMI_full",
           "wLMI_policy", "LMI_reduction", "wLMI_reduction", "FB", "FBR", "PC", "PCR", "N_devices"]
SEEDS = [100, 200, 300]
SCALES = ["small", "medium", "large"]
NOISES = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
NOISE_TAGS = ["0_00", "1_00", "2_00", "3_00", "4_00", "5_00"]


def run_main(src_dir, cwd, *args):
    result = subprocess.run([sys.executable, str(src_dir / "main.py"), *args],
                            cwd=cwd, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    return result.stdout


def run_tiny(src_dir, out_dir, *extra):
    paths = {"topology": out_dir / "net" / "topo.json",
             "policy": out_dir / "net" / "policy.csv",
             "metrics": out_dir / "rep" / "metrics.csv"}
    stdout = run_main(src_dir, out_dir, *TINY_ARGS, *extra,
                      "--topology_out", str(paths["topology"]),
                      "--policy_out", str(paths["policy"]),
                      "--metrics_out", str(paths["metrics"]))
    return paths, stdout


def edge_set(records):
    return {(r["src"], r["dst"], r["proto"], int(r["port"])) for r in records}


def policy_edges(path):
    return edge_set(pd.read_csv(path).to_dict("records"))


def is_png(path):
    return path.read_bytes()[:8] == PNG


def png_size(path):
    return struct.unpack(">II", path.read_bytes()[16:24])


@pytest.fixture(scope="module")
def tiny(src_dir, tmp_path_factory):
    return run_tiny(src_dir, tmp_path_factory.mktemp("tiny"))


def test_main_writes_every_output(tiny):
    paths, _ = tiny
    out_dir = paths["topology"].parent.parent
    assert sorted(p.relative_to(out_dir).as_posix() for p in out_dir.rglob("*") if p.is_file()) == [
        "net/policy.csv", "net/topo.json", "net/topo.png", "rep/metrics.csv", "rep/metrics_plot.png"]
    assert is_png(out_dir / "net" / "topo.png")
    assert is_png(out_dir / "rep" / "metrics_plot.png")
    width, height = png_size(out_dir / "net" / "topo.png")
    assert abs(width - 12000) < 600 and abs(height - 8000) < 600  # 2400x1600 canvas at dpi 500, trimmed


def test_main_topology_follows_cli_arguments(tiny, tmp_path):
    paths, _ = tiny
    topo = json.loads(paths["topology"].read_text())
    assert Counter(n["role"] for n in topo["nodes"]) == {
        "sensor": 6, "camera": 3, "actuator": 3, "hub": 2, "controller": 2, "nvr": 1, "gateway": 1, "cloud": 1}
    ref = tmp_path / "ref.json"
    TopologyGenerator(str(ref), seed=7, noise_scale=1.0, n_zones=2, **TINY_COUNTS).generate_topology()
    assert topo == json.loads(ref.read_text())


def test_main_passes_every_count_to_its_own_role(src_dir, tmp_path):
    # pairwise-distinct counts: the tiny and default runs repeat values (cameras = actuators, ...)
    counts = dict(n_sensors=8, n_cameras=7, n_actuators=6, n_hubs=5, n_controllers=4, n_nvr=3,
                  n_gateways=2, n_cloud=1)
    run_main(src_dir, tmp_path, "--n_clusters", "3", "--topology_out", "topo.json", "--policy_out", "policy.csv",
             "--metrics_out", "metrics.csv", *[arg for k, v in counts.items() for arg in (f"--{k}", str(v))])
    topo = json.loads((tmp_path / "topo.json").read_text())
    assert Counter(n["role"] for n in topo["nodes"]) == {
        "sensor": 8, "camera": 7, "actuator": 6, "hub": 5, "controller": 4, "nvr": 3, "gateway": 2, "cloud": 1}
    assert {n["zone"] for n in topo["nodes"] if n["role"] != "cloud"} == {1, 2, 3}
    assert pd.read_csv(tmp_path / "metrics.csv").iloc[0]["N_devices"] == 36


def test_main_policy_is_the_synthesized_subset_of_topology(tiny, tmp_path):
    paths, _ = tiny
    topo = json.loads(paths["topology"].read_text())
    policy = pd.read_csv(paths["policy"])
    assert list(policy.columns) == ["src", "dst", "proto", "port", "required"]
    assert set(policy["required"]) == {1}
    assert policy_edges(paths["policy"]) <= edge_set(topo["edges"])
    ref = PolicySynthesizer(str(tmp_path / "ref.csv"), topo_json=topo, seed=7,
                            noise_scale=1.0, n_clusters=2).synthesize()
    assert policy_edges(paths["policy"]) == edge_set(ref)
    assert ("S2", "H1", "MQTT", 1883) not in policy_edges(paths["policy"])


def test_main_metrics_match_recomputation(tiny):
    paths, stdout = tiny
    saved = pd.read_csv(paths["metrics"])
    assert list(saved.columns) == METRICS and len(saved) == 1
    row = saved.iloc[0].to_dict()
    assert row == MetricsAnalyzer(str(paths["topology"]), str(paths["policy"])).compute_all_metrics()
    assert (row["E_total"], row["E_policy"], row["PC"], row["FB"], row["N_devices"]) == (21, 17, 17, 1, 19)
    assert row["ASR"] == round(1 - 17 / 21, 4)
    assert "Computed Metrics:" in stdout and " - FB: 1\n" in stdout and " - N_devices: 19\n" in stdout


def test_main_whitelist_roles_opens_cross_cluster_flows(src_dir, tmp_path, tiny):
    paths, stdout = run_tiny(src_dir, tmp_path, "--whitelist_roles", "hub")
    topo = json.loads(paths["topology"].read_text())
    assert topo == json.loads(tiny[0]["topology"].read_text())
    ref = PolicySynthesizer(str(tmp_path / "ref.csv"), topo_json=topo, seed=7, noise_scale=1.0,
                            n_clusters=2, whitelist_roles=["hub"]).synthesize()
    policy = policy_edges(paths["policy"])
    assert policy == edge_set(ref)
    assert policy - policy_edges(tiny[0]["policy"]) == {("S2", "H1", "MQTT", 1883)}
    assert pd.read_csv(paths["metrics"]).iloc[0]["FB"] == 0
    assert "1. Spectral filtering:        0 deleted" in stdout


def test_main_default_arguments_and_output_paths(src_dir, tmp_path):
    run_main(src_dir, tmp_path)
    assert sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*") if p.is_file()) == [
        "data/42/policy_synthesis_1_00.csv", "data/42/topology_1_00.json", "data/42/topology_1_00.png",
        "reports/42/metrics_1_00.csv", "reports/42/metrics_1_00_plot.png"]
    topo = json.loads((tmp_path / "data/42/topology_1_00.json").read_text())
    assert Counter(n["role"] for n in topo["nodes"]) == {
        "sensor": 20, "camera": 8, "actuator": 8, "hub": 3, "controller": 3, "nvr": 2, "gateway": 1, "cloud": 1}
    assert {n["zone"] for n in topo["nodes"] if n["role"] != "cloud"} == {1, 2, 3, 4}
    assert pd.read_csv(tmp_path / "reports/42/metrics_1_00.csv").iloc[0]["N_devices"] == 46


def test_main_rejects_bad_arguments_through_run_subprocess(src_dir, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(RuntimeError, match="Subprocess failed"):
        rexp.run_subprocess([sys.executable, str(src_dir / "main.py"), "--seed", "abc"])
    assert "argument --seed: invalid int value: 'abc'" in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == []


def test_run_subprocess_reports_command_and_stderr_on_failure(capsys):
    cmd = [sys.executable, "-c", "import sys; sys.stderr.write('boom'); sys.exit(3)"]
    with pytest.raises(RuntimeError, match="Subprocess failed"):
        rexp.run_subprocess(cmd)
    assert capsys.readouterr().err == f"[ERROR] Command failed: {' '.join(cmd)}\nSTDERR:\nboom\n"


def test_run_subprocess_passes_through_stderr_of_successful_command(capsys):
    rexp.run_subprocess([sys.executable, "-c", "import sys; print('out'); sys.stderr.write('careful')"])
    assert capsys.readouterr() == ("", "careful\n")
    rexp.run_subprocess([sys.executable, "-c", "print('quiet')"])
    assert capsys.readouterr() == ("", "")
    rexp.run_subprocess([sys.executable, "-c", "import sys; sys.stderr.write('\\n  \\n')"])
    assert capsys.readouterr() == ("", "")


def test_run_subprocess_treats_a_child_killed_by_a_signal_as_failure(capsys):
    with pytest.raises(RuntimeError, match="Subprocess failed"):
        rexp.run_subprocess([sys.executable, "-c", "import os, signal; os.kill(os.getpid(), signal.SIGTERM)"])
    assert capsys.readouterr().err.startswith("[ERROR] Command failed: ")


@pytest.mark.slow
def test_run_experiment_runs_main_for_one_config(src_dir, tmp_path, monkeypatch, make_topology, capsys):
    (tmp_path / "src").symlink_to(src_dir)
    monkeypatch.chdir(tmp_path)
    rexp.run_experiment(scale_name="small", seed=100, noise_scale=0.5)

    assert "[INFO] Running experiment: scale=small, seed=100, noise_scale=0.5" in capsys.readouterr().out
    written = sorted(p.relative_to(tmp_path).as_posix() for d in ("data", "reports")
                     for p in (tmp_path / d).rglob("*") if p.is_file())
    assert written == [
        "data/100/small/policy_synthesis_0_50.csv", "data/100/small/topology_0_50.json",
        "data/100/small/topology_0_50.png",
        "reports/100/small/metrics_0_50.csv", "reports/100/small/metrics_0_50_plot.png"]
    topo = json.loads((tmp_path / "data/100/small/topology_0_50.json").read_text())
    assert topo == make_topology("small", seed=100, noise=0.5)[0]
    assert policy_edges(tmp_path / "data/100/small/policy_synthesis_0_50.csv") <= edge_set(topo["edges"])
    metrics = pd.read_csv(tmp_path / "reports/100/small/metrics_0_50.csv").iloc[0]
    assert (metrics["N_devices"], metrics["E_total"]) == (31, len(topo["edges"]))


COUNT_FLAGS = ["--n_sensors", "--n_cameras", "--n_actuators", "--n_hubs", "--n_controllers",
               "--n_nvr", "--n_gateways", "--n_cloud", "--n_clusters"]
SCALE_COUNTS = {"small": ["12", "6", "6", "2", "2", "1", "1", "1", "2"],
                "medium": ["255", "20", "40", "5", "3", "2", "1", "1", "4"],
                "large": ["600", "200", "60", "20", "25", "40", "5", "1", "12"]}


def run_experiment_script(src_dir, tmp_path, monkeypatch, calls, fail_at=None):
    """Run run_experiment.py as __main__, recording the commands into calls instead of spawning them.

    The real sweep is 54 pipelines including 951-device ones (minutes), so only the
    process boundary is replaced; call number fail_at exits with status 1.
    """
    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 1 if len(calls) == fail_at else 0, "", "")

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.chdir(tmp_path)
    runpy.run_path(str(src_dir / "run_experiment.py"), run_name="__main__")


def test_run_experiment_script_sweeps_every_config_then_merges_and_plots(src_dir, tmp_path, monkeypatch, capsys):
    calls = []
    run_experiment_script(src_dir, tmp_path, monkeypatch, calls)
    assert calls[-2:] == [[sys.executable, "src/metrics_collector.py"], [sys.executable, "src/analytics.py"]]
    runs = calls[:-2]
    assert len(runs) == 54 and {tuple(c[:2]) for c in runs} == {(sys.executable, "src/main.py")}
    args = [dict(zip(c[2::2], c[3::2])) for c in runs]
    configs = [(a["--topology_out"].split("/")[2], int(a["--seed"]), float(a["--noise_scale"])) for a in args]
    assert configs == list(product(SCALES, SEEDS, NOISES))
    for (scale, seed, noise), a in zip(configs, args):
        tag = NOISE_TAGS[NOISES.index(noise)]
        assert [a[f] for f in COUNT_FLAGS] == SCALE_COUNTS[scale]
        assert (a["--topology_out"], a["--policy_out"], a["--metrics_out"]) == (
            f"data/{seed}/{scale}/topology_{tag}.json", f"data/{seed}/{scale}/policy_synthesis_{tag}.csv",
            f"reports/{seed}/{scale}/metrics_{tag}.csv")
    assert capsys.readouterr().out.count("[INFO] Running experiment: ") == 54
    assert list(tmp_path.iterdir()) == []


def test_run_experiment_script_stops_at_the_first_failed_run(src_dir, tmp_path, monkeypatch, capsys):
    calls = []
    with pytest.raises(RuntimeError, match="Subprocess failed"):
        run_experiment_script(src_dir, tmp_path, monkeypatch, calls, fail_at=2)
    assert [c[1] for c in calls] == ["src/main.py", "src/main.py"]
    assert capsys.readouterr().err.startswith(f"[ERROR] Command failed: {' '.join(calls[1])}\n")


def test_collector_expects_what_the_experiment_produces():
    assert list(rexp.SCALES) == metrics_collector.SCALES == SCALES
    assert rexp.SEEDS == metrics_collector.SEEDS == SEEDS
    assert rexp.NOISE_SCALES == metrics_collector.NOISE_SCALES == NOISES


def e_total(seed, scale, tag):
    return seed * 100 + SCALES.index(scale) * 10 + NOISE_TAGS.index(tag)


def fabricate_reports(root, skip=None):
    """One metrics_<tag>.csv per seed/scale/noise; E_total encodes which file a row came from."""
    for seed in SEEDS:
        for scale in SCALES:
            for tag in NOISE_TAGS:
                path = root / "reports" / str(seed) / scale / f"metrics_{tag}.csv"
                if path.relative_to(root).as_posix() == skip:
                    continue
                path.parent.mkdir(parents=True, exist_ok=True)
                row = {m: i + 0.5 for i, m in enumerate(METRICS)} | {"E_total": e_total(seed, scale, tag)}
                pd.DataFrame([row]).to_csv(path, index=False)


def assert_rows(path, scales, noises, e_totals):
    df = pd.read_csv(path)
    assert list(df.columns) == ["scale", "noise_scale"] + METRICS
    assert df["scale"].tolist() == scales
    assert df["noise_scale"].tolist() == noises
    assert df["E_total"].tolist() == e_totals
    assert df["N_devices"].tolist() == [METRICS.index("N_devices") + 0.5] * len(scales)


def test_merge_metrics_by_noise(tmp_path, monkeypatch):
    fabricate_reports(tmp_path)
    monkeypatch.chdir(tmp_path)
    merge_metrics_by_noise()
    for seed in SEEDS:
        for noise, tag in zip(NOISES, NOISE_TAGS):
            assert_rows(tmp_path / f"reports/{seed}/noise_merged_metrics_{tag}.csv",
                        SCALES, [noise] * 3, [e_total(seed, s, tag) for s in SCALES])
    assert not list(tmp_path.glob("reports/*/scale_merged_metrics*"))


def test_merge_metrics_by_scale(tmp_path, monkeypatch):
    fabricate_reports(tmp_path)
    monkeypatch.chdir(tmp_path)
    merge_metrics_by_scale()
    for seed in SEEDS:
        for scale in SCALES:
            assert_rows(tmp_path / f"reports/{seed}/scale_merged_metrics({scale}).csv",
                        [scale] * 6, NOISES, [e_total(seed, scale, t) for t in NOISE_TAGS])
    assert not list(tmp_path.glob("reports/*/noise_merged_metrics*"))


@pytest.mark.parametrize("merge", [merge_metrics_by_noise, merge_metrics_by_scale])
def test_merge_fails_on_missing_metrics_file(tmp_path, monkeypatch, merge):
    fabricate_reports(tmp_path, skip="reports/200/large/metrics_3_00.csv")
    monkeypatch.chdir(tmp_path)
    with pytest.raises(FileNotFoundError, match=r"File not found: reports/200/large/metrics_3_00\.csv"):
        merge()


def test_load_data(tmp_path):
    path = tmp_path / "m.csv"
    path.write_text("a,b\n1,x\n")
    assert load_data(path).to_dict("records") == [{"a": 1, "b": "x"}]
    with pytest.raises(FileNotFoundError, match="File not found: .*missing.csv"):
        load_data(tmp_path / "missing.csv")


def test_metrics_collector_script_writes_both_merges(src_dir, tmp_path):
    fabricate_reports(tmp_path)
    subprocess.run([sys.executable, str(src_dir / "metrics_collector.py")], cwd=tmp_path, check=True)
    merged = sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.glob("reports/*/*.csv"))
    assert merged == sorted(
        [f"reports/{s}/noise_merged_metrics_{t}.csv" for s in SEEDS for t in NOISE_TAGS]
        + [f"reports/{s}/scale_merged_metrics({c}).csv" for s in SEEDS for c in SCALES])
