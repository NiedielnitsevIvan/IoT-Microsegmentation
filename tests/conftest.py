"""
Shared test setup: puts src/ on the import path (the modules import each other
as top-level names), forces a headless matplotlib backend and builds small
synthetic topologies.

IOT_SRC=/path/to/src runs the suite against another copy of src/ - used to
check that a test actually fails when the code under test is broken.
"""

import json
import os
import sys
from pathlib import Path

import pytest

os.environ.setdefault("MPLBACKEND", "Agg")

ROOT = Path(__file__).resolve().parent.parent
SRC = Path(os.environ.get("IOT_SRC", ROOT / "src")).resolve()
sys.path.insert(0, str(SRC))

from gen_topology import TopologyGenerator  # noqa: E402
from run_experiment import SCALES  # noqa: E402


@pytest.fixture(scope="session")
def src_dir():
    return SRC


@pytest.fixture(scope="session")
def make_topology(tmp_path_factory):
    """Generate a topology once per parameter set and hand out fresh copies.

    make_topology(scale="small", seed=100, noise=1.0) -> (topo_dict, json_path)
    The generator is called exactly as run_experiment.py/main.py call it
    (n_zones = the scale's n_clusters). Every call returns a new dict parsed
    from the JSON file, so tests may mutate it freely.
    """
    cache = {}

    def build(scale="small", seed=100, noise=1.0):
        key = (scale, seed, noise)
        if key not in cache:
            params = dict(SCALES[scale])
            n_zones = params.pop("n_clusters")
            path = tmp_path_factory.mktemp(f"topo_{scale}_{seed}") / f"topology_{noise:.2f}.json"
            TopologyGenerator(str(path), seed=seed, noise_scale=noise, n_zones=n_zones,
                              **params).generate_topology()
            cache[key] = path
        path = cache[key]
        return json.loads(path.read_text()), path

    return build
