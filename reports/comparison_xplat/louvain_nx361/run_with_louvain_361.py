"""Run a repository script with the Louvain implementation of NetworkX 3.6.1.

The reference machine pins NetworkX 3.6.1; the second environment has 3.7,
whose Louvain module differs. This wrapper loads louvain.py and quality.py of
a NetworkX 3.6.1 package directory in place of the installed Louvain
functions and then runs the given script unchanged, so that the run differs
from the reference machine in everything except the Louvain code.

Usage (from the repository root):
    python reports/comparison_xplat/louvain_nx361/run_with_louvain_361.py NX361_DIR src/compare_methods.py [script arguments]

NX361_DIR is the networkx/ package directory of NetworkX 3.6.1 (an unpacked
wheel, or site-packages/networkx of an environment that has it installed).
Where NetworkX 3.6.1 itself can be installed, none of this is needed.
"""
import re
import runpy
import sys
import types
from pathlib import Path

import networkx as nx


def load(path, name):
    """A module of the 3.6.1 tree as a standalone module (the backend-dispatch
    decorators are dropped: they would register with the installed version)."""
    source = re.sub(r"^@nx\._dispatchable.*\n", "", path.read_text(), flags=re.M)
    module = types.ModuleType(name)
    exec(compile(source, str(path), "exec"), module.__dict__)
    return module


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    nx361, script = Path(sys.argv[1]), sys.argv[2]
    sys.argv = [script] + sys.argv[3:]
    quality = load(nx361 / "algorithms" / "community" / "quality.py", "quality361")
    louvain = load(nx361 / "algorithms" / "community" / "louvain.py", "louvain361")
    louvain.modularity = quality.modularity
    nx.community.louvain_communities = louvain.louvain_communities
    nx.community.louvain_partitions = louvain.louvain_partitions
    print(f"[louvain 3.6.1] module from {nx361}, inside networkx {nx.__version__}", flush=True)
    sys.path.insert(0, str(Path(script).resolve().parent))
    runpy.run_path(script, run_name="__main__")
