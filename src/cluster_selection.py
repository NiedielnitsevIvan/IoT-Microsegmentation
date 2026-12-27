"""
Automatic selection of the number of spectral clusters (eigengap heuristic).

The heuristic inspects the spectrum of the symmetric normalized Laplacian
    L_sym = I - D^{-1/2} A D^{-1/2}
of the same binary symmetric adjacency matrix that PolicySynthesizer feeds
into sklearn SpectralClustering, and picks
    k* = argmax_{k_min <= k <= k_max} (lambda_{k+1} - lambda_k).

The search range is bounded by k_max = min(25, round(sqrt(n))): the number of
functional zones in realistic IoT deployments grows sublinearly with the
number of devices, and an unbounded argmax degenerates to near-singleton
clusterings on small noisy graphs.

Reference:
    von Luxburg, U. (2007). A tutorial on spectral clustering.
    Statistics and Computing, 17(4), 395-416 (sec. 8.3, eigengap heuristic).
"""

from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.cluster import SpectralClustering

K_MIN = 2
K_MAX_CAP = 25


def build_symmetric_adjacency(topo_json: Dict) -> Tuple[np.ndarray, List[str]]:
    """Binary symmetric adjacency over the sorted node ids. Edge direction and
    self-loops are ignored (sklearn's Laplacian drops the diagonal anyway)."""
    node_ids = sorted(n["id"] for n in topo_json["nodes"])
    idx = {nid: i for i, nid in enumerate(node_ids)}
    n = len(node_ids)
    adj = np.zeros((n, n))
    for edge in topo_json["edges"]:
        u, v = edge["src"], edge["dst"]
        if u in idx and v in idx and u != v:
            adj[idx[u], idx[v]] = 1
            adj[idx[v], idx[u]] = 1
    return adj, node_ids


def connected_adjacency(topo_json: Dict) -> Tuple[np.ndarray, List[str], np.ndarray]:
    """Adjacency restricted to the devices that have at least one link.

    Returns:
        (adj, node_ids, connected) where node_ids lists every device and the
        boolean mask `connected` marks the ones whose rows/columns adj keeps.
    """
    adj, node_ids = build_symmetric_adjacency(topo_json)
    connected = adj.sum(axis=1) > 0
    return adj[np.ix_(connected, connected)], node_ids, connected


def spectral_labels(topo_json: Dict, seed: int, n_clusters: int) -> Dict[str, int]:
    """Spectral clustering of the topology (the paper pipeline configuration).

    Isolated nodes (degree 0) are kept out of the clustering: their rows in
    the spectral embedding are floating-point noise that sklearn's
    discretize() normalizes into arbitrary directions, which shifts the
    partition of the connected nodes, and an exactly-zero row becomes NaN and
    fails the SVD with LinAlgError. Each isolated node gets its own singleton
    label instead, as in Louvain / greedy modularity.
    """
    adj, node_ids, connected = connected_adjacency(topo_json)
    sc = SpectralClustering(
        n_clusters=n_clusters,
        affinity="precomputed",  # as we provide already computed adjacency matrix
        assign_labels="discretize",  # replaces k-means with an iterative algorithm for better stability
        random_state=seed,  # seed for reproducibility
    )
    labels = np.arange(n_clusters, n_clusters + len(node_ids))  # singleton labels for isolated nodes
    labels[connected] = sc.fit_predict(adj)
    return {nid: int(label) for nid, label in zip(node_ids, labels)}


def normalized_laplacian_spectrum(adj: np.ndarray, n_vals: Optional[int] = None) -> np.ndarray:
    """Ascending eigenvalues of L_sym = I - D^{-1/2} A D^{-1/2}.

    Isolated nodes (degree 0) get d^{-1/2} = 0, which leaves a unit diagonal
    entry for them (eigenvalue 1), consistent with sklearn's handling.
    """
    deg = adj.sum(axis=1)
    with np.errstate(divide="ignore"):
        d = np.where(deg > 0, 1.0 / np.sqrt(deg), 0.0)
    lap = np.eye(len(adj)) - d[:, None] * adj * d[None, :]
    vals = np.linalg.eigvalsh(lap)
    return vals if n_vals is None else vals[:n_vals]


def default_k_max(n_nodes: int) -> int:
    """Upper bound of the eigengap search range: min(25, round(sqrt(n)))."""
    return max(K_MIN + 1, min(K_MAX_CAP, round(np.sqrt(n_nodes))))


def eigengap_select_k(
    topo_json: Dict,
    k_min: int = K_MIN,
    k_max: Optional[int] = None,
    n_spectrum: Optional[int] = None,
) -> Tuple[int, Dict]:
    """Pick the number of clusters for a topology via the eigengap heuristic.

    Args:
        n_spectrum: how many leading eigenvalues to return in info["spectrum"]
            (for logging/figures). Defaults to the search range (k_max + 1);
            the returned length is always the same for a given n_spectrum,
            regardless of the search bound, so tabulated spectra stay rectangular.

    Returns:
        (k, info) where info carries the inspected spectrum, the winning gap
        and the effective search bound - useful for logging and figures.
        With at most k_min linked devices there is no gap to compare and k_min
        is returned.
    """
    adj, node_ids, _ = connected_adjacency(topo_json)  # the matrix spectral_labels() clusters
    n = len(adj)
    k_max = min(k_max or default_k_max(len(node_ids)), n - 1)
    n_spectrum = n_spectrum or (k_max + 1)
    vals = normalized_laplacian_spectrum(adj, n_vals=min(max(k_max + 1, n_spectrum), n))

    ks = np.arange(k_min, k_max + 1)
    gaps = vals[ks] - vals[ks - 1]  # vals is 0-indexed: vals[k] == lambda_{k+1}
    best = int(np.argmax(gaps)) if gaps.size else None
    spectrum = [float(v) for v in vals[:n_spectrum]]
    spectrum += [float("nan")] * (n_spectrum - len(spectrum))  # pad if n < n_spectrum
    return (k_min if best is None else int(ks[best])), {
        "spectrum": spectrum,
        "gap": 0.0 if best is None else float(gaps[best]),
        "k_min": k_min,
        "k_max": k_max,
    }
