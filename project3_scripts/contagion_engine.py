"""
contagion_engine.py
-------------------
Implements the DebtRank contagion propagation algorithm adapted for
supply chain credit risk.

Reference: Battiston et al. (2012) "DebtRank: Too Central to Fail?"

In this supply chain adaptation:
  - Nodes represent firms; edges represent financial dependencies.
  - The distress of an upstream firm propagates downstream proportionally
    to the normalized bilateral exposure weight A[i,j].
  - Propagation terminates when the distress vector converges (Δh < ε)
    or after max_iter rounds.

Mathematical recursion:
    h_i(t+1) = min(1, h_i(t) + Σ_{j ∈ Γ_in(i)} A[j,i] · h_j(t) · 1_{h_j(t-1) < 1})

The "impact" of a scenario is the aggregate distress:
    R = Σ_i v_i · h_i(∞)
where v_i is the economic value weight (revenue share).
"""

import numpy as np
import networkx as nx
from typing import Dict, Tuple, List


def run_debtrank(
    G: nx.DiGraph,
    A: np.ndarray,
    initial_distress: Dict[int, float],
    max_iter: int = 100,
    tol: float = 1e-6,
) -> Tuple[np.ndarray, List[np.ndarray], int]:
    """
    Execute DebtRank propagation on the supply chain network.

    Parameters
    ----------
    G               : Supply chain DiGraph
    A               : Normalized exposure matrix (n × n), A[i,j] = exposure_ij / assets_j
    initial_distress: Dict mapping node_id → initial distress h_i ∈ [0, 1]
    max_iter        : Maximum propagation rounds
    tol             : Convergence tolerance

    Returns
    -------
    h_final  : np.ndarray of shape (n,) — final distress levels
    h_history: list of np.ndarray — distress vector at each iteration
    iters    : number of iterations until convergence
    """
    n = G.number_of_nodes()
    h = np.zeros(n)
    s = np.zeros(n)   # state: 0=undistressed, 1=active/propagating, 2=inactive

    # Initialize
    for node_id, d in initial_distress.items():
        h[node_id] = min(d, 1.0)
        if d > 0:
            s[node_id] = 1   # active

    h_prev = h.copy()
    h_history = [h.copy()]

    for iteration in range(max_iter):
        h_new = h.copy()

        for j in range(n):
            if s[j] != 1:
                continue   # only active nodes propagate
            for i in range(n):
                if A[j, i] > 0 and s[i] != 2:
                    increment = A[j, i] * h[j]
                    h_new[i] = min(1.0, h_new[i] + increment)
                    if h_new[i] > 0 and s[i] == 0:
                        s[i] = 1   # activate downstream

        # Deactivate nodes that were already at max distress
        for j in range(n):
            if s[j] == 1 and h_prev[j] >= 1.0:
                s[j] = 2   # inactive (fully distressed, stop propagating)

        h_history.append(h_new.copy())
        delta = np.max(np.abs(h_new - h))
        h_prev = h.copy()
        h = h_new

        if delta < tol:
            return h, h_history, iteration + 1

    return h, h_history, max_iter


def compute_debtrank_impact(
    G: nx.DiGraph,
    h_final: np.ndarray,
    h_initial: np.ndarray,
) -> float:
    """
    Compute the normalized DebtRank systemic impact R.

    R = Σ_i v_i · (h_i(∞) - h_i(0))

    where v_i = revenue_i / Σ_j revenue_j  (economic value weight)

    Returns
    -------
    R : float in [0, 1] — fraction of total economic value at risk
    """
    revenues = np.array([G.nodes[i]["revenue_mad"] for i in range(G.number_of_nodes())])
    total_revenue = revenues.sum()
    v = revenues / total_revenue

    delta_h = np.clip(h_final - h_initial, 0, 1)
    R = float(np.dot(v, delta_h))
    return round(R, 6)


def identify_systemically_important_firms(
    G: nx.DiGraph,
    A: np.ndarray,
    top_n: int = 5,
) -> List[Tuple[int, str, float]]:
    """
    Identify the most systemically important firms by simulating
    individual firm default and measuring total contagion impact.

    Returns list of (node_id, firm_name, debtrank_R) sorted by R descending.
    """
    results = []
    h0 = np.zeros(G.number_of_nodes())

    for node_id in G.nodes():
        init = {node_id: 1.0}   # full default of single firm
        h_final, _, _ = run_debtrank(G, A, init)
        R = compute_debtrank_impact(G, h_final, h0)
        results.append((node_id, G.nodes[node_id]["name"], R))

    results.sort(key=lambda x: x[2], reverse=True)
    return results[:top_n]


if __name__ == "__main__":
    import sys, os
    sys.path.insert(0, os.path.dirname(__file__))
    from network_builder import build_network, get_exposure_matrix

    G = build_network()
    A = get_exposure_matrix(G)

    print("── Systemically Important Firms (DebtRank) ─────────────────")
    sifi = identify_systemically_important_firms(G, A, top_n=5)
    for rank, (node_id, name, R) in enumerate(sifi, 1):
        tier = G.nodes[node_id]["tier"]
        print(f"  #{rank}  {name:30s}  Tier={tier}  R={R:.4f}")
