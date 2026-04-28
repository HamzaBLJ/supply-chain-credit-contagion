"""
stress_scenarios.py
-------------------
Defines and executes the two stress scenarios:

  1. COMMODITY SHOCK   — Phosphate price crash (-40%)
     Mechanism: Anchor buyer revenue falls → payment delay cascade across
     tier-1 and tier-2 suppliers → PD increases via worsened ICR and
     liquidity ratios → contagion amplified by network dependencies.

  2. INTEREST RATE SPIKE — BAM policy rate: 3.00% → 5.50%
     Mechanism: Debt service burden increases for leveraged firms →
     ICR compression across BTP and phosphate-linked borrowers →
     PD rises disproportionately for tier-2/3 SMEs.

Each scenario:
  (a) Adjusts macro parameters and firm-level ratios
  (b) Recomputes PD/ECL via credit_model
  (c) Constructs initial distress vector for contagion engine
  (d) Runs DebtRank propagation and returns systemic impact metrics

Monte Carlo wrapper adds uncertainty bands (500 simulations) via
random noise on firm ratio adjustments, producing 5th/50th/95th
percentile ECL and DebtRank R distributions.
"""

import numpy as np
import networkx as nx
from typing import Dict, Tuple, Optional
from copy import deepcopy

# ── Scenario parameter sets ────────────────────────────────────────────────────

COMMODITY_SHOCK = {
    "name":              "Phosphate Price Crash (-40%)",
    "macro": {
        "policy_rate":      0.03,
        "phosphate_shock":  2.50,    # Shock intensity fed into logit (calibrated)
        "fx_pressure":      0.80,    # USD/MAD pressured by commodity export drop
    },
    "anchor_revenue_drop":   0.40,   # Anchor revenue falls 40%
    "anchor_payment_delay":  0.35,   # 35% of payments delayed to tier-1
    "tier1_icr_haircut":     0.25,   # Tier-1 ICR degrades 25%
    "tier1_cr_haircut":      0.20,
    "tier2_icr_haircut":     0.15,
    "tier2_cr_haircut":      0.12,
}

RATE_SPIKE = {
    "name":              "BAM Policy Rate Spike (3% → 5.5%)",
    "macro": {
        "policy_rate":      0.055,
        "phosphate_shock":  0.00,
        "fx_pressure":      0.30,    # Mild FX pressure from higher rates
    },
    "anchor_revenue_drop":   0.05,   # Anchor mildly affected
    "anchor_payment_delay":  0.05,
    "tier1_icr_haircut":     0.30,   # Rate-sensitive: debt service rises
    "tier1_cr_haircut":      0.10,
    "tier2_icr_haircut":     0.35,   # SMEs most exposed (short-term variable debt)
    "tier2_cr_haircut":      0.15,
}


def apply_scenario_to_graph(
    G: nx.DiGraph,
    scenario: Dict,
    seed: Optional[int] = None,
    noise_pct: float = 0.0,
) -> nx.DiGraph:
    """
    Return a modified copy of G with scenario-adjusted firm attributes.

    Parameters
    ----------
    G          : Original supply chain graph
    scenario   : Scenario parameter dict (COMMODITY_SHOCK or RATE_SPIKE)
    seed       : RNG seed for Monte Carlo noise (None = no noise)
    noise_pct  : ± noise fraction for Monte Carlo draws

    Returns
    -------
    G_stressed : Modified DiGraph
    """
    if seed is not None:
        np.random.seed(seed)

    G_stressed = deepcopy(G)

    for node_id, attrs in G_stressed.nodes(data=True):
        tier = attrs["tier"]

        if tier == 0:   # Anchor
            icr_mult = 1 - scenario["anchor_revenue_drop"] * 0.60
            cr_mult  = 1 - scenario["anchor_payment_delay"] * 0.30

        elif tier == 1:
            icr_mult = 1 - scenario["tier1_icr_haircut"]
            cr_mult  = 1 - scenario["tier1_cr_haircut"]

        else:           # Tier-2/3
            icr_mult = 1 - scenario["tier2_icr_haircut"]
            cr_mult  = 1 - scenario["tier2_cr_haircut"]

        # Add Monte Carlo noise if requested
        if noise_pct > 0:
            icr_mult *= (1 + np.random.uniform(-noise_pct, noise_pct))
            cr_mult  *= (1 + np.random.uniform(-noise_pct, noise_pct))

        G_stressed.nodes[node_id]["icr"]           = max(attrs["icr"] * icr_mult, 0.10)
        G_stressed.nodes[node_id]["current_ratio"] = max(attrs["current_ratio"] * cr_mult, 0.30)

    return G_stressed


def build_initial_distress(
    G_stressed: nx.DiGraph,
    baseline_metrics: Dict,
    stressed_metrics: Dict,
) -> np.ndarray:
    """
    Translate the change in PD from baseline → stressed into an
    initial distress vector h_0 for DebtRank propagation.

    h_i(0) = max(0, ΔPD_i / (1 - PD_baseline_i))
    Anchors the distress to how far the firm has moved toward default.
    """
    n = G_stressed.number_of_nodes()
    h0 = np.zeros(n)

    for node_id in G_stressed.nodes():
        pd_base    = baseline_metrics[node_id]["pd"]
        pd_stressed = stressed_metrics[node_id]["pd"]
        delta = pd_stressed - pd_base
        denom = max(1.0 - pd_base, 0.01)
        h0[node_id] = max(0.0, min(delta / denom, 1.0))

    return h0


def run_scenario(
    G: nx.DiGraph,
    A: np.ndarray,
    scenario: Dict,
    baseline_metrics: Dict,
    compute_metrics_fn,
    contagion_fn,
    impact_fn,
) -> Dict:
    """
    Execute a single scenario run (deterministic).

    Returns dict with:
      scenario_name, macro, stressed_metrics, ecl_baseline, ecl_stressed,
      ecl_delta, h_final, debtrank_R, h_history, iterations
    """
    from credit_model import portfolio_ecl

    G_stressed = apply_scenario_to_graph(G, scenario)
    stressed_metrics = compute_metrics_fn(G_stressed, macro=scenario["macro"])

    ecl_base     = portfolio_ecl(baseline_metrics)
    ecl_stressed = portfolio_ecl(stressed_metrics)

    h0 = build_initial_distress(G_stressed, baseline_metrics, stressed_metrics)
    h_final, h_history, iters = contagion_fn(G_stressed, A, {i: h0[i] for i in range(len(h0))})
    R = impact_fn(G_stressed, h_final, h0)

    return {
        "scenario_name":   scenario["name"],
        "macro":           scenario["macro"],
        "stressed_metrics": stressed_metrics,
        "ecl_baseline":    round(ecl_base, 2),
        "ecl_stressed":    round(ecl_stressed, 2),
        "ecl_delta":       round(ecl_stressed - ecl_base, 2),
        "ecl_pct_increase": round((ecl_stressed - ecl_base) / max(ecl_base, 0.01) * 100, 1),
        "h_final":         h_final,
        "h0":              h0,
        "debtrank_R":      R,
        "h_history":       h_history,
        "iterations":      iters,
    }


def run_montecarlo(
    G: nx.DiGraph,
    A: np.ndarray,
    scenario: Dict,
    baseline_metrics: Dict,
    compute_metrics_fn,
    n_sims: int = 500,
    noise_pct: float = 0.12,
) -> Dict:
    """
    Monte Carlo wrapper: run n_sims variations of the scenario with random
    noise on firm ratio adjustments. Returns percentile ECL distribution.
    """
    from credit_model import portfolio_ecl
    from contagion_engine import run_debtrank, compute_debtrank_impact

    ecl_results = []
    R_results   = []
    ecl_base    = portfolio_ecl(baseline_metrics)

    for sim in range(n_sims):
        G_s = apply_scenario_to_graph(G, scenario, seed=sim, noise_pct=noise_pct)
        sm  = compute_metrics_fn(G_s, macro=scenario["macro"])
        ecl = portfolio_ecl(sm)
        h0  = build_initial_distress(G_s, baseline_metrics, sm)
        h_final, _, _ = run_debtrank(G_s, A, {i: h0[i] for i in range(len(h0))})
        R = compute_debtrank_impact(G_s, h_final, h0)
        ecl_results.append(ecl)
        R_results.append(R)

    ecl_arr = np.array(ecl_results)
    R_arr   = np.array(R_results)

    return {
        "scenario_name":    scenario["name"],
        "ecl_baseline":     round(ecl_base, 2),
        "ecl_p5":           round(np.percentile(ecl_arr, 5),  2),
        "ecl_p50":          round(np.percentile(ecl_arr, 50), 2),
        "ecl_p95":          round(np.percentile(ecl_arr, 95), 2),
        "R_p5":             round(np.percentile(R_arr,   5),  6),
        "R_p50":            round(np.percentile(R_arr,  50),  6),
        "R_p95":            round(np.percentile(R_arr,  95),  6),
        "n_sims":           n_sims,
    }


if __name__ == "__main__":
    import sys, os
    sys.path.insert(0, os.path.dirname(__file__))
    from network_builder import build_network, get_exposure_matrix
    from credit_model import compute_node_credit_metrics
    from contagion_engine import run_debtrank, compute_debtrank_impact

    G = build_network()
    A = get_exposure_matrix(G)
    baseline = compute_node_credit_metrics(G)

    for scenario in [COMMODITY_SHOCK, RATE_SPIKE]:
        result = run_scenario(G, A, scenario, baseline,
                              compute_node_credit_metrics,
                              run_debtrank,
                              compute_debtrank_impact)
        print(f"\n── {result['scenario_name']} ──")
        print(f"  ECL Baseline  : MAD {result['ecl_baseline']:>8,.1f}M")
        print(f"  ECL Stressed  : MAD {result['ecl_stressed']:>8,.1f}M  (+{result['ecl_pct_increase']:.1f}%)")
        print(f"  DebtRank R    : {result['debtrank_R']:.4f}")
        print(f"  Convergence   : {result['iterations']} iterations")
