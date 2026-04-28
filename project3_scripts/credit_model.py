"""
credit_model.py
---------------
Computes firm-level Probability of Default (PD), Loss Given Default (LGD),
Exposure at Default (EAD), and Expected Credit Loss (ECL) for each node
in the supply chain network.

Model architecture:
  - Micro layer : Logistic regression on firm financial ratios
  - Macro overlay: BAM policy rate, phosphate price index, EUR/MAD FX
  - Sector adjustment: sector-specific intercept shift

Mathematical specification:
    logit(PD_i) = β0 + β1*Leverage_i + β2*(1/ICR_i) + β3*(1/CR_i)
                + β4*PolicyRate + β5*PhosphateShock + β6*FXPressure
                + α_sector_i

    PD_i = sigmoid(logit(PD_i))
    ECL_i = PD_i × LGD_i × EAD_i × DiscountFactor
"""

import numpy as np
import networkx as nx
from typing import Dict, Tuple

# ── Calibrated coefficients (estimated on BAM financial stability data proxies) ─
BETA = {
    "intercept":       -4.20,   # Strong prior toward solvency
    "leverage":         3.80,   # Higher D/E → higher PD
    "inv_icr":          1.20,   # Lower interest coverage → higher PD
    "inv_cr":           0.90,   # Lower current ratio → higher PD
    "policy_rate":      0.45,   # BAM rate sensitivity
    "phosphate_shock":  0.30,   # Commodity price sensitivity (anchor-linked)
    "fx_pressure":      0.25,   # EUR/MAD depreciation sensitivity
}

# Sector-specific intercept adjustments (α_sector)
SECTOR_ALPHA = {
    "phosphates":   -0.30,   # State-supported, lower default risk
    "agri_food":    -0.10,
    "btp":           0.25,   # Cyclical, higher risk
    "distribution":  0.00,
    "services":     -0.15,
}

# LGD assumptions by firm size (collateral-adjusted)
LGD_MAP = {
    "large":  0.35,
    "medium": 0.50,
    "small":  0.65,
    "micro":  0.75,
}

# Baseline macro parameters (BAM 2024 calibration)
BASELINE_MACRO = {
    "policy_rate":      0.03,    # BAM rate 3.00%
    "phosphate_shock":  0.00,    # No shock
    "fx_pressure":      0.00,    # Stable MAD
}


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20, 20)))


def compute_pd(leverage: float, icr: float, current_ratio: float,
               sector: str, macro: Dict[str, float]) -> float:
    """
    Compute PD for a single firm using the logistic model.

    Parameters
    ----------
    leverage      : Debt-to-Equity ratio
    icr           : Interest Coverage Ratio
    current_ratio : Current Assets / Current Liabilities
    sector        : Firm's sector (for alpha adjustment)
    macro         : Dict with keys: policy_rate, phosphate_shock, fx_pressure

    Returns
    -------
    pd : float in [0, 1]
    """
    safe_icr = max(icr, 0.01)
    safe_cr  = max(current_ratio, 0.01)

    logit = (
        BETA["intercept"]
        + BETA["leverage"]      * leverage
        + BETA["inv_icr"]       * (1.0 / safe_icr)
        + BETA["inv_cr"]        * (1.0 / safe_cr)
        + BETA["policy_rate"]   * macro.get("policy_rate", BASELINE_MACRO["policy_rate"]) * 100
        + BETA["phosphate_shock"] * macro.get("phosphate_shock", 0.0)
        + BETA["fx_pressure"]   * macro.get("fx_pressure", 0.0)
        + SECTOR_ALPHA.get(sector, 0.0)
    )
    return _sigmoid(logit)


def compute_node_credit_metrics(
    G: nx.DiGraph,
    macro: Dict[str, float] = None
) -> Dict[int, Dict[str, float]]:
    """
    Compute PD, LGD, EAD, ECL for every node in the network.

    Parameters
    ----------
    G     : Supply chain DiGraph from network_builder
    macro : Macro scenario parameters (defaults to BASELINE_MACRO)

    Returns
    -------
    metrics : dict keyed by node_id → {pd, lgd, ead, ecl}
    """
    if macro is None:
        macro = BASELINE_MACRO.copy()

    discount_factor = 1.0 / (1.0 + macro.get("policy_rate", 0.03))
    metrics = {}

    for node_id, attrs in G.nodes(data=True):
        pd = compute_pd(
            leverage=attrs["leverage"],
            icr=attrs["icr"],
            current_ratio=attrs["current_ratio"],
            sector=attrs["sector"],
            macro=macro,
        )
        size   = attrs.get("size", "small")
        lgd    = LGD_MAP.get(size, 0.60)
        # EAD = total inbound exposure + own revenue contribution (simplified)
        inbound_exposure = sum(
            data["exposure"]
            for _, _, data in G.in_edges(node_id, data=True)
        )
        ead = max(inbound_exposure, attrs["revenue_mad"] * 0.05)
        ecl = pd * lgd * ead * discount_factor

        metrics[node_id] = {
            "pd":  round(pd, 6),
            "lgd": lgd,
            "ead": round(ead, 2),
            "ecl": round(ecl, 2),
        }

    return metrics


def portfolio_ecl(metrics: Dict[int, Dict[str, float]]) -> float:
    """Total ECL across all nodes (MAD millions)."""
    return sum(m["ecl"] for m in metrics.values())


def tier_pd_summary(G: nx.DiGraph, metrics: Dict[int, Dict[str, float]]) -> Dict[int, float]:
    """
    Return average PD per tier for reporting.
    """
    tier_pds = {}
    tier_counts = {}
    for node_id, attrs in G.nodes(data=True):
        tier = attrs["tier"]
        tier_pds[tier]   = tier_pds.get(tier, 0.0)   + metrics[node_id]["pd"]
        tier_counts[tier] = tier_counts.get(tier, 0) + 1
    return {t: tier_pds[t] / tier_counts[t] for t in tier_pds}


if __name__ == "__main__":
    from network_builder import build_network
    G = build_network()
    metrics = compute_node_credit_metrics(G)
    total = portfolio_ecl(metrics)
    tier_avg = tier_pd_summary(G, metrics)

    print("\n── Baseline Credit Metrics ──────────────────────────────")
    print(f"  Total Portfolio ECL  : MAD {total:,.1f}M")
    for tier, avg_pd in sorted(tier_avg.items()):
        label = ["Anchor", "Tier-1", "Tier-2/3"][tier]
        print(f"  Avg PD ({label:8s})  : {avg_pd*100:.2f}%")
