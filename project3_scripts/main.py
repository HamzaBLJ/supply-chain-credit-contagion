"""
main.py
-------
Orchestrator for the Supply Chain Credit Contagion Model.

Execution pipeline:
  1. Build 50-firm Moroccan supply chain network
  2. Compute baseline PD / ECL metrics
  3. Run Commodity Shock and Rate Spike scenarios (deterministic + Monte Carlo)
  4. Generate 4 publication-quality charts saved to project3_outputs/

Usage:
  python main.py

Output files (project3_outputs/):
  - fig1_network_graph.png
  - fig2_pd_by_tier.png
  - fig3_contagion_cascade.png
  - fig4_ecl_scenario_comparison.png
"""

import sys
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.colors as mcolors
import networkx as nx
import warnings
warnings.filterwarnings("ignore")

# ── Path setup ─────────────────────────────────────────────────────────────────
SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR  = os.path.join(os.path.dirname(SCRIPT_DIR), "project3_outputs")
sys.path.insert(0, SCRIPT_DIR)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Imports ────────────────────────────────────────────────────────────────────
from network_builder   import build_network, get_exposure_matrix, SECTORS
from credit_model      import compute_node_credit_metrics, portfolio_ecl, tier_pd_summary, BASELINE_MACRO
from contagion_engine  import run_debtrank, compute_debtrank_impact, identify_systemically_important_firms
from stress_scenarios  import (COMMODITY_SHOCK, RATE_SPIKE,
                                run_scenario, run_montecarlo)

# ── Global style ───────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family":      "DejaVu Sans",
    "font.size":        10,
    "axes.titlesize":   12,
    "axes.titleweight": "bold",
    "axes.spines.top":  False,
    "axes.spines.right":False,
    "figure.dpi":       150,
})

PALETTE = {
    "anchor":    "#1F4E79",
    "tier1":     "#2E75B6",
    "tier2":     "#9DC3E6",
    "baseline":  "#2E75B6",
    "commodity": "#ED7D31",
    "rate":      "#C00000",
    "contagion": "#7030A0",
}


# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 1 — Supply Chain Network Graph
# ══════════════════════════════════════════════════════════════════════════════

def plot_network(G, metrics, output_path):
    print("  Generating Fig 1: Network Graph …")

    # Layout: shell layout with tiers as concentric rings
    tier_nodes = {0: [], 1: [], 2: []}
    for n in G.nodes():
        tier_nodes[G.nodes[n]["tier"]].append(n)

    pos = {}
    # Anchor at center
    pos[0] = np.array([0.0, 0.0])
    # Tier-1: inner ring
    n1 = len(tier_nodes[1])
    for k, node in enumerate(tier_nodes[1]):
        angle = 2 * np.pi * k / n1
        pos[node] = np.array([1.8 * np.cos(angle), 1.8 * np.sin(angle)])
    # Tier-2/3: outer ring with slight radial jitter
    np.random.seed(42)
    n2 = len(tier_nodes[2])
    for k, node in enumerate(tier_nodes[2]):
        angle = 2 * np.pi * k / n2 + np.pi / n2
        r = 3.8 + np.random.uniform(-0.3, 0.3)
        pos[node] = np.array([r * np.cos(angle), r * np.sin(angle)])

    # Node colors by PD level (blue → red gradient)
    pds = np.array([metrics[n]["pd"] for n in G.nodes()])
    cmap = plt.cm.RdYlBu_r
    norm = mcolors.Normalize(vmin=0, vmax=min(pds.max() * 1.2, 0.30))
    node_colors = [cmap(norm(metrics[n]["pd"])) for n in G.nodes()]

    # Node sizes by revenue
    revenues = np.array([G.nodes[n]["revenue_mad"] for n in G.nodes()])
    node_sizes = 80 + (revenues / revenues.max()) * 800

    # Edge widths by exposure
    exposures = [G[u][v]["exposure"] for u, v in G.edges()]
    max_exp = max(exposures) if exposures else 1
    edge_widths = [0.3 + 2.0 * (e / max_exp) for e in exposures]

    fig, ax = plt.subplots(figsize=(12, 10))
    ax.set_facecolor("#F8F9FA")
    fig.patch.set_facecolor("white")

    # Draw edges
    nx.draw_networkx_edges(
        G, pos, ax=ax,
        width=edge_widths,
        alpha=0.35,
        edge_color="#555555",
        arrows=True,
        arrowsize=8,
        connectionstyle="arc3,rad=0.05",
    )

    # Draw nodes
    nx.draw_networkx_nodes(
        G, pos, ax=ax,
        node_color=node_colors,
        node_size=node_sizes,
        edgecolors="#333333",
        linewidths=0.6,
    )

    # Labels for anchor and tier-1
    label_dict = {n: G.nodes[n]["name"].split()[0] for n in tier_nodes[1]}
    label_dict[0] = "Atlas\nMinerals"
    nx.draw_networkx_labels(G, pos, labels=label_dict, ax=ax,
                             font_size=6.5, font_weight="bold")

    # Colorbar
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, shrink=0.55, pad=0.02)
    cbar.set_label("Probability of Default", fontsize=9)
    cbar.ax.yaxis.set_major_formatter(
        plt.FuncFormatter(lambda x, _: f"{x*100:.1f}%"))

    # Legend: tier
    legend_elements = [
        mpatches.Patch(facecolor=PALETTE["anchor"],  label="Tier 0 — Anchor Buyer"),
        mpatches.Patch(facecolor=PALETTE["tier1"],   label="Tier 1 — Strategic Suppliers"),
        mpatches.Patch(facecolor=PALETTE["tier2"],   label="Tier 2/3 — Sub-contractors / SMEs"),
    ]
    ax.legend(handles=legend_elements, loc="upper left", fontsize=8.5, framealpha=0.9)

    ax.set_title("Moroccan Supply Chain Credit Network — Baseline PD Heatmap\n"
                 "Node size ∝ Revenue (MAD M) · Node color ∝ PD · Edge width ∝ Bilateral Exposure",
                 pad=14)
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"    Saved → {output_path}")


# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 2 — PD Distribution by Tier (Baseline vs Stressed)
# ══════════════════════════════════════════════════════════════════════════════

def plot_pd_distribution(G, baseline_metrics, comm_metrics, rate_metrics, output_path):
    print("  Generating Fig 2: PD Distribution by Tier …")

    tiers = [0, 1, 2]
    tier_labels = ["Anchor\n(Tier 0)", "Tier-1\nSuppliers", "Tier-2/3\nSMEs"]

    def tier_pds(metrics):
        result = {t: [] for t in tiers}
        for node_id, attrs in G.nodes(data=True):
            result[attrs["tier"]].append(metrics[node_id]["pd"] * 100)
        return result

    base_pds = tier_pds(baseline_metrics)
    comm_pds = tier_pds(comm_metrics)
    rate_pds = tier_pds(rate_metrics)

    x = np.arange(len(tiers))
    width = 0.26

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5))

    # Left: Mean PD bar chart
    base_means = [np.mean(base_pds[t]) for t in tiers]
    comm_means = [np.mean(comm_pds[t]) for t in tiers]
    rate_means = [np.mean(rate_pds[t]) for t in tiers]

    bars1 = ax1.bar(x - width, base_means, width, label="Baseline",
                    color=PALETTE["baseline"], alpha=0.85, edgecolor="white")
    bars2 = ax1.bar(x,         comm_means, width, label="Commodity Shock",
                    color=PALETTE["commodity"], alpha=0.85, edgecolor="white")
    bars3 = ax1.bar(x + width, rate_means, width, label="Rate Spike",
                    color=PALETTE["rate"], alpha=0.85, edgecolor="white")

    ax1.set_xticks(x)
    ax1.set_xticklabels(tier_labels)
    ax1.set_ylabel("Mean Probability of Default (%)")
    ax1.set_title("Average PD by Network Tier — Scenario Comparison")
    ax1.legend(fontsize=9)
    ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.2f}%"))

    for bar_group in [bars1, bars2, bars3]:
        for bar in bar_group:
            h = bar.get_height()
            ax1.annotate(f"{h:.2f}%",
                         xy=(bar.get_x() + bar.get_width() / 2, h),
                         xytext=(0, 3), textcoords="offset points",
                         ha="center", va="bottom", fontsize=7.5)

    # Right: Tier-2/3 PD distribution violin
    data_list = [
        [v for v in base_pds[2]],
        [v for v in comm_pds[2]],
        [v for v in rate_pds[2]],
    ]
    vparts = ax2.violinplot(data_list, positions=[1, 2, 3], showmedians=True,
                             showextrema=True)
    colors_v = [PALETTE["baseline"], PALETTE["commodity"], PALETTE["rate"]]
    for i, pc in enumerate(vparts["bodies"]):
        pc.set_facecolor(colors_v[i])
        pc.set_alpha(0.70)
    for part in ["cmedians", "cmins", "cmaxes", "cbars"]:
        vparts[part].set_color("#333333")
        vparts[part].set_linewidth(1.2)

    ax2.set_xticks([1, 2, 3])
    ax2.set_xticklabels(["Baseline", "Commodity\nShock", "Rate\nSpike"])
    ax2.set_ylabel("Probability of Default (%)")
    ax2.set_title("Tier-2/3 SME PD Distribution\n(Violin Plot — 39 firms)")
    ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.2f}%"))

    fig.suptitle("Credit Risk Profile by Network Tier — Moroccan Supply Chain (50 firms)",
                 fontsize=12, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"    Saved → {output_path}")


# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 3 — Contagion Cascade Propagation
# ══════════════════════════════════════════════════════════════════════════════

def plot_contagion_cascade(G, comm_result, rate_result, output_path):
    print("  Generating Fig 3: Contagion Cascade …")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    results = [comm_result, rate_result]
    colors  = [PALETTE["commodity"], PALETTE["rate"]]

    for ax, result, color in zip(axes, results, colors):
        h_hist = result["h_history"]
        # Aggregate distress per iteration: mean across all nodes
        iterations = range(len(h_hist))
        mean_distress = [np.mean(h) * 100 for h in h_hist]
        max_distress  = [np.max(h)  * 100 for h in h_hist]

        ax.fill_between(iterations, 0, max_distress, alpha=0.15, color=color, label="Max node distress")
        ax.plot(iterations, mean_distress, color=color, linewidth=2.2,
                marker="o", markersize=3.5, label="Mean network distress")
        ax.axhline(mean_distress[-1], color=color, linestyle="--",
                   linewidth=1.0, alpha=0.6, label=f"Equilibrium: {mean_distress[-1]:.2f}%")

        ax.set_xlabel("DebtRank Propagation Round")
        ax.set_ylabel("Network Distress Level (%)")
        ax.set_title(result["scenario_name"])
        ax.legend(fontsize=8.5)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.2f}%"))

        # Annotate final R
        R = result["debtrank_R"]
        ax.text(0.97, 0.06, f"DebtRank R = {R:.4f}",
                transform=ax.transAxes, ha="right", va="bottom",
                fontsize=9, color=color, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                          edgecolor=color, alpha=0.85))

    fig.suptitle("Supply Chain Contagion Cascade — DebtRank Propagation Dynamics",
                 fontsize=12, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"    Saved → {output_path}")


# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 4 — ECL Scenario Comparison with Monte Carlo Bands
# ══════════════════════════════════════════════════════════════════════════════

def plot_ecl_comparison(comm_result, rate_result, comm_mc, rate_mc, output_path):
    print("  Generating Fig 4: ECL Scenario Comparison …")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5))

    # Left: ECL bar with MC uncertainty
    scenarios = ["Baseline", "Commodity\nShock", "Rate\nSpike"]
    ecl_means = [
        comm_result["ecl_baseline"],
        comm_mc["ecl_p50"],
        rate_mc["ecl_p50"],
    ]
    ecl_lo = [
        comm_result["ecl_baseline"],
        comm_mc["ecl_p5"],
        rate_mc["ecl_p5"],
    ]
    ecl_hi = [
        comm_result["ecl_baseline"],
        comm_mc["ecl_p95"],
        rate_mc["ecl_p95"],
    ]
    bar_colors = [PALETTE["baseline"], PALETTE["commodity"], PALETTE["rate"]]

    x = np.arange(len(scenarios))
    bars = ax1.bar(x, ecl_means, color=bar_colors, alpha=0.82, edgecolor="white", width=0.5)

    # Error bars (5th–95th MC percentiles)
    yerr_lo = [m - l for m, l in zip(ecl_means, ecl_lo)]
    yerr_hi = [h - m for h, m in zip(ecl_hi, ecl_means)]
    ax1.errorbar(x, ecl_means,
                 yerr=[yerr_lo, yerr_hi],
                 fmt="none", color="#333333", capsize=6, linewidth=1.5,
                 label="5th–95th pct (Monte Carlo, n=500)")

    for bar, val in zip(bars, ecl_means):
        ax1.annotate(f"MAD {val:,.1f}M",
                     xy=(bar.get_x() + bar.get_width() / 2, val),
                     xytext=(0, 5), textcoords="offset points",
                     ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(scenarios, fontsize=10)
    ax1.set_ylabel("Expected Credit Loss (MAD millions)")
    ax1.set_title("Portfolio ECL — Baseline vs Stress Scenarios\n(Median + 5th/95th Percentile Bands)")
    ax1.legend(fontsize=8)

    # Right: DebtRank R comparison
    R_scenarios = ["Commodity\nShock", "Rate\nSpike"]
    R_p50 = [comm_mc["R_p50"], rate_mc["R_p50"]]
    R_p5  = [comm_mc["R_p5"],  rate_mc["R_p5"]]
    R_p95 = [comm_mc["R_p95"], rate_mc["R_p95"]]
    bar_colors_r = [PALETTE["commodity"], PALETTE["rate"]]

    bars_r = ax2.bar([0, 1], R_p50, color=bar_colors_r, alpha=0.82, edgecolor="white", width=0.45)
    ax2.errorbar([0, 1], R_p50,
                 yerr=[[R_p50[i] - R_p5[i] for i in range(2)],
                        [R_p95[i] - R_p50[i] for i in range(2)]],
                 fmt="none", color="#333333", capsize=6, linewidth=1.5)

    for bar, val in zip(bars_r, R_p50):
        ax2.annotate(f"R = {val:.4f}",
                     xy=(bar.get_x() + bar.get_width() / 2, val),
                     xytext=(0, 5), textcoords="offset points",
                     ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax2.set_xticks([0, 1])
    ax2.set_xticklabels(R_scenarios, fontsize=10)
    ax2.set_ylabel("DebtRank R (Systemic Impact)")
    ax2.set_title("Systemic Impact (DebtRank R)\nFraction of Network Economic Value at Risk")

    # Reference line: "material systemic risk" threshold
    ax2.axhline(0.10, color="#555555", linestyle=":", linewidth=1.2, alpha=0.7,
                label="10% materiality threshold")
    ax2.legend(fontsize=8.5)

    fig.suptitle("Systemic Risk Assessment — Moroccan Supply Chain Credit Contagion Model",
                 fontsize=12, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"    Saved → {output_path}")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN PIPELINE
# ══════════════════════════════════════════════════════════════════════════════

def main():
    print("\n" + "═" * 60)
    print("  Supply Chain Credit Contagion Model — Belhaj Hamza")
    print("  EMSI Financial Engineering | Graduation Project 2026")
    print("═" * 60 + "\n")

    # ── Step 1: Build network ─────────────────────────────────────────────────
    print("Step 1/6  Building 50-firm Moroccan supply chain network …")
    G = build_network()
    A = get_exposure_matrix(G)
    print(f"          {G.number_of_nodes()} nodes | {G.number_of_edges()} edges | "
          f"MAD {sum(d['exposure'] for _,_,d in G.edges(data=True)):,.0f}M total exposure\n")

    # ── Step 2: Baseline credit metrics ──────────────────────────────────────
    print("Step 2/6  Computing baseline PD / ECL metrics …")
    baseline = compute_node_credit_metrics(G, BASELINE_MACRO)
    ecl_base = portfolio_ecl(baseline)
    tier_avg = tier_pd_summary(G, baseline)
    print(f"          Baseline Portfolio ECL : MAD {ecl_base:,.1f}M")
    for tier, avg_pd in sorted(tier_avg.items()):
        label = ["Anchor", "Tier-1", "Tier-2/3"][tier]
        print(f"          Avg PD ({label:8s})  : {avg_pd*100:.3f}%")
    print()

    # ── Step 3: Scenario runs ─────────────────────────────────────────────────
    print("Step 3/6  Running deterministic scenario analysis …")
    comm_result = run_scenario(G, A, COMMODITY_SHOCK, baseline,
                               compute_node_credit_metrics,
                               run_debtrank, compute_debtrank_impact)
    rate_result = run_scenario(G, A, RATE_SPIKE, baseline,
                               compute_node_credit_metrics,
                               run_debtrank, compute_debtrank_impact)

    for res in [comm_result, rate_result]:
        print(f"          [{res['scenario_name']}]")
        print(f"            ECL stressed : MAD {res['ecl_stressed']:,.1f}M  "
              f"(+{res['ecl_pct_increase']:.1f}% vs baseline)")
        print(f"            DebtRank R   : {res['debtrank_R']:.4f}  "
              f"| Converged in {res['iterations']} iterations")
    print()

    # ── Step 4: Monte Carlo ───────────────────────────────────────────────────
    print("Step 4/6  Running Monte Carlo simulation (500 draws each scenario) …")
    comm_mc = run_montecarlo(G, A, COMMODITY_SHOCK, baseline,
                              compute_node_credit_metrics, n_sims=500)
    rate_mc = run_montecarlo(G, A, RATE_SPIKE, baseline,
                              compute_node_credit_metrics, n_sims=500)
    for mc in [comm_mc, rate_mc]:
        print(f"          [{mc['scenario_name']}]")
        print(f"            ECL P5/P50/P95 : {mc['ecl_p5']:,.1f} / {mc['ecl_p50']:,.1f} / {mc['ecl_p95']:,.1f}  MAD M")
        print(f"            R   P5/P50/P95 : {mc['R_p5']:.4f} / {mc['R_p50']:.4f} / {mc['R_p95']:.4f}")
    print()

    # ── Step 5: Systemically important firms ─────────────────────────────────
    print("Step 5/6  Identifying systemically important firms …")
    sifi = identify_systemically_important_firms(G, A, top_n=5)
    for rank, (node_id, name, R) in enumerate(sifi, 1):
        tier = G.nodes[node_id]["tier"]
        print(f"          #{rank}  {name:30s}  Tier={tier}  R={R:.4f}")
    print()

    # ── Step 6: Visualizations ────────────────────────────────────────────────
    print("Step 6/6  Generating figures …")

    comm_stressed_metrics = comm_result["stressed_metrics"]
    rate_stressed_metrics = rate_result["stressed_metrics"]

    plot_network(G, baseline,
                 os.path.join(OUTPUT_DIR, "fig1_network_graph.png"))

    plot_pd_distribution(G, baseline, comm_stressed_metrics, rate_stressed_metrics,
                         os.path.join(OUTPUT_DIR, "fig2_pd_by_tier.png"))

    plot_contagion_cascade(G, comm_result, rate_result,
                           os.path.join(OUTPUT_DIR, "fig3_contagion_cascade.png"))

    plot_ecl_comparison(comm_result, rate_result, comm_mc, rate_mc,
                        os.path.join(OUTPUT_DIR, "fig4_ecl_scenario_comparison.png"))

    print("\n" + "═" * 60)
    print("  Model execution complete.")
    print(f"  Outputs saved to: project3_outputs/")
    print("═" * 60 + "\n")

    # Return key results for notebook integration
    return {
        "G": G, "A": A,
        "baseline": baseline,
        "comm_result": comm_result,
        "rate_result": rate_result,
        "comm_mc": comm_mc,
        "rate_mc": rate_mc,
        "sifi": sifi,
    }


if __name__ == "__main__":
    results = main()
