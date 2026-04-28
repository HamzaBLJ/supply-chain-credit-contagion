"""
network_builder.py
------------------
Constructs a 50-firm Moroccan supply chain network calibrated to realistic
sector parameters: phosphates/mining (large industrial anchor), agri-food, BTP,
distribution, and services.

Graph structure:
  - 1  Anchor Buyer  (large mining/industrial group)
  - 10 Tier-1 Suppliers (direct strategic suppliers)
  - 39 Tier-2/3 Suppliers (indirect, sub-contractors, SMEs)

Edge weights represent bilateral financial exposure in MAD millions.
Node attributes encode firm-level financial ratios used by credit_model.py.
"""

import numpy as np
import networkx as nx
import random

# ── Reproducibility ────────────────────────────────────────────────────────────
SEED = 42
np.random.seed(SEED)
random.seed(SEED)

# ── Sector definitions (Moroccan corporate landscape) ──────────────────────────
SECTORS = {
    "phosphates":    {"color": "#2E75B6", "base_leverage": 0.55, "base_icr": 4.2, "base_cr": 1.35},
    "agri_food":     {"color": "#70AD47", "base_leverage": 0.48, "base_icr": 3.1, "base_cr": 1.20},
    "btp":           {"color": "#ED7D31", "base_leverage": 0.62, "base_icr": 2.4, "base_cr": 1.10},
    "distribution":  {"color": "#FFC000", "base_leverage": 0.44, "base_icr": 3.8, "base_cr": 1.45},
    "services":      {"color": "#9E480E", "base_leverage": 0.38, "base_icr": 5.0, "base_cr": 1.60},
}

SECTOR_LIST = list(SECTORS.keys())


def _jitter(base: float, pct: float = 0.25) -> float:
    """Apply uniform random noise around a base value."""
    return base * (1 + np.random.uniform(-pct, pct))


def build_network() -> nx.DiGraph:
    """
    Build and return the 50-firm directed supply chain graph.

    Returns
    -------
    G : nx.DiGraph
        Nodes carry financial attributes; edges carry 'exposure' (MAD M).
    """
    G = nx.DiGraph()

    # ── 1. Anchor Buyer (node 0) ───────────────────────────────────────────────
    anchor_params = SECTORS["phosphates"]
    G.add_node(
        0,
        name="Atlas Minerals Group",
        tier=0,
        sector="phosphates",
        size="large",
        revenue_mad=85_000,          # MAD millions (realistic for large Moroccan mining group)
        leverage=_jitter(anchor_params["base_leverage"], 0.10),
        icr=_jitter(anchor_params["base_icr"], 0.10),
        current_ratio=_jitter(anchor_params["base_cr"], 0.10),
        employees=22_000,
        color=anchor_params["color"],
    )

    # ── 2. Tier-1 Suppliers (nodes 1–10) ──────────────────────────────────────
    tier1_configs = [
        ("Maghreb Chimie SA",    "phosphates",   "large",  18_000),
        ("Atlas Logistics",      "distribution", "medium", 4_200),
        ("Somadir Transport",    "distribution", "medium", 2_800),
        ("BTP Construct Maroc",  "btp",          "medium", 3_500),
        ("AgriChimie Maroc",     "agri_food",    "medium", 2_100),
        ("Energie & Services",   "services",     "medium", 1_800),
        ("Mécanique Industrielle","btp",         "medium", 1_400),
        ("Maroc Emballage",      "agri_food",    "small",  900),
        ("Techno Mines",         "phosphates",   "small",  650),
        ("IT Solutions Maroc",   "services",     "small",  480),
    ]

    for i, (name, sector, size, revenue) in enumerate(tier1_configs, start=1):
        p = SECTORS[sector]
        G.add_node(
            i,
            name=name,
            tier=1,
            sector=sector,
            size=size,
            revenue_mad=revenue,
            leverage=_jitter(p["base_leverage"], 0.20),
            icr=_jitter(p["base_icr"], 0.25),
            current_ratio=_jitter(p["base_cr"], 0.20),
            color=p["color"],
        )
        # Exposure from anchor to tier-1 (payment obligations, MAD M)
        exposure = _jitter(revenue * 0.18, 0.30)
        G.add_edge(0, i, exposure=round(exposure, 1), payment_days=_jitter(60, 0.20))

    # ── 3. Tier-2/3 Suppliers (nodes 11–49) ───────────────────────────────────
    tier2_names_pool = [
        "Fès Acier", "Tanger Steel", "Rabat Plastiques", "Casablanca Câbles",
        "Meknès Bois", "Oujda Béton", "Agadir Pêche", "Marrakech Hôtellerie",
        "Settat Textile", "Kénitra Auto", "El Jadida Port Serv", "Safi Céramique",
        "Béni Mellal Agri", "Khémisset Électro", "Témara IT", "Salé Finance",
        "Mohammedia Raffin", "Mohammédia Chimie", "Nador Mines", "Tétouan Mode",
        "Larache BTP", "Al Hoceima Pêche", "Chefchaouen Artis", "Guelmim Serv",
        "Dakhla Pêche", "Laâyoune Mines", "Ouarzazate Énergie", "Errachidia Agri",
        "Midelt Mines", "Azrou Bois", "Ifrane Tourisme", "Khénifra BTP",
        "Taourirt Trans", "Guercif Agri", "Berkane Agro", "Nador Acier",
        "Driouch Serv", "Jerrada Mines", "Figuig Énergie",
    ]

    tier1_ids = list(range(1, 11))
    for j, node_id in enumerate(range(11, 50)):
        sector = random.choice(SECTOR_LIST)
        p = SECTORS[sector]
        size = random.choice(["small", "small", "micro"])
        revenue = _jitter(300 if size == "small" else 80, 0.40)

        G.add_node(
            node_id,
            name=tier2_names_pool[j],
            tier=2,
            sector=sector,
            size=size,
            revenue_mad=revenue,
            leverage=_jitter(p["base_leverage"] * 1.15, 0.30),   # SMEs more leveraged
            icr=_jitter(p["base_icr"] * 0.85, 0.30),             # Weaker coverage
            current_ratio=_jitter(p["base_cr"] * 0.90, 0.25),
            color=p["color"],
        )
        # Connect each tier-2 to 1–3 tier-1 parents
        parents = random.sample(tier1_ids, k=random.randint(1, 3))
        for parent in parents:
            exposure = _jitter(revenue * 0.22, 0.35)
            G.add_edge(parent, node_id, exposure=round(exposure, 1),
                       payment_days=_jitter(45, 0.25))

    return G


def get_exposure_matrix(G: nx.DiGraph) -> np.ndarray:
    """
    Build normalized bilateral exposure matrix A where A[i,j] represents
    the fraction of firm j's assets exposed to firm i's distress.

    Used by the DebtRank contagion engine.
    """
    n = G.number_of_nodes()
    A = np.zeros((n, n))

    # Approximate total assets ~ revenue * 2 (rough book-value proxy)
    assets = {node: G.nodes[node]["revenue_mad"] * 2.0 for node in G.nodes()}

    for (u, v, data) in G.edges(data=True):
        exposure = data.get("exposure", 0)
        if assets[v] > 0:
            A[u, v] = min(exposure / assets[v], 0.95)   # cap at 95%

    return A


if __name__ == "__main__":
    G = build_network()
    print(f"Network built: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
    print(f"Anchor: {G.nodes[0]['name']}")
    total_exposure = sum(d['exposure'] for _, _, d in G.edges(data=True))
    print(f"Total network exposure: MAD {total_exposure:,.0f}M")
