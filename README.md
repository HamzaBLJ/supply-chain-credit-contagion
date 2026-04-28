# Supply Chain Credit Contagion Model

**A Network-Based Stress-Testing Framework for Corporate Banking**

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/Status-Graduation%20Project%202026-orange)
![Domain](https://img.shields.io/badge/Domain-Quantitative%20Finance-1F4E79)

---

> *Standard credit risk models assume borrowers are independent. They are not.*
> *This framework measures the cost of that assumption — across an entire supply chain network.*

---

## Overview

This project builds a quantitative framework for modelling **credit risk contagion** in Moroccan industrial supply chain networks. It combines three methodological layers:

1. **Micro PD Layer** — Logistic regression scoring firm-level Probability of Default using financial ratios and Moroccan macro factors (BAM policy rate, phosphate price, EUR/MAD).
2. **IFRS 9 ECL Engine** — Expected Credit Loss computation (PD × LGD × EAD × Discount Factor) across a 50-firm network.
3. **DebtRank Contagion** — Network propagation algorithm measuring how distress cascades from an anchor buyer through tier-1 and tier-2/3 suppliers.

Two macro stress scenarios are evaluated:
- **Commodity Shock** — Phosphate price crash of 40%
- **Rate Spike** — BAM policy rate increase from 3.00% to 5.50%

Monte Carlo simulation (500 draws) produces robust 5th/50th/95th percentile ECL and systemic impact distributions.

---

## Key Results

| Metric | Baseline | Commodity Shock | Rate Spike |
|--------|----------|-----------------|------------|
| Portfolio ECL (MAD M) | 3,683 | **5,282** (+43.3%) | **5,403** (+46.6%) |
| DebtRank R | — | **0.1490** | **0.1239** |
| Propagation Rounds | — | 18 | 15 |
| Tier-2/3 Avg PD | 63.3% | ~80%+ | ~78%+ |

> Both scenarios exceed the **R = 0.10 materiality threshold** — confirming that supply chain contagion represents a systemic risk to Moroccan corporate banking portfolios with anchor buyer concentration.

---

## Visual Outputs

### Network Graph — Baseline PD Heatmap
![Network Graph](project3_outputs/fig1_network_graph.png)
*50-firm supply chain network. Node colour encodes PD (blue → red). Node size encodes revenue. Edge width encodes bilateral exposure.*

### PD Distribution by Tier
![PD Distribution](project3_outputs/fig2_pd_by_tier.png)

### Contagion Cascade Dynamics
![Contagion Cascade](project3_outputs/fig3_contagion_cascade.png)

### ECL Scenario Comparison with Monte Carlo Bands
![ECL Comparison](project3_outputs/fig4_ecl_scenario_comparison.png)

---

## Mathematical Framework

### Probability of Default — Logistic Model

$$\text{logit}(PD_i) = \beta_0 + \beta_1 \cdot \text{Lev}_i + \beta_2 \cdot \frac{1}{\text{ICR}_i} + \beta_3 \cdot \frac{1}{\text{CR}_i} + \beta_4 \cdot r^{\text{BAM}} + \beta_5 \cdot \xi^{\text{phos}} + \beta_6 \cdot \xi^{\text{FX}} + \alpha_{\text{sector}_i}$$

$$PD_i = \frac{1}{1 + e^{-\text{logit}(PD_i)}}$$

### IFRS 9 Expected Credit Loss

$$\text{ECL}_i = PD_i \times \text{LGD}_i \times \text{EAD}_i \times \frac{1}{1 + r^{\text{BAM}}}$$

### DebtRank Propagation

$$h_i(t+1) = \min\!\left(1,\ h_i(t) + \sum_{j \in \Gamma^{\text{in}}(i)} A_{ji} \cdot h_j(t) \cdot \mathbf{1}\!\left[h_j(t-1) < 1\right]\right)$$

### Systemic Impact

$$R = \sum_{i \in V} \frac{\text{Rev}_i}{\sum_j \text{Rev}_j} \cdot \Delta h_i(\infty)$$

*Reference: Battiston et al. (2012). DebtRank: Too Central to Fail? Scientific Reports.*

---

## Project Structure

```
supply-chain-credit-contagion/
│
├── project3_scripts/
│   ├── network_builder.py       # 50-firm Moroccan supply chain graph
│   ├── credit_model.py          # PD / LGD / ECL logistic model
│   ├── contagion_engine.py      # DebtRank propagation algorithm
│   ├── stress_scenarios.py      # Scenario definitions + Monte Carlo
│   └── main.py                  # Full pipeline orchestrator
│
├── project3_outputs/
│   ├── fig1_network_graph.png
│   ├── fig2_pd_by_tier.png
│   ├── fig3_contagion_cascade.png
│   └── fig4_ecl_scenario_comparison.png
│
├── Supply_Chain_Credit_Contagion_Model.ipynb   # End-to-end walkthrough
├── requirements.txt
└── README.md
```

---

## Installation & Usage

```bash
# 1. Clone the repository
git clone https://github.com/HamzaBLJ/supply-chain-credit-contagion.git
cd supply-chain-credit-contagion

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the full pipeline (generates all 4 charts)
cd project3_scripts
python main.py

# 4. Or open the interactive notebook
cd ..
jupyter notebook Supply_Chain_Credit_Contagion_Model.ipynb
```

**Expected runtime:** ~45 seconds (including 500 × 2 Monte Carlo simulations).

---

## Network Architecture

The supply chain is modelled as a directed graph G = (V, E):

| Tier | Firms | Size | Role |
|------|-------|------|------|
| Tier 0 — Anchor Buyer | 1 | Large Industrial Group | Core buyer; generates all payment flows |
| Tier 1 — Strategic Suppliers | 10 | Medium–Large | Direct suppliers; chemicals, logistics, BTP |
| Tier 2/3 — SME Sub-contractors | 39 | Small–Micro | Indirect suppliers; highest leverage, most vulnerable |

**Sectors calibrated:** Phosphates/Mining, Agri-food, BTP, Distribution, Services

---

## Calibration & Data

All firm-level ratios are **synthetically generated** from sector median parameters calibrated to:
- Bank Al-Maghrib Financial Stability Reports (2022–2024)
- Banque de France SME Database (Moroccan sector haircuts applied)
- IFRS 9 LGD assumptions consistent with BAM Circular No. 15/G/2021

No proprietary or confidential data is used. The model is fully reproducible from public sources.

---

## Limitations

- Synthetic firm data — production deployment requires actual client financial statements
- Static LGD — dynamic collateral-conditioned LGD would improve precision
- Independent Monte Carlo draws — Gaussian copula would better capture tail dependence
- Single-anchor topology — extension to multi-anchor networks is a planned future iteration

---

## Author

**Belhaj Hamza** — Financial Engineering Student, EMSI Rabat (Class of 2026)

[![LinkedIn](https://img.shields.io/badge/LinkedIn-hamza--belhaj-0077B5?logo=linkedin)](https://linkedin.com/in/hamza-belhaj-622100237)
[![GitHub](https://img.shields.io/badge/GitHub-HamzaBLJ-181717?logo=github)](https://github.com/HamzaBLJ)

**Background:** Corporate banking credit risk analysis (BMCI, 2025) · Industrial P2P procurement (2026) · Financial data engineering.

---

## License

MIT License — see [LICENSE](LICENSE) for details.

---

## References

- Battiston, S. et al. (2012). *DebtRank: Too Central to Fail?* Scientific Reports, 2, 541.
- Bank Al-Maghrib. (2024). *Rapport sur la Stabilite Financiere 2024.*
- IASB. (2014). *IFRS 9: Financial Instruments.*
- Acemoglu, D. et al. (2015). *Systemic Risk and Stability in Financial Networks.* AER, 105(2).
