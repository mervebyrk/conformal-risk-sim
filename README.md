# 🛡️ conformal-risk-sim

🇬🇧 **English** | 🇹🇷 [Türkçe](README.tr.md)

[![CI](https://github.com/mervebyrk/conformal-risk-sim/actions/workflows/ci.yml/badge.svg)](https://github.com/mervebyrk/conformal-risk-sim/actions/workflows/ci.yml)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/downloads/)
[![Leakage Gate: ml-leakcheck](https://img.shields.io/badge/leakage%20gate-ml--leakcheck-brightgreen.svg)](https://github.com/mervebyrk/ml-leakcheck)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **ROC-AUC 0.98 alone is not enough:** An open-source financial risk and **Human-in-the-Loop (HITL)** decision simulator for banking/fintech fraud and churn. Instead of stopping at `threshold = 0.50` or F1, it optimizes **real business cost** and **analyst review capacity** using **Asymmetric Mondrian Conformal Prediction**, **Adaptive Conformal Inference (ACI)** under concept drift, and **SHAP Top-3 Rationale Cards**.

---

## 💡 What Problem Does It Solve?

Most ML fraud/churn projects end with a binary threshold (`p >= 0.50 -> block`). In production risk operations, that fails for three reasons:

1. **Asymmetric Financial Costs:** Missing a fraud (False Negative, e.g., **1,500 EUR / 4,500 TRY**) is vastly more expensive than falsely blocking a legitimate customer (False Positive, e.g., **120 EUR / 350 TRY**).
2. **Model Uncertainty:** A classifier can be 99% confident on clear cases while genuinely uncertain on borderline transactions. Uncertain cases should be separated with **finite-sample statistical coverage guarantees** rather than forced into binary decisions.
3. **Limited Analyst Capacity:** Risk teams can only manually review a fixed number of flagged transactions per hour or day.

**`conformal-risk-sim` turns binary risk scores into a capacity-aware 3-zone decision engine:**

```mermaid
flowchart LR
    A["Transaction Stream (Temporal Replay)"] --> B["Model Probability p(fraud | x)"]
    B --> C["Asymmetric Mondrian Conformal / ACI"]
    C -->|"{0} Confident Legit"| D["✅ Auto-Approve"]
    C -->|"{1} Confident Fraud"| E["🚫 Auto-Block"]
    C -->|"{0,1} Uncertain"| F["🧑‍💻 HITL Analyst Queue"]
    F -->|"Within Capacity: Ranked by Expected Loss (p × FN)"| G["🪪 SHAP Top-3 Rationale Card"]
    F -->|"Capacity Overflow"| H["⚖️ Bayes Cost-Optimal Threshold t*"]
```

---

## 📊 Verified Benchmarks (Real-World Data & Concept Drift Replay)

To validate robustness beyond synthetic data, the simulator is benchmarked end-to-end on the **284,807-transaction ULB European Credit Card Fraud** dataset as well as a **90-day fintech concept drift** replay. Both datasets are switchable with one click in the Streamlit UI.

### 1. Real-World Benchmark: ULB European Credit Card Fraud (OpenML ID 1597)
- **Dataset:** 284,807 real European cardholder transactions over 48 hours (492 frauds — **0.17% extreme class imbalance**).
- **Strict Chronological Split:** First 60% Train (`170,884`) → Next 20% Calibration (`56,961`) → Last 20% Test (`56,962`, `75` real frauds).
- **Model Performance (Test):** `ROC-AUC = 0.9791` | `PR-AUC = 0.7941` | `ECE = 0.0003`.
- **Business Assumptions:** Fraud Loss = `1,500 EUR`, False Block Cost = `120 EUR`, Manual Review Cost = `15 EUR`, Capacity = `40 cases/hour`, Asymmetric Mondrian (`α₁ = 0.12`, `α₀ = 0.0003`).

| Strategy | Total Cost (EUR) | Missed Fraud (FN) | False Blocks (FP) | HITL Review Cost | Fraud Capture |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Classic Threshold (`0.50`) | `32,460` | `31,500` | `960` | `0` | `72.0%` |
| Bayes Cost-Optimal (`t* = 0.07`) | `29,040` | `27,000` | `2,040` | `0` | `76.0%` |
| **Conformal HITL (Asymmetric Mondrian)** | **`28,120`** | **`17,130`** | `4,990` | `6,000` | **`84.8%`** |

> **Key Engineering Insight (Why Asymmetric Mondrian?):** Under extreme real-world imbalance (`0.13%` test fraud rate), using a symmetric error budget (`α₀ = α₁ = 0.08`) causes ~8% of legitimate cardholders to be auto-blocked. Separating the legitimate-class auto-block tolerance (`α₀ = 0.0003`) from the fraud-class miss tolerance (`α₁ = 0.12`) lifts fraud capture from **72.0% to 84.8%** while achieving lower total financial cost than both the classic `0.50` and Bayes cost-optimal thresholds.

### 2. Concept Drift Scenario: 90-Day Fintech Fraud Replay (Synthetic)
- **Dataset:** 12,000 time-stamped transactions (`7,200` Train / `2,400` Calibration / `2,400` Test). Fraudsters shift tactics in the tail of the test period (**concept drift** — fraud rate rises from 11% to 19%).
- **Business Assumptions:** Fraud Loss = `4,500 TRY`, False Block Cost = `350 TRY`, Manual Review Cost = `45 TRY`, Capacity = `45 cases/day`, `α = 0.10`.

| Strategy | Total Cost (TRY) | Missed Fraud (FN) | False Blocks (FP) | HITL Review Cost | Fraud Capture |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Classic Threshold (`0.50`) | `1,960,350` | `1,953,000` | `7,350` | `0` | `6.9%` |
| Bayes Cost-Optimal (`t* = 0.07`) | `1,011,450` | `823,500` | `187,950` | `0` | `60.7%` |
| **Conformal HITL (3-Zone)** | **`676,345`** | **`573,930`** | **`64,435`** | `37,980` | **`72.6%`** |

---

## 🧰 Architecture & Tech Stack Map

| Component / Library | Role | Module |
| :--- | :--- | :--- |
| **Real Data Loader (`fetch_openml`)** | Fetches OpenML 1597 (284,807 real ULB transactions) and maps it into chronological hourly replay windows. | `src/risk_sim/data/real_loader.py` |
| **Drift Generator & Temporal Splitter** | Generates 90-day fintech concept drift data and enforces strict leak-free Train / Calibration / Test splits. | `src/risk_sim/data/loader.py` |
| **Classifier & Calibration (`lightgbm`, `scikit-learn`)** | Trains LightGBM (with automatic `HistGradientBoostingClassifier` fallback) and computes ROC-AUC, PR-AUC, Brier, and ECE. | `src/risk_sim/models/trainer.py` |
| **Split / Asymmetric Mondrian Conformal & ACI** | Finite-sample 3-zone prediction sets (`{0}`, `{0,1}`, `{1}`) with $O(1)$ sorted quantiles and online `αₜ` adaptation (Gibbs & Candès, 2021). | `src/risk_sim/models/conformal.py` |
| **SHAP Rationale Card (`shap.TreeExplainer`)** | Extracts the top 3 risk-increasing / risk-decreasing drivers for each HITL transaction as human-readable analyst bullets. | `src/risk_sim/models/explain.py` |
| **Cost Matrix & Capacity Router** | Computes FN/FP/HITL net cost, Bayes-optimal threshold $t^* = \frac{C_{FP}}{C_{FP}+C_{FN}}$, and expected-loss queue prioritization. | `src/risk_sim/decision/cost_matrix.py`, `router.py` |
| **Drift Replay Evaluator** | Tracks rolling coverage, fraud recall, `αₜ` dynamics, and daily/hourly net cost for Static Split Conformal vs. ACI. | `src/risk_sim/evaluation/drift_sim.py` |
| **Interactive Simulator (`streamlit`, `plotly`)** | 2 built-in datasets, 4 interactive cost/capacity sliders, and 3 tabs (Cost Simulator, Analyst SHAP Queue, Drift & ACI). | `app/streamlit_app.py` |
| **Leakage CI Gate (`ml-leakcheck`, `pytest`, GitHub Actions)** | Automated checks for temporal cutoff violations, entity overlap, adversarial validation, and static AST code leakage. | `tests/test_leakage.py`, `.github/workflows/ci.yml` |

---

## 📁 Project Structure

```text
conformal-risk-sim/
├── .github/workflows/ci.yml           # pytest + ml-leakcheck data & code leakage gate
├── data/
│   ├── real_creditcard/               # Precomputed ULB real artifacts (56.9k calib + 56.9k test + top-1500 SHAP)
│   └── sample/                        # Precomputed 90-day concept drift replay artifacts
├── src/risk_sim/
│   ├── data/
│   │   ├── loader.py                  # Temporal splitter & synthetic drift generator
│   │   └── real_loader.py             # ULB Credit Card Fraud (OpenML 1597) loader
│   ├── models/
│   │   ├── trainer.py                 # LightGBM / HistGBDT training & calibration metrics
│   │   ├── conformal.py               # Split, Asymmetric Mondrian & Adaptive Conformal (ACI)
│   │   └── explain.py                 # SHAP Top-3 analyst rationale card generator
│   ├── decision/
│   │   ├── cost_matrix.py             # Financial cost matrix & Bayes-optimal threshold
│   │   └── router.py                  # 3-zone router with per-period analyst capacity cap
│   ├── evaluation/
│   │   └── drift_sim.py               # Time-windowed coverage & cost replay comparison
│   └── pipeline.py                    # End-to-end artifact builder for both datasets
├── app/
│   └── streamlit_app.py               # 3-tab interactive Streamlit simulator
└── tests/
    ├── test_leakage.py                # ml-leakcheck runtime & AST leakage gate
    ├── test_cost_matrix.py
    └── test_conformal_router.py
```

---

## 🚀 Quick Start

### 1. Installation

```bash
git clone https://github.com/mervebyrk/conformal-risk-sim.git
cd conformal-risk-sim
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### 2. Launch the Interactive Simulator

```bash
streamlit run app/streamlit_app.py
```

The app loads precomputed parquet artifacts in milliseconds and lets you toggle between **ULB European Credit Card Fraud (284,807 real transactions)** and the **90-Day Fintech Concept Drift** scenario from the sidebar.

To rebuild artifacts from scratch (downloads OpenML 1597 automatically):

```bash
python -m risk_sim.pipeline all       # Rebuild both real & synthetic artifacts
python -m risk_sim.pipeline real      # Rebuild ULB Credit Card Fraud artifacts only
python -m risk_sim.pipeline synthetic # Rebuild synthetic concept drift artifacts only
```

### 3. Run Tests & `ml-leakcheck` Gate

```bash
pytest -v
ml-leakcheck scan-code src/risk_sim
```

---

## 📚 Dataset & Academic References

- **ULB Credit Card Fraud Dataset (OpenML ID 1597):** Andrea Dal Pozzolo, Olivier Caelen, Reid A. Johnson, Gianluca Bontempi (2015). *Calibrating Probability with Undersampling for Unbalanced Classification.* IEEE SSCI, pp. 159–166.
- **Adaptive Conformal Inference (ACI):** Isaac Gibbs & Emmanuel Candès (2021). *Adaptive Conformal Inference Under Distribution Shift.* NeurIPS 2021.
- **Leakage CI Gate (Dogfooding):** [`ml-leakcheck`](https://github.com/mervebyrk/ml-leakcheck) — Automated runtime dataset and static AST code leakage checker for tabular and time-series ML pipelines.

---

## 📄 License

MIT — see [LICENSE](LICENSE) for details.
