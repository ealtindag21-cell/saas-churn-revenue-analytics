# European SaaS Customer Churn & Revenue-at-Risk Analytics (SQL + Python + ML)

An end-to-end **Business Analytics & Machine Learning** project analysing **12,000 European B2B SaaS accounts** across **Ireland, the United Kingdom, the Netherlands, Germany, and Luxembourg** to identify churn drivers, quantify Annual Recurring Revenue (ARR) exposure, and design a value-weighted retention strategy.

---

## Executive Summary

| Metric | Verified Result |
|---|---|
| **Portfolio Analysed** | 12,000 European B2B SaaS accounts (9,364 active, 2,636 churned) |
| **Total Monthly Recurring Revenue (MRR)** | €1,931,164 / month |
| **Overall Churn Rate & Lost ARR** | **21.97%** churn · **€3,531,250** annualised ARR lost |
| **Best Predictive Model (Test Set, n = 2,400)** | **L2 Logistic Regression — 0.870 ROC-AUC** (GBDT: **0.868 ROC-AUC**) |
| **Top-10% Risk Decile Performance** | **3.49× Lift** — captures **34.7%** of all churners within top 10% scored accounts |
| **Active High-Risk Exposure (≥35% risk)** | 1,173 accounts representing **€739,303** expected ARR at risk |
| **Recommended Segmented Retention ROI** | **€130,837** projected ARR saved · **€27,876** cost · **369.4% ROI** *(vs. 5.0% for unsegmented outreach)* |

---

## Key Business Findings

### 1. Monthly Billing Is the #1 Structural Churn Driver (32.9% GBDT Gain Share)
Across every tier, monthly subscribers churn **4× to 8× faster** than annual contract holders:
* **Starter Plan:** 40.0% monthly churn (€1.43M ARR lost) vs. 10.1% annual churn.
* **Growth Plan:** 26.1% monthly churn (€1.22M ARR lost) vs. 4.5% annual churn.
* **Enterprise Plan:** 18.1% monthly churn (€441k ARR lost) vs. 2.2% annual churn.

![Churn by Contract Type and Plan Tier](outputs/01_churn_by_contract_and_tier.svg)

---

### 2. European Market Exposure (Active MRR vs. Churn Rate)
* **Luxembourg (20.7%)** and the **Netherlands (21.0%)** outperform the 22.0% European portfolio average.
* **Ireland (22.6%)**, **Germany (22.5%)**, and the **United Kingdom (22.2%)** account for over **€2.48M** in combined annualised lost ARR, making them the priority markets for annual-contract migration incentives.

![European Market Performance](outputs/02_country_mrr_churn.svg)

---

### 3. Machine Learning Churn Prediction & Actionable Drivers
Two models were trained and evaluated on a stratified 80/20 split (`n_train = 9,600`, `n_test = 2,400`):

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | Top-10% Lift |
|---|---|---|---|---|---|---|
| **L2 Logistic Regression** *(Production)* | **83.7%** | 65.5% | **54.3%** | **0.593** | **0.870** | **3.49×** |
| **Gradient Boosted Trees (Depth-2)** | 83.4% | **67.9%** | 46.1% | 0.549 | 0.868 | 3.47× |

**Top Predictive Signals:**
1. **Monthly Contract (32.9%)**
2. **30-Day Login Change % (17.0%)** — sudden engagement drops precede cancellation.
3. **Payment Failures in Last 12m (13.5%)** — involuntary churn & billing friction.
4. **Support Tickets in Last 90d (9.3%)** — unresolved service issues.

![ML Churn Drivers and ROC Comparison](outputs/03_ml_drivers_and_roc.svg)

---

### 4. Why Value-Weighted Retention Beats Blanket Outreach (369% vs. 5% ROI)
A critical business takeaway from scoring all **9,364 active accounts**:
* **Naive Blanket Outreach:** Calling all 1,173 high-risk accounts at €150/account (€175,950 cost) yields only **5.0% ROI** because low-MRR Starter accounts cost nearly as much to save as they generate.
* **Recommended Value-Weighted Strategy:**
  1. **High-Touch Customer Success (€150/account)** focused strictly on the **Top 100 Highest Expected-ARR-at-Risk accounts** (€199,415 expected ARR at risk → €49,854 projected ARR saved → **232.4% ROI**).
  2. **Automated Digital Retention Flows (€12/account)** (billing retry + annual-switch discount email) for the remaining 1,073 high-risk accounts.
  * **Combined Business Impact:** **€130,837** projected ARR recovered on **€27,876** total spend = **€102,961 net benefit (369.4% ROI)**.

An exportable action queue for the Customer Success team is generated in [`outputs/priority_retention_list.csv`](outputs/priority_retention_list.csv), tagging each top-100 account with a specific recommended intervention.

---

## Repository Structure

```text
saas-churn-revenue-analytics/
├── data/
│   ├── saas_customers.csv           # 12,000 European B2B SaaS accounts (reproducible simulated dataset)
│   └── saas_customers.db            # SQLite database for SQL analysis
├── sql/
│   └── business_analysis.sql        # 6 SQL queries (CTEs, Window Functions, Cohort & Market KPIs)
├── src/
│   ├── generate_data.py             # Reproducible European SaaS data generator + SQLite loader
│   └── train_and_analyze.py         # SQL runner, NumPy ML models, ROI sizing & SVG chart generator
├── outputs/
│   ├── 01_churn_by_contract_and_tier.svg
│   ├── 02_country_mrr_churn.svg
│   ├── 03_ml_drivers_and_roc.svg
│   ├── priority_retention_list.csv  # Top 100 at-risk accounts ranked by Expected ARR at Risk
│   ├── summary_metrics.json         # Verified model & ROI summary
│   └── sql_results/                 # CSV exports of all 6 SQL queries
├── requirements.txt
└── README.md
```

---

## How to Run Locally

```bash
pip install -r requirements.txt
python3 src/generate_data.py
python3 src/train_and_analyze.py
```

*Note: The dataset is a realistic, reproducible synthetic simulation (`seed=42`) designed to mirror European B2B SaaS subscription dynamics without exposing proprietary company data.*

---

**Author:** Efe Altındağ — BSc (Hons) Computer Science, University of the West of England (UWE Bristol)
