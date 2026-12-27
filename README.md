# SaaS Customer Churn Prediction & Revenue Retention Analytics (SQL + Python ML)

An end-to-end **Business Analytics & Machine Learning** project analysing **5,000 European B2B/B2C SaaS accounts** and **30,000 monthly usage, support, and billing records** across Ireland, the United Kingdom, the Netherlands, and Germany.

The pipeline combines **relational SQL analytics** (CTEs, JOINs, cohort segmentation, window functions) with **machine learning churn scoring** (L2-Regularized Logistic Regression & Gradient Boosted Decision Stumps) to quantify **Annual Recurring Revenue (ARR) at risk** and prioritise high-ROI retention actions.

---

## Executive Summary & Verified Results

| Metric | Value |
|---|---|
| **Portfolio Size** | 5,000 accounts · 30,000 monthly usage records · €5.51M Total ARR |
| **Overall Churn Rate** | **17.36%** (868 churned accounts · **€610,824 ARR lost**) |
| **Best ML Model (Unseen 20% Test Set)** | L2 Logistic Regression — **ROC-AUC: 0.908** · Accuracy: **89.1%** |
| **Benchmark Model** | Gradient Boosted Stumps — **ROC-AUC: 0.896** · Precision: **69.5%** |
| **Top-20% Risk Targeting Lift** | Captures **71.3% of all churners** (**3.56× lift** over random targeting) |
| **ARR-Weighted Retention Impact** | **€411,093 ARR at risk** in top 20% → **~€123,328/year saved** (at 30% save rate) |

---

## Key Business Insights

### 1. Contract Structure & Revenue Loss by Segment
Monthly subscriptions churn **3× to 5× higher** than annual plans across every tier (Monthly Starter: **28.0%** vs. Annual Starter: **8.6%**; Monthly Enterprise: **11.1%** vs. Annual Enterprise: **2.2%**).

![Churn Rate & ARR Loss by Segment](assets/churn_by_segment.svg)

### 2. Primary Drivers of Customer Churn (ML Feature Weights)
High support ticket volume (`+0.84`), monthly billing (`+0.63`), repeated payment failures (`+0.59`), and declining active usage (`-0.50`) are the strongest predictors of cancellation. Accounts exhibiting both **high support friction and declining usage** churn at **59.95%** — nearly **10× higher** than healthy accounts (**6.10%**).

![Top ML Churn Drivers](assets/feature_importance.svg)

### 3. Model Performance & Financial Prioritisation
Rather than targeting customers solely by churn probability, accounts are ranked by **Expected ARR Loss (`P(churn) × Annual Revenue`)**. Targeting the top 20% highest revenue-at-risk accounts focuses Customer Success effort on **€411k in annualised revenue**.

![ROC Curve & Revenue Impact](assets/revenue_at_risk_roc.svg)

---

## Strategic Business Recommendations
1. **Annual Plan Migration Incentives:** Offer a 15% annual-upgrade discount to Monthly Pro accounts with 6+ months tenure — targeting the single largest source of lost ARR (€228,096/yr).
2. **Proactive Customer Success Alerts:** Trigger automated account-manager outreach whenever a customer logs **≥4 support tickets** alongside a **≥20% drop in active days** (the 60% churn cohort).
3. **Automated Billing Recovery (Dunning):** Introduce smart payment retry schedules and card-expiry reminders to address payment failures (`+0.59` churn driver).

---

## Project Architecture

```text
saas-churn-revenue-analytics/
├── sql/
│   └── business_analysis.sql      # Production SQL suite (CTEs, JOINs, Window Functions, ML feature query)
├── src/
│   ├── generate_data.py           # Builds relational SQLite DB (5,000 customers, 30,000 usage rows)
│   └── churn_analytics.py         # SQL feature extraction, ML training/evaluation, SVG chart export
├── data/
│   └── saas_business.db           # SQLite relational database
├── assets/                        # Generated executive SVG visualisations
└── reports/
    └── metrics_summary.json       # Verified KPIs, model metrics, and revenue impact
```

## How to Run Locally

```bash
# 1. Generate the relational SQLite database (5,000 accounts, 30,000 records)
python3 src/generate_data.py

# 2. Run the SQL analytics suite directly via sqlite3
sqlite3 -header -column data/saas_business.db < sql/business_analysis.sql

# 3. Train ML models, evaluate holdout performance, and regenerate charts & JSON report
python3 src/churn_analytics.py
```

*Requires only Python 3.9+ and `numpy` (SQLite is included in the Python standard library).*

---

**Author:** Efe Altındağ — BSc (Hons) Computer Science, UWE Bristol  
**Contact:** `efe.altindag@gmail.com` · [LinkedIn](https://linkedin.com/in/efe-altindag)
