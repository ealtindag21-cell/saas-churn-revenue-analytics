"""
Generate a realistic European B2B SaaS subscription dataset (12,000 accounts)
and load it into both CSV and SQLite for SQL + Machine Learning analysis.
"""

import csv
import os
import sqlite3
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
CSV_PATH = os.path.join(DATA_DIR, "saas_customers.csv")
DB_PATH = os.path.join(DATA_DIR, "saas_customers.db")


def generate_dataset(n_customers: int = 12000, seed: int = 42) -> None:
    os.makedirs(DATA_DIR, exist_ok=True)
    rng = np.random.default_rng(seed)

    countries = ["Ireland", "United Kingdom", "Netherlands", "Germany", "Luxembourg"]
    country_probs = [0.22, 0.28, 0.20, 0.20, 0.10]
    country_churn_shift = {
        "Ireland": -0.05,
        "United Kingdom": 0.08,
        "Netherlands": -0.10,
        "Germany": 0.04,
        "Luxembourg": -0.15,
    }

    plans = ["Starter", "Growth", "Enterprise"]
    plan_probs = [0.48, 0.37, 0.15]
    plan_base_fee = {"Starter": 49.0, "Growth": 149.0, "Enterprise": 499.0}

    rows = []
    for idx in range(1, n_customers + 1):
        customer_id = f"EU-{idx:05d}"
        country = rng.choice(countries, p=country_probs)
        plan = rng.choice(plans, p=plan_probs)

        # Enterprise accounts are far more likely to sign annual contracts
        if plan == "Enterprise":
            contract_type = rng.choice(["Monthly", "Annual"], p=[0.22, 0.78])
        elif plan == "Growth":
            contract_type = rng.choice(["Monthly", "Annual"], p=[0.52, 0.48])
        else:
            contract_type = rng.choice(["Monthly", "Annual"], p=[0.74, 0.26])

        # Monthly recurring revenue in EUR (Annual plans get ~15% discount)
        base_fee = plan_base_fee[plan]
        addon_fee = rng.choice([0, 20, 50, 120], p=[0.55, 0.22, 0.15, 0.08])
        discount = 0.85 if contract_type == "Annual" else 1.0
        monthly_fee_eur = round((base_fee + addon_fee) * discount, 2)

        # Tenure in months (annual & enterprise tend to stay longer)
        if contract_type == "Annual":
            tenure_months = int(np.clip(rng.gamma(shape=3.2, scale=7.0), 1, 60))
        else:
            tenure_months = int(np.clip(rng.gamma(shape=1.8, scale=6.0), 1, 60))

        # Product engagement metrics
        baseline_sessions = {"Starter": 9.0, "Growth": 16.0, "Enterprise": 28.0}[plan]
        weekly_logins = int(np.clip(rng.normal(baseline_sessions, baseline_sessions * 0.42), 0, 75))
        login_change_30d_pct = round(float(np.clip(rng.normal(-4.0, 28.0), -90.0, 80.0)), 1)

        # Customer friction metrics
        support_tickets_90d = int(np.clip(rng.poisson(lam=1.6), 0, 12))
        payment_failures_12m = int(rng.choice([0, 1, 2, 3], p=[0.76, 0.14, 0.07, 0.03]))
        nps_score = int(np.clip(rng.normal(7.1 - 0.55 * support_tickets_90d, 2.0), 1, 10))
        onboarding_completed = int(rng.choice([1, 0], p=[0.84, 0.16]))

        # Realistic underlying churn probability (non-linear + business drivers)
        logit = -2.35
        logit += country_churn_shift[country]
        logit += 1.15 if contract_type == "Monthly" else -0.65
        logit += 0.35 if plan == "Starter" else (-0.10 if plan == "Growth" else -0.45)
        logit += -0.048 * tenure_months
        logit += -0.045 * weekly_logins
        logit += -0.028 * login_change_30d_pct  # sharp drop in logins increases churn
        logit += 0.34 * support_tickets_90d
        logit += 0.72 * payment_failures_12m
        logit += -0.22 * (nps_score - 6.0)
        logit += 0.75 if onboarding_completed == 0 else 0.0
        # Non-linear interaction: monthly + high tickets + login drop
        if contract_type == "Monthly" and support_tickets_90d >= 3 and login_change_30d_pct < -20:
            logit += 1.05
        if payment_failures_12m >= 2 and tenure_months <= 6:
            logit += 0.85

        prob = 1.0 / (1.0 + np.exp(-logit))
        churned = int(rng.random() < prob)

        rows.append(
            {
                "customer_id": customer_id,
                "country": country,
                "plan_tier": plan,
                "contract_type": contract_type,
                "tenure_months": tenure_months,
                "monthly_fee_eur": monthly_fee_eur,
                "weekly_logins": weekly_logins,
                "login_change_30d_pct": login_change_30d_pct,
                "support_tickets_90d": support_tickets_90d,
                "payment_failures_12m": payment_failures_12m,
                "nps_score": nps_score,
                "onboarding_completed": onboarding_completed,
                "churned": churned,
            }
        )

    fieldnames = list(rows[0].keys())
    with open(CSV_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    # Load into SQLite database for SQL analysis
    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE saas_customers (
            customer_id TEXT PRIMARY KEY,
            country TEXT NOT NULL,
            plan_tier TEXT NOT NULL,
            contract_type TEXT NOT NULL,
            tenure_months INTEGER NOT NULL,
            monthly_fee_eur REAL NOT NULL,
            weekly_logins INTEGER NOT NULL,
            login_change_30d_pct REAL NOT NULL,
            support_tickets_90d INTEGER NOT NULL,
            payment_failures_12m INTEGER NOT NULL,
            nps_score INTEGER NOT NULL,
            onboarding_completed INTEGER NOT NULL,
            churned INTEGER NOT NULL
        );
        """
    )
    cur.executemany(
        """
        INSERT INTO saas_customers VALUES (
            :customer_id, :country, :plan_tier, :contract_type,
            :tenure_months, :monthly_fee_eur, :weekly_logins,
            :login_change_30d_pct, :support_tickets_90d,
            :payment_failures_12m, :nps_score, :onboarding_completed,
            :churned
        );
        """,
        rows,
    )
    conn.commit()
    conn.close()

    churn_rate = sum(r["churned"] for r in rows) / len(rows) * 100
    total_mrr = sum(r["monthly_fee_eur"] for r in rows)
    print(f"Generated {len(rows):,} European SaaS accounts -> {CSV_PATH}")
    print(f"Loaded SQLite database -> {DB_PATH}")
    print(f"Overall Churn Rate: {churn_rate:.2f}% | Total MRR: EUR {total_mrr:,.2f}")


if __name__ == "__main__":
    generate_dataset()
