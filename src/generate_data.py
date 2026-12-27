"""
Generate a realistic European SaaS subscription & usage relational SQLite database.

Tables:
  - customers (5,000 B2B/B2C accounts across Ireland, UK, Netherlands, Germany)
  - usage_metrics (30,000 monthly engagement, billing & support records — 6 months/account)
"""

from pathlib import Path
import sqlite3
import numpy as np


BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "saas_business.db"


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def build_database(n_customers: int = 5000, seed: int = 42) -> None:
    rng = np.random.default_rng(seed)
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    if DB_PATH.exists():
        DB_PATH.unlink()

    countries = np.array(["Ireland", "United Kingdom", "Netherlands", "Germany"])
    country_probs = [0.24, 0.30, 0.24, 0.22]

    plans = np.array(["Starter", "Pro", "Enterprise"])
    plan_probs = [0.50, 0.36, 0.14]
    plan_price = {"Starter": 29.0, "Pro": 99.0, "Enterprise": 299.0}

    # Customer-level attributes
    cust_countries = rng.choice(countries, size=n_customers, p=country_probs)
    cust_plans = rng.choice(plans, size=n_customers, p=plan_probs)

    # Enterprise more likely to be on Annual contracts
    contract_types = []
    for p in cust_plans:
        p_annual = 0.72 if p == "Enterprise" else (0.48 if p == "Pro" else 0.22)
        contract_types.append("Annual" if rng.random() < p_annual else "Monthly")
    contract_types = np.array(contract_types)

    tenure_months = rng.integers(3, 37, size=n_customers)
    monthly_prices = np.array([plan_price[p] for p in cust_plans])

    # Latent customer health score (drives realistic behavioral signals + churn)
    latent_risk = rng.normal(0.0, 1.0, size=n_customers)

    usage_rows = []
    recent_active_days = np.zeros(n_customers)
    usage_drop_ratio = np.zeros(n_customers)
    total_tickets = np.zeros(n_customers)
    total_payment_fails = np.zeros(n_customers)

    metric_id = 1
    for i in range(n_customers):
        cid = i + 1
        base_days = 19.0 if cust_plans[i] == "Enterprise" else (15.5 if cust_plans[i] == "Pro" else 11.5)
        base_days = max(2.0, base_days - 2.6 * latent_risk[i])

        early_days_sum = 0.0
        late_days_sum = 0.0
        t_sum = 0
        pf_sum = 0

        for m in range(1, 7):  # 6 months of trailing usage
            # Riskier accounts show steeper usage decay in months 4-6
            trend = -1.3 * max(0.0, latent_risk[i]) * (m / 6.0)
            active_days = int(np.clip(round(base_days + trend + rng.normal(0, 2.2)), 0, 30))
            api_calls = int(max(0, round(active_days * (45 if cust_plans[i] == "Enterprise" else 22) + rng.normal(0, 60))))
            features_used = int(np.clip(round(2 + active_days / 4.2 + (2 if cust_plans[i] == "Enterprise" else 0) + rng.normal(0, 0.9)), 1, 12))

            ticket_rate = max(0.08, 0.35 + 0.55 * max(0.0, latent_risk[i]) + (0.25 if m >= 5 and latent_risk[i] > 0.4 else 0.0))
            support_tickets = int(rng.poisson(ticket_rate))

            fail_prob = 0.02 + 0.09 * sigmoid(latent_risk[i] - 0.5) + (0.04 if contract_types[i] == "Monthly" else 0.0)
            payment_failures = int(rng.random() < fail_prob)

            usage_rows.append((metric_id, cid, m, active_days, api_calls, features_used, support_tickets, payment_failures))
            metric_id += 1

            if m <= 3:
                early_days_sum += active_days
            else:
                late_days_sum += active_days
            t_sum += support_tickets
            pf_sum += payment_failures

        early_avg = max(1.0, early_days_sum / 3.0)
        late_avg = late_days_sum / 3.0
        recent_active_days[i] = late_avg
        usage_drop_ratio[i] = (early_avg - late_avg) / early_avg
        total_tickets[i] = t_sum
        total_payment_fails[i] = pf_sum

    # Ground-truth churn probability driven by realistic SaaS business factors
    is_monthly = (contract_types == "Monthly").astype(float)
    is_enterprise = (cust_plans == "Enterprise").astype(float)
    is_pro = (cust_plans == "Pro").astype(float)

    logit = (
        -2.35
        + 1.35 * is_monthly
        - 0.45 * is_enterprise
        - 0.15 * is_pro
        - 0.14 * recent_active_days
        + 1.55 * usage_drop_ratio
        + 0.32 * total_tickets
        + 0.95 * total_payment_fails
        - 0.035 * tenure_months
        + rng.normal(0.0, 0.45, size=n_customers)
    )
    churn_probs = sigmoid(logit)
    churned = (rng.random(n_customers) < churn_probs).astype(int)

    # Create signup dates spread across 2023-2026
    customer_rows = []
    for i in range(n_customers):
        cid = i + 1
        months_ago = int(tenure_months[i])
        year = 2026 - (months_ago // 12)
        month = max(1, 12 - (months_ago % 12))
        day = int(rng.integers(1, 28))
        signup_date = f"{year:04d}-{month:02d}-{day:02d}"
        customer_rows.append((
            cid,
            signup_date,
            str(cust_countries[i]),
            str(cust_plans[i]),
            str(contract_types[i]),
            float(monthly_prices[i]),
            int(tenure_months[i]),
            int(churned[i]),
        ))

    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.executescript(
        """
        CREATE TABLE customers (
            customer_id INTEGER PRIMARY KEY,
            signup_date TEXT NOT NULL,
            country TEXT NOT NULL,
            plan_tier TEXT NOT NULL,
            contract_type TEXT NOT NULL,
            monthly_price_eur REAL NOT NULL,
            tenure_months INTEGER NOT NULL,
            churned INTEGER NOT NULL
        );

        CREATE TABLE usage_metrics (
            metric_id INTEGER PRIMARY KEY,
            customer_id INTEGER NOT NULL,
            month_index INTEGER NOT NULL,
            active_days INTEGER NOT NULL,
            api_calls INTEGER NOT NULL,
            features_used INTEGER NOT NULL,
            support_tickets INTEGER NOT NULL,
            payment_failures INTEGER NOT NULL,
            FOREIGN KEY (customer_id) REFERENCES customers(customer_id)
        );

        CREATE INDEX idx_usage_customer ON usage_metrics(customer_id, month_index);
        """
    )

    cur.executemany("INSERT INTO customers VALUES (?, ?, ?, ?, ?, ?, ?, ?)", customer_rows)
    cur.executemany("INSERT INTO usage_metrics VALUES (?, ?, ?, ?, ?, ?, ?, ?)", usage_rows)
    conn.commit()
    conn.close()

    print(f"Database created: {DB_PATH}")
    print(f"Customers: {len(customer_rows):,} | Usage records: {len(usage_rows):,} | Overall churn rate: {churned.mean()*100:.2f}%")


if __name__ == "__main__":
    build_database()
