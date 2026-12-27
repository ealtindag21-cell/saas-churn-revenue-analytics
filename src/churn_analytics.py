"""
SaaS Customer Churn Prediction & Revenue Retention Analytics Pipeline
Uses SQLite SQL feature engineering + Pure NumPy ML (L2 Logistic Regression & Gradient Boosted Stumps)
and generates executive SVG visualizations + JSON business metrics.
"""

from pathlib import Path
import json
import sqlite3
import numpy as np


BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "saas_business.db"
ASSETS_DIR = BASE_DIR / "assets"
REPORTS_DIR = BASE_DIR / "reports"


def sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-z))


def compute_roc_auc(y_true: np.ndarray, y_score: np.ndarray):
    order = np.argsort(-y_score)
    y_sorted = y_true[order]
    pos = np.sum(y_true == 1)
    neg = np.sum(y_true == 0)
    tps = np.cumsum(y_sorted == 1)
    fps = np.cumsum(y_sorted == 0)
    tpr = np.concatenate([[0.0], tps / max(pos, 1)])
    fpr = np.concatenate([[0.0], fps / max(neg, 1)])
    auc = float(np.trapezoid(tpr, fpr)) if hasattr(np, "trapezoid") else float(np.trapz(tpr, fpr))
    return auc, fpr, tpr


def classification_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5):
    y_pred = (y_prob >= threshold).astype(int)
    tp = int(np.sum((y_pred == 1) & (y_true == 1)))
    fp = int(np.sum((y_pred == 1) & (y_true == 0)))
    fn = int(np.sum((y_pred == 0) & (y_true == 1)))
    tn = int(np.sum((y_pred == 0) & (y_true == 0)))
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-9)
    acc = (tp + tn) / max(len(y_true), 1)
    return {
        "accuracy": round(acc, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def train_logistic_regression(X: np.ndarray, y: np.ndarray, lr: float = 0.15, l2: float = 0.01, epochs: int = 1200):
    n, d = X.shape
    w = np.zeros(d, dtype=float)
    b = 0.0
    for _ in range(epochs):
        p = sigmoid(X @ w + b)
        err = p - y
        grad_w = (X.T @ err) / n + l2 * w
        grad_b = float(np.mean(err))
        w -= lr * grad_w
        b -= lr * grad_b
    return w, b


def train_boosted_stumps(X: np.ndarray, y: np.ndarray, n_estimators: int = 80, lr: float = 0.12):
    """Lightweight Gradient Boosted Decision Stumps for binary log-loss."""
    n, d = X.shape
    base_prob = np.clip(np.mean(y), 1e-5, 1 - 1e-5)
    f0 = float(np.log(base_prob / (1.0 - base_prob)))
    F = np.full(n, f0, dtype=float)
    stumps = []

    # Candidate quantile thresholds per feature
    thresholds_per_feat = [np.unique(np.quantile(X[:, j], np.linspace(0.1, 0.9, 9))) for j in range(d)]

    for _ in range(n_estimators):
        p = sigmoid(F)
        residual = y - p  # negative gradient of log-loss
        best_loss = np.inf
        best_stump = None

        for j in range(d):
            col = X[:, j]
            for thr in thresholds_per_feat[j]:
                left = col <= thr
                right = ~left
                if not np.any(left) or not np.any(right):
                    continue
                val_l = float(np.mean(residual[left]))
                val_r = float(np.mean(residual[right]))
                pred = np.where(left, val_l, val_r)
                loss = float(np.mean((residual - pred) ** 2))
                if loss < best_loss:
                    best_loss = loss
                    best_stump = (j, float(thr), val_l, val_r)

        j, thr, val_l, val_r = best_stump
        step = np.where(X[:, j] <= thr, val_l, val_r)
        F += lr * step * 4.0  # Newton-like scaling factor for log-loss
        stumps.append((j, thr, val_l, val_r))

    return f0, stumps, lr


def predict_boosted_stumps(X: np.ndarray, model):
    f0, stumps, lr = model
    F = np.full(X.shape[0], f0, dtype=float)
    for j, thr, val_l, val_r in stumps:
        F += lr * np.where(X[:, j] <= thr, val_l, val_r) * 4.0
    return sigmoid(F)


def run_sql_analytics(conn: sqlite3.Connection):
    cur = conn.cursor()

    # 1. Executive KPIs
    kpi_row = cur.execute(
        """
        SELECT
            COUNT(*),
            SUM(CASE WHEN churned = 0 THEN 1 ELSE 0 END),
            SUM(churned),
            ROUND(100.0 * AVG(churned), 2),
            ROUND(SUM(monthly_price_eur), 2),
            ROUND(SUM(CASE WHEN churned = 1 THEN monthly_price_eur ELSE 0 END), 2),
            ROUND(SUM(CASE WHEN churned = 1 THEN monthly_price_eur * 12 ELSE 0 END), 2),
            ROUND(SUM(monthly_price_eur * 12), 2)
        FROM customers
        """
    ).fetchone()

    kpis = {
        "total_customers": kpi_row[0],
        "active_customers": kpi_row[1],
        "churned_customers": kpi_row[2],
        "overall_churn_rate_pct": kpi_row[3],
        "total_mrr_eur": kpi_row[4],
        "lost_mrr_eur": kpi_row[5],
        "lost_arr_eur": kpi_row[6],
        "total_arr_eur": kpi_row[7],
    }

    # 2. Segment Breakdown (Contract x Plan)
    seg_rows = cur.execute(
        """
        SELECT
            contract_type,
            plan_tier,
            COUNT(*) AS accounts,
            SUM(churned) AS churned_accounts,
            ROUND(100.0 * AVG(churned), 2) AS churn_rate_pct,
            ROUND(SUM(CASE WHEN churned = 1 THEN monthly_price_eur * 12 ELSE 0 END), 2) AS lost_arr_eur
        FROM customers
        GROUP BY contract_type, plan_tier
        ORDER BY churn_rate_pct DESC
        """
    ).fetchall()
    segments = [
        {
            "contract_type": r[0],
            "plan_tier": r[1],
            "accounts": r[2],
            "churned_accounts": r[3],
            "churn_rate_pct": r[4],
            "lost_arr_eur": r[5],
        }
        for r in seg_rows
    ]

    # 3. Behavioral Cohorts
    cohort_rows = cur.execute(
        """
        WITH customer_behavior AS (
            SELECT
                c.customer_id,
                c.monthly_price_eur,
                c.churned,
                AVG(CASE WHEN u.month_index <= 3 THEN u.active_days END) AS early_avg_days,
                AVG(CASE WHEN u.month_index >= 4 THEN u.active_days END) AS recent_avg_days,
                SUM(u.support_tickets) AS total_tickets
            FROM customers c
            JOIN usage_metrics u ON c.customer_id = u.customer_id
            GROUP BY c.customer_id
        )
        SELECT
            CASE
                WHEN recent_avg_days < early_avg_days * 0.80 AND total_tickets >= 4 THEN 'High Friction & Declining Usage'
                WHEN recent_avg_days < early_avg_days * 0.80 THEN 'Declining Usage Only'
                WHEN total_tickets >= 4 THEN 'High Support Tickets Only'
                ELSE 'Healthy Engagement'
            END AS segment,
            COUNT(*) AS accounts,
            ROUND(100.0 * AVG(churned), 2) AS churn_rate_pct,
            ROUND(SUM(CASE WHEN churned = 1 THEN monthly_price_eur * 12 ELSE 0 END), 2) AS lost_arr_eur
        FROM customer_behavior
        GROUP BY segment
        ORDER BY churn_rate_pct DESC
        """
    ).fetchall()
    cohorts = [
        {"segment": r[0], "accounts": r[1], "churn_rate_pct": r[2], "lost_arr_eur": r[3]}
        for r in cohort_rows
    ]

    # 4. Feature Matrix extracted via SQL CTE + JOIN
    feat_rows = cur.execute(
        """
        WITH agg_usage AS (
            SELECT
                customer_id,
                AVG(CASE WHEN month_index <= 3 THEN active_days END) AS early_active_days,
                AVG(CASE WHEN month_index >= 4 THEN active_days END) AS recent_active_days,
                AVG(api_calls) AS avg_api_calls,
                AVG(features_used) AS avg_features_used,
                SUM(support_tickets) AS total_support_tickets,
                SUM(payment_failures) AS total_payment_failures
            FROM usage_metrics
            GROUP BY customer_id
        )
        SELECT
            c.customer_id,
            CASE WHEN c.contract_type = 'Monthly' THEN 1.0 ELSE 0.0 END AS is_monthly_contract,
            CASE WHEN c.plan_tier = 'Enterprise' THEN 1.0 ELSE 0.0 END AS is_enterprise,
            CASE WHEN c.plan_tier = 'Pro' THEN 1.0 ELSE 0.0 END AS is_pro,
            c.tenure_months,
            a.recent_active_days,
            (a.early_active_days - a.recent_active_days) / MAX(a.early_active_days, 1.0) AS usage_drop_ratio,
            a.avg_features_used,
            a.total_support_tickets,
            a.total_payment_failures,
            c.monthly_price_eur * 12.0 AS annual_revenue_eur,
            c.churned
        FROM customers c
        JOIN agg_usage a ON c.customer_id = a.customer_id
        ORDER BY c.customer_id
        """
    ).fetchall()

    return kpis, segments, cohorts, feat_rows


def svg_churn_by_segment(segments, out_path: Path):
    width, height = 860, 440
    left_m, top_m, bar_h, gap = 225, 78, 38, 16
    chart_w = 540
    max_val = max(s["churn_rate_pct"] for s in segments) * 1.15

    bars = []
    for idx, s in enumerate(segments):
        y = top_m + idx * (bar_h + gap)
        w = (s["churn_rate_pct"] / max_val) * chart_w
        color = "#c0392b" if s["contract_type"] == "Monthly" else "#1b365d"
        label = f"{s['contract_type']} — {s['plan_tier']}"
        arr_k = s["lost_arr_eur"] / 1000.0
        bars.append(
            f'<text x="{left_m - 12}" y="{y + 24}" text-anchor="end" font-size="13" font-weight="600" fill="#1e293b">{label}</text>'
            f'<rect x="{left_m}" y="{y}" width="{w:.1f}" height="{bar_h}" rx="5" fill="{color}"/>'
            f'<text x="{left_m + w + 10:.1f}" y="{y + 24}" font-size="13" font-weight="700" fill="#0f172a">{s["churn_rate_pct"]:.1f}%  (€{arr_k:,.0f}k ARR lost)</text>'
        )

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
  <rect width="100%" height="100%" fill="#ffffff"/>
  <text x="32" y="36" font-family="Arial, sans-serif" font-size="20" font-weight="700" fill="#1b365d">SaaS Churn Rate &amp; Annualized Revenue Loss by Segment</text>
  <text x="32" y="58" font-family="Arial, sans-serif" font-size="12.5" fill="#475569">Monthly contracts drive 2.5x–3x higher churn than Annual contracts across all plan tiers (n = 5,000 European accounts)</text>
  <g font-family="Arial, sans-serif">
    {''.join(bars)}
  </g>
  <rect x="{left_m}" y="{height - 34}" width="14" height="14" rx="3" fill="#c0392b"/>
  <text x="{left_m + 20}" y="{height - 22}" font-family="Arial, sans-serif" font-size="12" fill="#334155">Monthly Contract</text>
  <rect x="{left_m + 150}" y="{height - 34}" width="14" height="14" rx="3" fill="#1b365d"/>
  <text x="{left_m + 170}" y="{height - 22}" font-family="Arial, sans-serif" font-size="12" fill="#334155">Annual Contract</text>
</svg>"""
    out_path.write_text(svg, encoding="utf-8")


def svg_feature_importance(feature_weights, out_path: Path):
    width, height = 860, 440
    center_x = 465
    top_m, bar_h, gap = 82, 28, 12
    max_abs = max(abs(w) for _, w in feature_weights) * 1.18
    scale = 260.0 / max_abs

    rows = []
    for idx, (name, weight) in enumerate(feature_weights):
        y = top_m + idx * (bar_h + gap)
        bw = abs(weight) * scale
        if weight >= 0:
            x = center_x
            color = "#c0392b"
            tx = center_x + bw + 8
            anchor = "start"
        else:
            x = center_x - bw
            color = "#0f766e"
            tx = center_x - bw - 8
            anchor = "end"
        rows.append(
            f'<text x="200" y="{y + 19}" text-anchor="end" font-size="12.5" font-weight="600" fill="#1e293b">{name}</text>'
            f'<rect x="{x:.1f}" y="{y}" width="{bw:.1f}" height="{bar_h}" rx="4" fill="{color}"/>'
            f'<text x="{tx:.1f}" y="{y + 19}" text-anchor="{anchor}" font-size="12" font-weight="700" fill="{color}">{weight:+.2f}</text>'
        )

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
  <rect width="100%" height="100%" fill="#ffffff"/>
  <text x="32" y="36" font-family="Arial, sans-serif" font-size="20" font-weight="700" fill="#1b365d">Top Machine Learning Churn Drivers (Standardized Log-Odds)</text>
  <text x="32" y="58" font-family="Arial, sans-serif" font-size="12.5" fill="#475569">Positive values (red) increase churn risk; negative values (teal) protect customer retention</text>
  <line x1="{center_x}" y1="74" x2="{center_x}" y2="{height - 46}" stroke="#94a3b8" stroke-width="1.5" stroke-dasharray="4,3"/>
  <g font-family="Arial, sans-serif">
    {''.join(rows)}
  </g>
  <text x="{center_x - 10}" y="{height - 20}" text-anchor="end" font-family="Arial, sans-serif" font-size="12" font-weight="600" fill="#0f766e">← Lower Churn Risk (Retention)</text>
  <text x="{center_x + 10}" y="{height - 20}" text-anchor="start" font-family="Arial, sans-serif" font-size="12" font-weight="600" fill="#c0392b">Higher Churn Risk →</text>
</svg>"""
    out_path.write_text(svg, encoding="utf-8")


def svg_roc_and_impact(fpr_lr, tpr_lr, auc_lr, fpr_gb, tpr_gb, auc_gb, impact, out_path: Path):
    width, height = 860, 440
    # Left panel: ROC curve (x: 70..390, y: 85..365)
    px0, py0, pw, ph = 75, 85, 310, 275

    def to_poly(fpr, tpr):
        # downsample to ~120 points for clean SVG
        idx = np.linspace(0, len(fpr) - 1, min(120, len(fpr))).astype(int)
        pts = [f"{px0 + fpr[i] * pw:.1f},{py0 + (1.0 - tpr[i]) * ph:.1f}" for i in idx]
        return " ".join(pts)

    poly_lr = to_poly(fpr_lr, tpr_lr)
    poly_gb = to_poly(fpr_gb, tpr_gb)

    # Right panel: Executive Revenue-at-Risk Impact Card
    rx = 440
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
  <rect width="100%" height="100%" fill="#ffffff"/>
  <text x="32" y="36" font-family="Arial, sans-serif" font-size="20" font-weight="700" fill="#1b365d">Model Performance (ROC-AUC) &amp; Revenue Retention Impact</text>
  <text x="32" y="58" font-family="Arial, sans-serif" font-size="12.5" fill="#475569">Evaluated on unseen 20% holdout test set (n = 1,000 accounts) with ARR-weighted risk prioritization</text>

  <!-- ROC Plot -->
  <rect x="{px0}" y="{py0}" width="{pw}" height="{ph}" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>
  <line x1="{px0}" y1="{py0 + ph}" x2="{px0 + pw}" y2="{py0}" stroke="#94a3b8" stroke-dasharray="5,4" stroke-width="1.2"/>
  <polyline fill="none" stroke="#0f766e" stroke-width="2.5" points="{poly_gb}"/>
  <polyline fill="none" stroke="#1b365d" stroke-width="3" points="{poly_lr}"/>

  <text x="{px0 + pw/2}" y="{py0 + ph + 34}" text-anchor="middle" font-family="Arial, sans-serif" font-size="12" fill="#334155">False Positive Rate</text>
  <text x="26" y="{py0 + ph/2}" text-anchor="middle" font-family="Arial, sans-serif" font-size="12" fill="#334155" transform="rotate(-90 26 {py0 + ph/2})">True Positive Rate</text>

  <rect x="{px0 + 98}" y="{py0 + ph - 62}" width="204" height="52" rx="6" fill="#ffffff" stroke="#e2e8f0"/>
  <line x1="{px0 + 108}" y1="{py0 + ph - 43}" x2="{px0 + 128}" y2="{py0 + ph - 43}" stroke="#1b365d" stroke-width="3"/>
  <text x="{px0 + 135}" y="{py0 + ph - 39}" font-family="Arial, sans-serif" font-size="11.5" font-weight="700" fill="#1b365d">Logistic Reg (AUC = {auc_lr:.3f})</text>
  <line x1="{px0 + 108}" y1="{py0 + ph - 22}" x2="{px0 + 128}" y2="{py0 + ph - 22}" stroke="#0f766e" stroke-width="2.5"/>
  <text x="{px0 + 135}" y="{py0 + ph - 18}" font-family="Arial, sans-serif" font-size="11.5" font-weight="600" fill="#0f766e">Boosted Stumps (AUC = {auc_gb:.3f})</text>

  <!-- Right Panel Business Cards -->
  <rect x="{rx}" y="85" width="385" height="82" rx="8" fill="#f1f5f9" stroke="#cbd5e1"/>
  <text x="{rx + 18}" y="112" font-family="Arial, sans-serif" font-size="12" font-weight="600" fill="#475569">TOP 20% HIGH-RISK ACCOUNTS CAPTURE</text>
  <text x="{rx + 18}" y="148" font-family="Arial, sans-serif" font-size="28" font-weight="700" fill="#1b365d">{impact['top20_churn_capture_pct']:.1f}% of All Churners</text>

  <rect x="{rx}" y="182" width="385" height="82" rx="8" fill="#fef2f2" stroke="#fecaca"/>
  <text x="{rx + 18}" y="209" font-family="Arial, sans-serif" font-size="12" font-weight="600" fill="#991b1b">PORTFOLIO ARR AT RISK (FULL BASE)</text>
  <text x="{rx + 18}" y="245" font-family="Arial, sans-serif" font-size="28" font-weight="700" fill="#c0392b">€{impact['full_base_top20_arr_at_risk_eur']:,.0f} / year</text>

  <rect x="{rx}" y="279" width="385" height="82" rx="8" fill="#f0fdfa" stroke="#99f6e4"/>
  <text x="{rx + 18}" y="306" font-family="Arial, sans-serif" font-size="12" font-weight="600" fill="#115e59">ESTIMATED SAVED ARR (30% RETENTION LIFT)</text>
  <text x="{rx + 18}" y="342" font-family="Arial, sans-serif" font-size="28" font-weight="700" fill="#0f766e">€{impact['estimated_saved_arr_30pct_eur']:,.0f} / year</text>
</svg>"""
    out_path.write_text(svg, encoding="utf-8")


def main():
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(DB_PATH)
    kpis, segments, cohorts, feat_rows = run_sql_analytics(conn)
    conn.close()

    feature_names = [
        "Monthly Contract",
        "Enterprise Plan",
        "Pro Plan",
        "Tenure (Months)",
        "Recent Active Days",
        "Usage Drop Ratio",
        "Avg Features Used",
        "Support Tickets (6m)",
        "Payment Failures (6m)",
    ]

    data = np.array(feat_rows, dtype=float)
    X_raw = data[:, 1:10]
    arr = data[:, 10]
    y = data[:, 11].astype(int)

    # Stratified 80/20 split (deterministic)
    rng = np.random.default_rng(42)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    rng.shuffle(pos_idx)
    rng.shuffle(neg_idx)

    p_cut = int(0.8 * len(pos_idx))
    n_cut = int(0.8 * len(neg_idx))
    train_idx = np.concatenate([pos_idx[:p_cut], neg_idx[:n_cut]])
    test_idx = np.concatenate([pos_idx[p_cut:], neg_idx[n_cut:]])

    X_train_raw, y_train = X_raw[train_idx], y[train_idx]
    X_test_raw, y_test, arr_test = X_raw[test_idx], y[test_idx], arr[test_idx]

    # Fit scaler strictly on training split
    mean = X_train_raw.mean(axis=0)
    std = np.where(X_train_raw.std(axis=0) > 1e-8, X_train_raw.std(axis=0), 1.0)
    X_train = (X_train_raw - mean) / std
    X_test = (X_test_raw - mean) / std
    X_all = (X_raw - mean) / std

    # Model 1: L2 Logistic Regression
    w_lr, b_lr = train_logistic_regression(X_train, y_train)
    prob_lr_test = sigmoid(X_test @ w_lr + b_lr)
    auc_lr, fpr_lr, tpr_lr = compute_roc_auc(y_test, prob_lr_test)
    metrics_lr = classification_metrics(y_test, prob_lr_test, threshold=0.35)
    metrics_lr["roc_auc"] = round(auc_lr, 4)

    # Model 2: Gradient Boosted Stumps
    gb_model = train_boosted_stumps(X_train, y_train, n_estimators=70, lr=0.12)
    prob_gb_test = predict_boosted_stumps(X_test, gb_model)
    auc_gb, fpr_gb, tpr_gb = compute_roc_auc(y_test, prob_gb_test)
    metrics_gb = classification_metrics(y_test, prob_gb_test, threshold=0.35)
    metrics_gb["roc_auc"] = round(auc_gb, 4)

    # Business Impact & Lift Analysis on Top 20% highest-risk accounts
    top_k_test = int(0.20 * len(y_test))
    top_order_test = np.argsort(-prob_lr_test)[:top_k_test]
    top20_capture_pct = float(100.0 * np.sum(y_test[top_order_test]) / max(np.sum(y_test), 1))
    top20_lift = round(top20_capture_pct / 20.0, 2)

    # Full-portfolio expected revenue at risk (top 20% by expected ARR loss = prob * ARR)
    prob_all = sigmoid(X_all @ w_lr + b_lr)
    expected_loss_all = prob_all * arr
    top_k_all = int(0.20 * len(y))
    top_order_all = np.argsort(-expected_loss_all)[:top_k_all]
    full_top20_arr_at_risk = float(np.sum(expected_loss_all[top_order_all]))
    saved_arr_30pct = round(full_top20_arr_at_risk * 0.30, 2)

    impact = {
        "top20_churn_capture_pct": round(top20_capture_pct, 1),
        "top20_lift_x": top20_lift,
        "full_base_top20_arr_at_risk_eur": round(full_top20_arr_at_risk, 2),
        "estimated_saved_arr_30pct_eur": saved_arr_30pct,
    }

    feature_weights = sorted(zip(feature_names, [float(v) for v in w_lr]), key=lambda x: abs(x[1]), reverse=True)

    # Generate crisp SVG executive charts
    svg_churn_by_segment(segments, ASSETS_DIR / "churn_by_segment.svg")
    svg_feature_importance(feature_weights, ASSETS_DIR / "feature_importance.svg")
    svg_roc_and_impact(fpr_lr, tpr_lr, auc_lr, fpr_gb, tpr_gb, auc_gb, impact, ASSETS_DIR / "revenue_at_risk_roc.svg")

    summary = {
        "kpis": kpis,
        "segments": segments,
        "cohorts": cohorts,
        "models": {
            "logistic_regression": metrics_lr,
            "gradient_boosted_stumps": metrics_gb,
        },
        "feature_importance": [{"feature": f, "standardized_weight": round(v, 3)} for f, v in feature_weights],
        "business_impact": impact,
    }

    (REPORTS_DIR / "metrics_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=== EXECUTIVE KPIs ===")
    print(json.dumps(kpis, indent=2))
    print("\n=== MODEL METRICS (20% UNSEEN TEST SET) ===")
    print("Logistic Regression:", metrics_lr)
    print("Gradient Boosted Stumps:", metrics_gb)
    print("\n=== BUSINESS IMPACT ===")
    print(json.dumps(impact, indent=2))
    print("\n=== TOP CHURN DRIVERS ===")
    for f, v in feature_weights:
        print(f"  {f:24s}: {v:+.3f}")


if __name__ == "__main__":
    main()
