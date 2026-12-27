"""
End-to-end Business Analytics & Machine Learning Pipeline:
1. Executes SQL analytics queries against SQLite (data/saas_customers.db)
2. Trains and compares Logistic Regression vs. Gradient Boosted Trees (NumPy)
3. Quantifies Expected Annual Revenue at Risk (EUR) & Retention Campaign ROI
4. Exports priority customer retention list (CSV) & 3 executive SVG visualisations
"""

import csv
import json
import os
import sqlite3
from typing import Dict, List, Tuple
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.path.join(PROJECT_ROOT, "data", "saas_customers.db")
SQL_PATH = os.path.join(PROJECT_ROOT, "sql", "business_analysis.sql")
OUT_DIR = os.path.join(PROJECT_ROOT, "outputs")
SQL_OUT_DIR = os.path.join(OUT_DIR, "sql_results")


# ---------------------------------------------------------------------------
# 1. SQL Execution Layer
# ---------------------------------------------------------------------------
def run_sql_queries() -> Dict[str, List[Dict]]:
    os.makedirs(SQL_OUT_DIR, exist_ok=True)
    with open(SQL_PATH, "r", encoding="utf-8") as f:
        raw_sql = f.read()

    statements = [s.strip() for s in raw_sql.split(";") if s.strip()]
    query_names = [
        "01_executive_kpi",
        "02_country_breakdown",
        "03_plan_contract_matrix",
        "04_support_payment_friction",
        "05_early_warning_watchlist",
        "06_tenure_cohorts",
    ]

    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    results: Dict[str, List[Dict]] = {}

    for name, stmt in zip(query_names, statements):
        cur = conn.execute(stmt)
        rows = [dict(r) for r in cur.fetchall()]
        results[name] = rows
        csv_file = os.path.join(SQL_OUT_DIR, f"{name}.csv")
        if rows:
            with open(csv_file, "w", newline="", encoding="utf-8") as out_f:
                writer = csv.DictWriter(out_f, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)

    conn.close()
    return results


# ---------------------------------------------------------------------------
# 2. Data Loading & Feature Engineering
# ---------------------------------------------------------------------------
def load_ml_dataset():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    rows = [dict(r) for r in conn.execute("SELECT * FROM saas_customers").fetchall()]
    conn.close()

    feature_names = [
        "Monthly Contract",
        "Starter Plan",
        "Enterprise Plan",
        "Tenure (Months)",
        "Monthly Fee (EUR)",
        "Weekly Logins",
        "30d Login Change (%)",
        "Support Tickets (90d)",
        "Payment Failures (12m)",
        "NPS Score",
        "Onboarding Incomplete",
        "UK Market",
        "Germany Market",
        "Netherlands Market",
        "Luxembourg Market",
    ]

    X = np.zeros((len(rows), len(feature_names)), dtype=np.float64)
    y = np.zeros(len(rows), dtype=np.int32)

    for i, r in enumerate(rows):
        X[i] = [
            1.0 if r["contract_type"] == "Monthly" else 0.0,
            1.0 if r["plan_tier"] == "Starter" else 0.0,
            1.0 if r["plan_tier"] == "Enterprise" else 0.0,
            float(r["tenure_months"]),
            float(r["monthly_fee_eur"]),
            float(r["weekly_logins"]),
            float(r["login_change_30d_pct"]),
            float(r["support_tickets_90d"]),
            float(r["payment_failures_12m"]),
            float(r["nps_score"]),
            1.0 if r["onboarding_completed"] == 0 else 0.0,
            1.0 if r["country"] == "United Kingdom" else 0.0,
            1.0 if r["country"] == "Germany" else 0.0,
            1.0 if r["country"] == "Netherlands" else 0.0,
            1.0 if r["country"] == "Luxembourg" else 0.0,
        ]
        y[i] = int(r["churned"])

    return rows, X, y, feature_names


def stratified_split(X: np.ndarray, y: np.ndarray, test_size: float = 0.2, seed: int = 42):
    rng = np.random.default_rng(seed)
    idx_0 = np.where(y == 0)[0]
    idx_1 = np.where(y == 1)[0]
    rng.shuffle(idx_0)
    rng.shuffle(idx_1)

    n0_test = int(len(idx_0) * test_size)
    n1_test = int(len(idx_1) * test_size)

    test_idx = np.concatenate([idx_0[:n0_test], idx_1[:n1_test]])
    train_idx = np.concatenate([idx_0[n0_test:], idx_1[n1_test:]])
    rng.shuffle(test_idx)
    rng.shuffle(train_idx)
    return train_idx, test_idx


# ---------------------------------------------------------------------------
# 3. Models: L2 Logistic Regression & Gradient Boosted Decision Trees
# ---------------------------------------------------------------------------
def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35.0, 35.0)))


class L2LogisticRegression:
    def __init__(self, lr: float = 0.25, reg: float = 1e-3, n_iter: int = 1200):
        self.lr = lr
        self.reg = reg
        self.n_iter = n_iter
        self.mean_ = None
        self.std_ = None
        self.w_ = None
        self.b_ = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray):
        self.mean_ = X.mean(axis=0)
        self.std_ = np.where(X.std(axis=0) > 1e-8, X.std(axis=0), 1.0)
        Xs = (X - self.mean_) / self.std_

        n, d = Xs.shape
        self.w_ = np.zeros(d, dtype=np.float64)
        self.b_ = float(np.log((y.mean() + 1e-6) / (1.0 - y.mean() + 1e-6)))

        for _ in range(self.n_iter):
            preds = sigmoid(Xs @ self.w_ + self.b_)
            err = preds - y
            grad_w = (Xs.T @ err) / n + self.reg * self.w_
            grad_b = float(err.mean())
            self.w_ -= self.lr * grad_w
            self.b_ -= self.lr * grad_b
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        Xs = (X - self.mean_) / self.std_
        return sigmoid(Xs @ self.w_ + self.b_)


class Depth2Tree:
    """Fast depth-2 regression tree for gradient boosting residuals."""

    def __init__(self, min_leaf: int = 40):
        self.min_leaf = min_leaf
        self.root = None
        self.feature_gains: Dict[int, float] = {}

    def _best_split(self, X: np.ndarray, r: np.ndarray, h: np.ndarray, idx: np.ndarray, reg_lambda: float = 5.0):
        best_gain = 0.0
        best_feat = -1
        best_thresh = 0.0

        G_total = float(r[idx].sum())
        H_total = float(h[idx].sum())
        parent_score = (G_total * G_total) / (H_total + reg_lambda)

        n_feats = X.shape[1]
        for j in range(n_feats):
            vals = X[idx, j]
            uniq = np.unique(vals)
            if len(uniq) <= 1:
                continue
            if len(uniq) > 16:
                thresholds = np.quantile(vals, np.linspace(0.1, 0.9, 12))
                thresholds = np.unique(thresholds)
            else:
                thresholds = (uniq[:-1] + uniq[1:]) / 2.0

            for th in thresholds:
                left_mask = vals <= th
                n_left = int(left_mask.sum())
                n_right = len(idx) - n_left
                if n_left < self.min_leaf or n_right < self.min_leaf:
                    continue
                G_l = float(r[idx[left_mask]].sum())
                H_l = float(h[idx[left_mask]].sum())
                G_r = G_total - G_l
                H_r = H_total - H_l
                gain = (G_l * G_l) / (H_l + reg_lambda) + (G_r * G_r) / (H_r + reg_lambda) - parent_score
                if gain > best_gain:
                    best_gain = gain
                    best_feat = j
                    best_thresh = float(th)

        return best_feat, best_thresh, best_gain

    def _build(self, X: np.ndarray, r: np.ndarray, h: np.ndarray, idx: np.ndarray, depth: int, reg_lambda: float = 5.0):
        leaf_val = float(r[idx].sum() / (h[idx].sum() + reg_lambda))
        if depth == 0 or len(idx) < 2 * self.min_leaf:
            return {"leaf": True, "val": leaf_val}

        feat, thresh, gain = self._best_split(X, r, h, idx, reg_lambda)
        if feat == -1 or gain <= 1e-4:
            return {"leaf": True, "val": leaf_val}

        self.feature_gains[feat] = self.feature_gains.get(feat, 0.0) + gain
        left_mask = X[idx, feat] <= thresh
        return {
            "leaf": False,
            "feat": feat,
            "thresh": thresh,
            "left": self._build(X, r, h, idx[left_mask], depth - 1, reg_lambda),
            "right": self._build(X, r, h, idx[~left_mask], depth - 1, reg_lambda),
        }

    def fit(self, X: np.ndarray, r: np.ndarray, h: np.ndarray, depth: int = 2):
        idx = np.arange(len(X))
        self.root = self._build(X, r, h, idx, depth)
        return self

    def _predict_node(self, node: dict, X: np.ndarray, mask: np.ndarray, out: np.ndarray):
        if node["leaf"]:
            out[mask] = node["val"]
            return
        go_left = mask & (X[:, node["feat"]] <= node["thresh"])
        go_right = mask & (X[:, node["feat"]] > node["thresh"])
        if go_left.any():
            self._predict_node(node["left"], X, go_left, out)
        if go_right.any():
            self._predict_node(node["right"], X, go_right, out)

    def predict(self, X: np.ndarray) -> np.ndarray:
        out = np.zeros(len(X), dtype=np.float64)
        self._predict_node(self.root, X, np.ones(len(X), dtype=bool), out)
        return out


class GradientBoostedClassifier:
    """XGBoost-style second-order Gradient Boosted Decision Trees for binary churn."""

    def __init__(self, n_estimators: int = 70, lr: float = 0.12, max_depth: int = 2):
        self.n_estimators = n_estimators
        self.lr = lr
        self.max_depth = max_depth
        self.init_logit_ = 0.0
        self.trees_: List[Depth2Tree] = []
        self.feature_importances_ = None

    def fit(self, X: np.ndarray, y: np.ndarray):
        p0 = float(np.clip(y.mean(), 1e-5, 1.0 - 1e-5))
        self.init_logit_ = float(np.log(p0 / (1.0 - p0)))
        F = np.full(len(y), self.init_logit_, dtype=np.float64)
        gains = np.zeros(X.shape[1], dtype=np.float64)

        for _ in range(self.n_estimators):
            p = sigmoid(F)
            # Negative gradient (residual) & Hessian for binary log-loss
            r = y - p
            h = np.maximum(p * (1.0 - p), 1e-4)
            tree = Depth2Tree(min_leaf=45).fit(X, r, h, depth=self.max_depth)
            F += self.lr * tree.predict(X)
            self.trees_.append(tree)
            for feat_idx, g in tree.feature_gains.items():
                gains[feat_idx] += g

        total_gain = gains.sum()
        self.feature_importances_ = gains / total_gain if total_gain > 0 else gains
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        F = np.full(len(X), self.init_logit_, dtype=np.float64)
        for tree in self.trees_:
            F += self.lr * tree.predict(X)
        return sigmoid(F)


# ---------------------------------------------------------------------------
# 4. Evaluation Metrics
# ---------------------------------------------------------------------------
def compute_roc_curve(y_true: np.ndarray, y_prob: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    order = np.argsort(-y_prob)
    y_sorted = y_true[order]
    pos = float((y_true == 1).sum())
    neg = float((y_true == 0).sum())

    tps = np.cumsum(y_sorted == 1)
    fps = np.cumsum(y_sorted == 0)
    tpr = np.concatenate([[0.0], tps / pos])
    fpr = np.concatenate([[0.0], fps / neg])
    auc = float(np.trapezoid(tpr, fpr)) if hasattr(np, "trapezoid") else float(np.trapz(tpr, fpr))
    return fpr, tpr, auc


def evaluate_predictions(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict:
    y_pred = (y_prob >= threshold).astype(int)
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())

    acc = (tp + tn) / len(y_true)
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    fpr, tpr, auc = compute_roc_curve(y_true, y_prob)

    # Top-decile lift: how concentrated are true churners in top 10% highest risk?
    top_n = max(1, int(0.10 * len(y_true)))
    top_idx = np.argsort(-y_prob)[:top_n]
    top_decile_churn_rate = float(y_true[top_idx].mean())
    base_rate = float(y_true.mean())
    top_decile_lift = top_decile_churn_rate / base_rate if base_rate > 0 else 0.0
    top_decile_capture = float(y_true[top_idx].sum() / y_true.sum())

    return {
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1_score": round(f1, 4),
        "roc_auc": round(auc, 4),
        "top_decile_churn_rate_pct": round(top_decile_churn_rate * 100, 1),
        "top_decile_lift": round(top_decile_lift, 2),
        "top_decile_capture_pct": round(top_decile_capture * 100, 1),
        "confusion_matrix": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "fpr": fpr,
        "tpr": tpr,
    }


# ---------------------------------------------------------------------------
# 5. Executive SVG Chart Generators (Consulting Quality)
# ---------------------------------------------------------------------------
def build_chart_01_segment_churn(plan_contract_rows: List[Dict], out_path: str):
    """Grouped bar chart: Churn Rate (%) by Plan Tier & Contract Type."""
    plans = ["Starter", "Growth", "Enterprise"]
    lookup = {(r["plan_tier"], r["contract_type"]): r for r in plan_contract_rows}

    W, H = 900, 460
    pad_l, pad_r, pad_t, pad_b = 80, 45, 95, 75
    plot_w = W - pad_l - pad_r
    plot_h = H - pad_t - pad_b
    max_y = 45.0

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<style>text { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Arial, sans-serif; }</style>',
        # Title & Subtitle
        '<text x="45" y="36" font-size="19.5" font-weight="700" fill="#1b365d">Monthly Contracts Drive 4x–8x Higher Churn Across All Tiers</text>',
        '<text x="45" y="57" font-size="12.5" fill="#64748b">European B2B SaaS Base (n = 12,000) | Churn Rate (%) &amp; Lost ARR (EUR)</text>',
        # Legend cleanly on subtitle row right side
        '<rect x="615" y="46" width="14" height="14" rx="2" fill="#e05a47"/>',
        '<text x="635" y="57" font-size="12" font-weight="600" fill="#334155">Monthly Contract</text>',
        '<rect x="752" y="46" width="14" height="14" rx="2" fill="#1b365d"/>',
        '<text x="772" y="57" font-size="12" font-weight="600" fill="#334155">Annual Contract</text>',
    ]

    # Gridlines
    for yv in [0, 10, 20, 30, 40]:
        yp = pad_t + plot_h - (yv / max_y) * plot_h
        svg.append(f'<line x1="{pad_l}" y1="{yp:.1f}" x2="{W - pad_r}" y2="{yp:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        svg.append(f'<text x="{pad_l - 12}" y="{yp + 4:.1f}" text-anchor="end" font-size="11.5" fill="#64748b">{yv}%</text>')

    group_w = plot_w / len(plans)
    bar_w = 78
    gap = 18

    for idx, plan in enumerate(plans):
        cx = pad_l + idx * group_w + group_w / 2.0
        m_row = lookup[(plan, "Monthly")]
        a_row = lookup[(plan, "Annual")]

        for b_idx, (row, color) in enumerate([(m_row, "#e05a47"), (a_row, "#1b365d")]):
            val = float(row["churn_rate_pct"])
            lost_k = float(row["lost_arr_eur"]) / 1000.0
            bh = (val / max_y) * plot_h
            bx = cx - bar_w - gap / 2.0 if b_idx == 0 else cx + gap / 2.0
            by = pad_t + plot_h - bh
            svg.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w}" height="{bh:.1f}" rx="4" fill="{color}"/>')
            svg.append(f'<text x="{bx + bar_w/2:.1f}" y="{by - 18:.1f}" text-anchor="middle" font-size="13.5" font-weight="700" fill="{color}">{val:.1f}%</text>')
            svg.append(f'<text x="{bx + bar_w/2:.1f}" y="{by - 4:.1f}" text-anchor="middle" font-size="10.5" fill="#64748b">€{lost_k:,.0f}k ARR lost</text>')

        svg.append(f'<text x="{cx:.1f}" y="{H - 42}" text-anchor="middle" font-size="14" font-weight="700" fill="#0f172a">{plan} Plan</text>')

    # X axis baseline
    y0 = pad_t + plot_h
    svg.append(f'<line x1="{pad_l}" y1="{y0}" x2="{W - pad_r}" y2="{y0}" stroke="#94a3b8" stroke-width="1.5"/>')
    svg.append(f'<text x="45" y="{H - 14}" font-size="11" fill="#64748b">Source: SQLite Business Analysis (sql/business_analysis.sql — Query 3) | Author: Efe Altindag</text>')
    svg.append("</svg>")

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(svg))


def build_chart_02_country_market(country_rows: List[Dict], out_path: str):
    """Horizontal bar comparison: Active MRR & Churn Rate across 5 European markets."""
    rows = sorted(country_rows, key=lambda r: float(r["active_mrr_eur"]), reverse=True)

    W, H = 900, 440
    pad_l, pad_r, pad_t, pad_b = 155, 190, 92, 55
    plot_w = W - pad_l - pad_r
    plot_h = H - pad_t - pad_b
    max_mrr = max(float(r["active_mrr_eur"]) for r in rows) * 1.15

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<style>text { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Arial, sans-serif; }</style>',
        '<text x="45" y="38" font-size="20" font-weight="700" fill="#1b365d">European Market Performance: Active MRR vs. Churn Exposure</text>',
        '<text x="45" y="60" font-size="12.5" fill="#64748b">Active Monthly Recurring Revenue (EUR) alongside Annualised Lost ARR &amp; Churn Rate by Country</text>',
    ]

    row_h = plot_h / len(rows)
    bar_h = 34

    for idx, r in enumerate(rows):
        y_center = pad_t + idx * row_h + row_h / 2.0
        by = y_center - bar_h / 2.0
        mrr = float(r["active_mrr_eur"])
        churn = float(r["churn_rate_pct"])
        lost_k = float(r["lost_arr_eur"]) / 1000.0
        bw = (mrr / max_mrr) * plot_w

        # Color highlight: relative to 22.0% European portfolio average
        bar_color = "#2b6cb0" if churn < 22.0 else "#1b365d"
        badge_bg = "#fee2e2" if churn >= 22.0 else "#dcfce7"
        badge_fg = "#b91c1c" if churn >= 22.0 else "#166534"

        svg.append(f'<text x="{pad_l - 14}" y="{y_center + 5:.1f}" text-anchor="end" font-size="13.5" font-weight="700" fill="#0f172a">{r["country"]}</text>')
        svg.append(f'<rect x="{pad_l}" y="{by:.1f}" width="{bw:.1f}" height="{bar_h}" rx="4" fill="{bar_color}"/>')
        svg.append(f'<text x="{pad_l + bw + 10:.1f}" y="{y_center - 2:.1f}" font-size="12.5" font-weight="700" fill="#0f172a">€{mrr/1000:,.1f}k / mo</text>')
        svg.append(f'<text x="{pad_l + bw + 10:.1f}" y="{y_center + 13:.1f}" font-size="10.5" fill="#64748b">Lost ARR: €{lost_k:,.0f}k</text>')

        # Right-side Churn Rate pill badge
        pill_x = W - 125
        svg.append(f'<rect x="{pill_x}" y="{y_center - 13:.1f}" width="92" height="26" rx="13" fill="{badge_bg}"/>')
        svg.append(f'<text x="{pill_x + 46}" y="{y_center + 4.5:.1f}" text-anchor="middle" font-size="12" font-weight="700" fill="{badge_fg}">{churn:.1f}% churn</text>')

    svg.append(f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t + plot_h}" stroke="#94a3b8" stroke-width="1.5"/>')
    svg.append(f'<text x="45" y="{H - 16}" font-size="11" fill="#64748b">Source: SQLite Market Query (sql/business_analysis.sql — Query 2) | Green &lt; 22.0% avg churn, Red ≥ 22.0% avg churn</text>')
    svg.append("</svg>")

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(svg))


def build_chart_03_ml_drivers_roc(
    feature_names: List[str],
    gbdt_importances: np.ndarray,
    lr_eval: dict,
    gbdt_eval: dict,
    out_path: str,
):
    """Dual-panel ML Executive Chart: Left = Top Churn Drivers, Right = ROC Curve Comparison."""
    W, H = 960, 460
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<style>text { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Arial, sans-serif; }</style>',
        '<text x="40" y="36" font-size="19.5" font-weight="700" fill="#1b365d">Machine Learning Churn Model: Top Predictors &amp; ROC-AUC Performance</text>',
        f'<text x="40" y="58" font-size="12.5" fill="#64748b">Held-out Test Set (n = 2,400 accounts) | Best ROC-AUC: {max(lr_eval["roc_auc"], gbdt_eval["roc_auc"]):.3f} | Top-10% Risk Decile Lift: {max(lr_eval["top_decile_lift"], gbdt_eval["top_decile_lift"]):.2f}x</text>',
    ]

    # --- LEFT PANEL: Top 8 Feature Importances ---
    top_idx = np.argsort(-gbdt_importances)[:8]
    left_x, top_y, panel_w, panel_h = 185, 100, 290, 290
    max_imp = float(gbdt_importances[top_idx[0]]) * 1.15

    svg.append('<text x="40" y="88" font-size="13.5" font-weight="700" fill="#0f172a">A. Top 8 Churn Drivers (GBDT Gain Share)</text>')
    row_h = panel_h / len(top_idx)
    bar_h = 22

    for rank, fi in enumerate(top_idx):
        yc = top_y + rank * row_h + row_h / 2.0
        imp_pct = float(gbdt_importances[fi]) * 100.0
        bw = (float(gbdt_importances[fi]) / max_imp) * panel_w
        color = "#e05a47" if rank < 3 else "#1b365d"
        svg.append(f'<text x="{left_x - 10}" y="{yc + 4:.1f}" text-anchor="end" font-size="11.5" font-weight="600" fill="#334155">{feature_names[fi]}</text>')
        svg.append(f'<rect x="{left_x}" y="{yc - bar_h/2:.1f}" width="{bw:.1f}" height="{bar_h}" rx="3" fill="{color}"/>')
        svg.append(f'<text x="{left_x + bw + 6:.1f}" y="{yc + 4:.1f}" font-size="11.5" font-weight="700" fill="{color}">{imp_pct:.1f}%</text>')

    svg.append(f'<line x1="{left_x}" y1="{top_y}" x2="{left_x}" y2="{top_y + panel_h}" stroke="#94a3b8" stroke-width="1.2"/>')

    # --- RIGHT PANEL: ROC Curve ---
    rx, ry, rw, rh = 585, 105, 325, 285
    svg.append('<text x="560" y="88" font-size="13.5" font-weight="700" fill="#0f172a">B. Model ROC Curve Comparison</text>')

    # Grid & Axes
    for tick in [0.0, 0.25, 0.5, 0.75, 1.0]:
        gx = rx + tick * rw
        gy = ry + (1.0 - tick) * rh
        svg.append(f'<line x1="{rx}" y1="{gy:.1f}" x2="{rx + rw}" y2="{gy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        svg.append(f'<line x1="{gx:.1f}" y1="{ry}" x2="{gx:.1f}" y2="{ry + rh}" stroke="#e2e8f0" stroke-width="1"/>')
        svg.append(f'<text x="{rx - 8}" y="{gy + 4:.1f}" text-anchor="end" font-size="10.5" fill="#64748b">{tick:.2f}</text>')
        svg.append(f'<text x="{gx:.1f}" y="{ry + rh + 16}" text-anchor="middle" font-size="10.5" fill="#64748b">{tick:.2f}</text>')

    # Diagonal baseline
    svg.append(f'<line x1="{rx}" y1="{ry + rh}" x2="{rx + rw}" y2="{ry}" stroke="#94a3b8" stroke-width="1.2" stroke-dasharray="5,5"/>')

    def roc_polyline(fpr: np.ndarray, tpr: np.ndarray) -> str:
        # Downsample cleanly to ~120 points for crisp SVG
        idxs = np.linspace(0, len(fpr) - 1, min(140, len(fpr))).astype(int)
        pts = [f"{rx + fpr[i] * rw:.1f},{ry + (1.0 - tpr[i]) * rh:.1f}" for i in idxs]
        return " ".join(pts)

    svg.append(f'<polyline fill="none" stroke="#2b6cb0" stroke-width="2.4" points="{roc_polyline(lr_eval["fpr"], lr_eval["tpr"])}"/>')
    svg.append(f'<polyline fill="none" stroke="#e05a47" stroke-width="2.8" points="{roc_polyline(gbdt_eval["fpr"], gbdt_eval["tpr"])}"/>')

    # Legend box inside bottom-right of ROC
    lx, ly = rx + 112, ry + rh - 76
    svg.append(f'<rect x="{lx}" y="{ly}" width="204" height="66" rx="6" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>')
    svg.append(f'<line x1="{lx+12}" y1="{ly+20}" x2="{lx+32}" y2="{ly+20}" stroke="#e05a47" stroke-width="3"/>')
    svg.append(f'<text x="{lx+38}" y="{ly+24}" font-size="11" font-weight="700" fill="#0f172a">GBDT (AUC = {gbdt_eval["roc_auc"]:.3f})</text>')
    svg.append(f'<line x1="{lx+12}" y1="{ly+40}" x2="{lx+32}" y2="{ly+40}" stroke="#2b6cb0" stroke-width="2.4"/>')
    svg.append(f'<text x="{lx+38}" y="{ly+44}" font-size="11" font-weight="600" fill="#334155">Logistic Reg (AUC = {lr_eval["roc_auc"]:.3f})</text>')
    svg.append(f'<text x="{lx+12}" y="{ly+59}" font-size="10" fill="#64748b">Top 10% risk captures {gbdt_eval["top_decile_capture_pct"]:.1f}% of churn</text>')

    svg.append(f'<text x="{rx + rw/2:.1f}" y="{ry + rh + 34}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#334155">False Positive Rate</text>')
    svg.append(f'<text x="{rx - 40}" y="{ry + rh/2:.1f}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#334155" transform="rotate(-90 {rx - 40} {ry + rh/2:.1f})">True Positive Rate</text>')
    svg.append(f'<text x="40" y="{H - 14}" font-size="11" fill="#64748b">Model: Custom NumPy L2 Logistic Regression vs. Depth-2 Gradient Boosted Trees | Author: Efe Altindag</text>')
    svg.append("</svg>")

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(svg))


# ---------------------------------------------------------------------------
# 6. Actionable Priority Retention List & ROI Sizing
# ---------------------------------------------------------------------------
def build_retention_plan(rows: List[Dict], all_probs: np.ndarray) -> dict:
    active_scored = []
    for r, prob in zip(rows, all_probs):
        if int(r["churned"]) == 0:
            annual_val = float(r["monthly_fee_eur"]) * 12.0
            expected_risk_eur = annual_val * float(prob)
            # Determine concrete recommended action for Customer Success team
            if int(r["payment_failures_12m"]) >= 1:
                action = "Automated Billing Recovery + CS Check-in"
            elif int(r["support_tickets_90d"]) >= 3:
                action = "Priority Senior Support Escalation"
            elif r["contract_type"] == "Monthly" and float(r["login_change_30d_pct"]) <= -15:
                action = "Annual Contract Migration Incentive (15% Off)"
            else:
                action = "Executive Value Review & Onboarding Refresh"

            active_scored.append(
                {
                    "customer_id": r["customer_id"],
                    "country": r["country"],
                    "plan_tier": r["plan_tier"],
                    "contract_type": r["contract_type"],
                    "monthly_fee_eur": round(float(r["monthly_fee_eur"]), 2),
                    "annual_value_eur": round(annual_val, 2),
                    "churn_probability_pct": round(float(prob) * 100.0, 1),
                    "expected_arr_at_risk_eur": round(expected_risk_eur, 2),
                    "support_tickets_90d": r["support_tickets_90d"],
                    "payment_failures_12m": r["payment_failures_12m"],
                    "login_change_30d_pct": r["login_change_30d_pct"],
                    "recommended_action": action,
                }
            )

    active_scored.sort(key=lambda x: x["expected_arr_at_risk_eur"], reverse=True)
    top_100 = active_scored[:100]
    high_risk_all = [a for a in active_scored if a["churn_probability_pct"] >= 35.0]

    priority_csv = os.path.join(OUT_DIR, "priority_retention_list.csv")
    with open(priority_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(top_100[0].keys()))
        writer.writeheader()
        writer.writerows(top_100)

    total_expected_arr_risk = sum(a["expected_arr_at_risk_eur"] for a in high_risk_all)
    top_100_expected_risk = sum(a["expected_arr_at_risk_eur"] for a in top_100)
    # Compare Unsegmented Blanket Outreach vs. Value-Weighted Segmented Strategy
    # Strategy A (Naive): EUR 150 high-touch outreach on all high-risk accounts
    blanket_saved_arr = total_expected_arr_risk * 0.25
    blanket_cost = len(high_risk_all) * 150.0
    blanket_roi_pct = ((blanket_saved_arr - blanket_cost) / blanket_cost * 100.0) if blanket_cost > 0 else 0.0

    # Strategy B (Recommended): EUR 150 high-touch CS on Top 100 High-ARR accounts
    # + EUR 12 automated digital campaign on remaining high-risk accounts (15% save rate)
    top100_saved_arr = top_100_expected_risk * 0.25
    top100_cost = 100 * 150.0
    top100_net = top100_saved_arr - top100_cost
    top100_roi_pct = (top100_net / top100_cost * 100.0) if top100_cost > 0 else 0.0

    remaining_risk_arr = max(0.0, total_expected_arr_risk - top_100_expected_risk)
    remaining_count = max(0, len(high_risk_all) - 100)
    auto_saved_arr = remaining_risk_arr * 0.15
    auto_cost = remaining_count * 12.0

    total_segmented_saved = top100_saved_arr + auto_saved_arr
    total_segmented_cost = top100_cost + auto_cost
    total_segmented_net = total_segmented_saved - total_segmented_cost
    total_segmented_roi_pct = (total_segmented_net / total_segmented_cost * 100.0) if total_segmented_cost > 0 else 0.0

    return {
        "active_customers_scored": len(active_scored),
        "high_risk_accounts_ge_35pct": len(high_risk_all),
        "high_risk_expected_arr_eur": round(total_expected_arr_risk, 2),
        "top_100_expected_arr_risk_eur": round(top_100_expected_risk, 2),
        "naive_blanket_roi_pct": round(blanket_roi_pct, 1),
        "top_100_high_touch_saved_eur": round(top100_saved_arr, 2),
        "top_100_high_touch_cost_eur": round(top100_cost, 2),
        "top_100_high_touch_roi_pct": round(top100_roi_pct, 1),
        "segmented_total_saved_arr_eur": round(total_segmented_saved, 2),
        "segmented_total_cost_eur": round(total_segmented_cost, 2),
        "segmented_net_benefit_eur": round(total_segmented_net, 2),
        "segmented_total_roi_pct": round(total_segmented_roi_pct, 1),
    }


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    sql_results = run_sql_queries()
    rows, X, y, feature_names = load_ml_dataset()
    train_idx, test_idx = stratified_split(X, y, test_size=0.2, seed=42)

    X_train, y_train = X[train_idx], y[train_idx]
    X_test, y_test = X[test_idx], y[test_idx]

    lr_model = L2LogisticRegression(lr=0.25, reg=1e-3, n_iter=1400).fit(X_train, y_train)
    gbdt_model = GradientBoostedClassifier(n_estimators=75, lr=0.12, max_depth=2).fit(X_train, y_train)

    lr_probs_test = lr_model.predict_proba(X_test)
    gbdt_probs_test = gbdt_model.predict_proba(X_test)

    lr_eval = evaluate_predictions(y_test, lr_probs_test, threshold=0.45)
    gbdt_eval = evaluate_predictions(y_test, gbdt_probs_test, threshold=0.45)

    # Pick the higher-AUC model for production risk scoring
    best_model = gbdt_model if gbdt_eval["roc_auc"] >= lr_eval["roc_auc"] else lr_model
    best_model_name = "Gradient Boosted Decision Trees" if best_model is gbdt_model else "L2 Logistic Regression"
    all_probs = best_model.predict_proba(X)

    retention_summary = build_retention_plan(rows, all_probs)

    # Generate 3 Executive SVG Charts
    build_chart_01_segment_churn(
        sql_results["03_plan_contract_matrix"],
        os.path.join(OUT_DIR, "01_churn_by_contract_and_tier.svg"),
    )
    build_chart_02_country_market(
        sql_results["02_country_breakdown"],
        os.path.join(OUT_DIR, "02_country_mrr_churn.svg"),
    )
    build_chart_03_ml_drivers_roc(
        feature_names,
        gbdt_model.feature_importances_,
        lr_eval,
        gbdt_eval,
        os.path.join(OUT_DIR, "03_ml_drivers_and_roc.svg"),
    )

    # Strip numpy arrays before JSON dump
    def clean_eval(d: dict) -> dict:
        return {k: v for k, v in d.items() if k not in ("fpr", "tpr")}

    top_drivers = [
        {"feature": feature_names[i], "importance_pct": round(float(gbdt_model.feature_importances_[i]) * 100, 1)}
        for i in np.argsort(-gbdt_model.feature_importances_)[:6]
    ]

    summary = {
        "executive_kpi": sql_results["01_executive_kpi"][0],
        "country_breakdown": sql_results["02_country_breakdown"],
        "plan_contract_matrix": sql_results["03_plan_contract_matrix"],
        "models": {
            "logistic_regression": clean_eval(lr_eval),
            "gradient_boosted_trees": clean_eval(gbdt_eval),
            "selected_production_model": best_model_name,
        },
        "top_churn_drivers": top_drivers,
        "retention_roi": retention_summary,
    }

    with open(os.path.join(OUT_DIR, "summary_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("=== EXECUTIVE KPI ===")
    print(json.dumps(summary["executive_kpi"], indent=2))
    print("\n=== MODEL COMPARISON (TEST SET n=2,400) ===")
    print("Logistic Regression:", clean_eval(lr_eval))
    print("GBDT:               ", clean_eval(gbdt_eval))
    print("\n=== TOP CHURN DRIVERS ===")
    for d in top_drivers:
        print(f"  - {d['feature']}: {d['importance_pct']}%")
    print("\n=== RETENTION ROI ===")
    print(json.dumps(retention_summary, indent=2))


if __name__ == "__main__":
    main()
