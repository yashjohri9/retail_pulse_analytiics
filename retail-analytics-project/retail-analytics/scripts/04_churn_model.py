"""
RetailPulse - Churn Prediction Model

Defines churn as: no purchase in the 90 days before the analysis
snapshot date, among customers who signed up long enough ago to have
had a fair chance to return (>=90 days of tenure).

Trains a Random Forest on RFM + behavioral features and reports
feature importance - the goal isn't a leaderboard-topping model, it's
identifying WHICH signals predict churn so the business can act on them.
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix

sns.set_theme(style="whitegrid")
plt.rcParams["figure.dpi"] = 120

DATA_DIR = "/home/claude/retail-analytics/data"
CHART_DIR = "/home/claude/retail-analytics/charts"

orders = pd.read_csv(f"{DATA_DIR}/orders.csv", parse_dates=["order_date"])
customers = pd.read_csv(f"{DATA_DIR}/customers.csv", parse_dates=["signup_date"])
rfm = pd.read_csv(f"{DATA_DIR}/rfm_segments.csv")

snapshot_date = orders["order_date"].max() + pd.Timedelta(days=1)

# Only include customers with enough tenure to fairly judge churn
customers["tenure_days"] = (snapshot_date - customers["signup_date"]).dt.days
eligible = customers[customers["tenure_days"] >= 90].copy()

# Behavioral features per customer
order_level = orders.groupby(["order_id", "customer_id", "order_date"])["revenue"].sum().reset_index()
cust_stats = order_level.groupby("customer_id").agg(
    n_orders=("order_id", "nunique"),
    total_revenue=("revenue", "sum"),
    avg_order_value=("revenue", "mean"),
    first_order=("order_date", "min"),
    last_order=("order_date", "max"),
).reset_index()

df = eligible.merge(cust_stats, on="customer_id", how="left")
# Customers with zero orders: fill sensibly
df["n_orders"] = df["n_orders"].fillna(0)
df["total_revenue"] = df["total_revenue"].fillna(0)
df["avg_order_value"] = df["avg_order_value"].fillna(0)
df["days_since_last_order"] = (snapshot_date - df["last_order"]).dt.days
df["days_since_last_order"] = df["days_since_last_order"].fillna(df["tenure_days"])

# CHURN LABEL: no order in the last 90 days
df["churned"] = (df["days_since_last_order"] > 90).astype(int)

# One-hot encode categorical features
features_df = df[[
    "customer_id", "tenure_days", "n_orders", "total_revenue", "avg_order_value",
    "region", "acquisition_channel", "churned"
]].copy()
features_df = pd.get_dummies(features_df, columns=["region", "acquisition_channel"], drop_first=True)

X = features_df.drop(columns=["customer_id", "churned"])
y = features_df["churned"]

print(f"Total eligible customers: {len(df)}")
print(f"Churn rate: {y.mean() * 100:.1f}%")

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

model = RandomForestClassifier(n_estimators=300, max_depth=8, min_samples_leaf=5,
                                random_state=42, class_weight="balanced")
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]

report = classification_report(y_test, y_pred, output_dict=True)
auc = roc_auc_score(y_test, y_proba)

print("\n=== Model Performance ===")
print(classification_report(y_test, y_pred))
print(f"ROC-AUC: {auc:.3f}")

with open(f"{DATA_DIR}/churn_model_report.txt", "w") as f:
    f.write("RetailPulse Churn Model - Performance Report\n")
    f.write("=" * 50 + "\n\n")
    f.write(f"Eligible customers analyzed: {len(df)}\n")
    f.write(f"Observed churn rate: {y.mean()*100:.1f}%\n\n")
    f.write(classification_report(y_test, y_pred))
    f.write(f"\nROC-AUC: {auc:.3f}\n")

# Feature importance
importance = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)
importance.to_csv(f"{DATA_DIR}/churn_feature_importance.csv")

fig, ax = plt.subplots(figsize=(9, 6))
top_feat = importance.head(10)
ax.barh(top_feat.index[::-1], top_feat.values[::-1], color=sns.color_palette("rocket", 10)[::-1])
ax.set_title("Top 10 Predictors of Customer Churn", fontsize=13, fontweight="bold")
ax.set_xlabel("Feature Importance")
plt.tight_layout()
plt.savefig(f"{CHART_DIR}/06_churn_feature_importance.png")
plt.close()

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)
fig, ax = plt.subplots(figsize=(5.5, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
            xticklabels=["Retained", "Churned"], yticklabels=["Retained", "Churned"], ax=ax)
ax.set_title("Churn Model - Confusion Matrix", fontweight="bold")
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")
plt.tight_layout()
plt.savefig(f"{CHART_DIR}/07_confusion_matrix.png")
plt.close()

print(f"\nTop churn predictors:\n{importance.head(5).to_string()}")
print("\nModel artifacts saved.")
