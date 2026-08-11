# RetailPulse: Sales Performance, Customer Segmentation & Churn Analytics

An end-to-end data analytics project on a simulated e-commerce marketplace (2023–2024), covering SQL analysis, exploratory data analysis, RFM customer segmentation, cohort retention analysis, and a churn prediction model — built to demonstrate the full Data Analyst workflow from raw data to business recommendation.

**[View the interactive dashboard →](dashboard.html)**

---

## Project Overview

| | |
|---|---|
| **Dataset** | 3,000 customers · 220 products · 25,092 order line items · 13,306 orders |
| **Time period** | Jan 2023 – Dec 2024 |
| **Total revenue analyzed** | ₹19.75 Crore |
| **Tools** | Python (Pandas, NumPy, scikit-learn, Matplotlib, Seaborn), SQL (SQLite), RFM modeling, Random Forest |

> **Note on the data:** The dataset is synthetically generated (see `scripts/01_generate_data.py`) to simulate realistic e-commerce behavior — seasonality, customer personas (loyal/occasional/one-time buyers), repeat purchase patterns, and churn signal — so the analysis surfaces genuine, non-trivial insights rather than random noise. This was a deliberate choice to build a complete, reproducible portfolio piece without relying on a pre-cleaned public dataset.

---

## Project Structure

```
retail-analytics/
├── data/                          # Generated datasets + analysis outputs
│   ├── customers.csv
│   ├── products.csv
│   ├── orders.csv
│   ├── rfm_segments.csv
│   ├── cohort_retention.csv
│   └── churn_feature_importance.csv
├── sql/
│   └── analysis_queries.sql       # Standalone SQL queries
├── scripts/
│   ├── 01_generate_data.py        # Synthetic data generation
│   ├── 02_sql_analysis.py         # SQL layer (SQLite)
│   ├── 03_eda_segmentation.py     # EDA, RFM segmentation, cohort analysis
│   └── 04_churn_model.py          # Churn prediction (Random Forest)
├── charts/                        # All generated visualizations
├── dashboard.html                 # Interactive single-file dashboard
└── README.md
```

---

## Methodology

**1. SQL Analysis** — Loaded raw data into SQLite and wrote analytical queries covering monthly revenue trends, category performance, customer lifetime value ranking, repeat purchase rate, and regional/channel breakdowns using CTEs, window-style aggregations, and joins.

**2. Data Cleaning & EDA** — Validated for nulls and invalid values in Pandas, merged order/product/customer tables, and explored revenue trends, order value distribution, and category mix.

**3. RFM Segmentation** — Scored every customer on Recency, Frequency, and Monetary value (quartile-based), then mapped scores into six actionable business segments: Champions, Loyal Customers, At Risk, Cannot Lose Them, Recent/New, and Lost/Hibernating.

**4. Cohort Retention Analysis** — Grouped customers by signup month and tracked what percentage of each cohort kept ordering over the following 6 months, to separate acquisition growth from actual retention health.

**5. Churn Prediction Model** — Defined churn as no purchase in 90+ days (among customers with sufficient tenure to fairly judge), then trained a Random Forest on RFM and behavioral features to identify which factors predict churn and to what degree.

---

## Key Insights & Business Recommendations

### 1. Revenue is dangerously concentrated in one category
Electronics drives **67% of total revenue** despite moderate order volume, purely on high average price points.
**Recommendation:** Diversify category-level marketing investment — Fashion and Home & Kitchen have high order volume but low revenue share, indicating room to grow basket size in those categories rather than relying on Electronics.

### 2. A small segment drives most of the business
**Champions are 30.2% of customers but generate 68.7% of revenue.** Meanwhile, "At Risk" and "Cannot Lose Them" segments (25.4% of customers, ~₹4.25 Cr in historical value) are high-value customers actively fading.
**Recommendation:** Launch a targeted win-back campaign for these two segments specifically — they've already proven willingness to spend, making them far cheaper to re-activate than acquiring new customers.

### 3. Retention decays fast after Month 1
Most cohorts drop from their Month-1 peak (30–65% retention) to a 20–30% steady state by Month 4. Recent cohorts (Aug–Sep 2024) retain meaningfully better, hinting at an acquisition or onboarding change worth investigating and scaling.
**Recommendation:** Investigate what changed in the Aug–Sep 2024 acquisition mix or onboarding flow, and replicate it.

### 4. Churn is driven by lifecycle signals, not demographics
The churn model (ROC-AUC 0.975) found **tenure, order frequency, and total revenue** are the dominant churn predictors — acquisition channel and region contribute almost nothing.
**Recommendation:** Build automated lifecycle triggers (e.g., a win-back offer after 60 days of inactivity, scaled by the customer's historical order frequency) instead of broad channel- or region-based campaigns.

---

## How to Run

```bash
pip install pandas numpy scikit-learn matplotlib seaborn

python scripts/01_generate_data.py       # generates data/*.csv
python scripts/02_sql_analysis.py        # builds retailpulse.db + query outputs
python scripts/03_eda_segmentation.py    # EDA, RFM, cohort analysis + charts
python scripts/04_churn_model.py         # churn model + feature importance
```

Then open `dashboard.html` in any browser.

---

*Built by Yash Johri as a portfolio project to demonstrate SQL, Python, statistical segmentation, and predictive analytics for a Data Analyst role.*
