"""
Customer Engagement & Product Utilization Analytics for Retention Strategy
European Bank customer dataset

Run locally:   streamlit run app.py
Needs customers_final.csv in the same folder as this file.
"""
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Customer Retention Analytics", layout="wide")

TIER_ORDER = ["Low", "Medium", "High"]
PROFILE_ORDER = ["Active engaged", "Active, low-product", "Inactive disengaged", "Inactive high-balance"]
REQUIRED_COLUMNS = ["CustomerId", "Geography", "Age", "Tenure", "Balance", "NumOfProducts", "HasCrCard",
                    "IsActiveMember", "EstimatedSalary", "Exited", "CreditScore", "Profile", "RSI", "Tier"]
BINARY_COLUMNS = ["HasCrCard", "IsActiveMember", "Exited"]


# ---------- data loading and validation ----------
@st.cache_data
def load_data():
    """Load the file, run validation checks, and return (clean data, check messages, critical failure?)."""
    raw = pd.read_csv(Path(__file__).parent / "customers_final.csv")
    checks, critical = [], False

    missing_cols = [c for c in REQUIRED_COLUMNS if c not in raw.columns]
    if missing_cols:
        return raw, [("error", "Missing required columns: " + ", ".join(missing_cols))], True

    df = raw.copy()
    n_missing = int(df[REQUIRED_COLUMNS].isna().any(axis=1).sum())
    if n_missing:
        checks.append(("warn", f"{n_missing} rows with missing values were removed."))
        df = df.dropna(subset=REQUIRED_COLUMNS)
    else:
        checks.append(("ok", "No missing values in the required columns."))

    n_dup = int(df["CustomerId"].duplicated().sum())
    if n_dup:
        checks.append(("warn", f"{n_dup} duplicate customer IDs were removed."))
        df = df.drop_duplicates(subset="CustomerId")
    else:
        checks.append(("ok", "Every CustomerId is unique."))

    for col in BINARY_COLUMNS:
        bad = int((~df[col].isin([0, 1])).sum())
        if bad:
            checks.append(("error", f"{col} has {bad} values other than 0 and 1."))
            critical = True
    if not critical:
        checks.append(("ok", "Binary fields (card, active member, churn) contain only 0 and 1."))

    bad_products = int((~df["NumOfProducts"].between(1, 4)).sum())
    checks.append(("warn", f"{bad_products} customers have a product count outside 1-4.") if bad_products
                  else ("ok", "Product counts are all between 1 and 4."))

    bad_profile = sorted(set(df["Profile"]) - set(PROFILE_ORDER))
    bad_tier = sorted(set(df["Tier"].astype(str)) - set(TIER_ORDER))
    if bad_profile or bad_tier:
        checks.append(("error", f"Unexpected categories found: {bad_profile + bad_tier}"))
        critical = True
    else:
        checks.append(("ok", "Engagement profiles and RSI tiers contain only the expected categories."))

    for col in ["Age", "CreditScore", "Balance"]:
        q1, q3 = df[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        n_out = int(((df[col] < q1 - 1.5 * iqr) | (df[col] > q3 + 1.5 * iqr)).sum())
        checks.append(("info", f"{col}: {n_out} statistical outliers (outside 1.5 x IQR). Kept in the analysis."))

    df["Status"] = df["IsActiveMember"].map({1: "Active", 0: "Inactive"})
    df["Outcome"] = df["Exited"].map({1: "Left the bank", 0: "Stayed"})
    return df, checks, critical


def churn_table(frame, col):
    """Customers and churn rate (%) for each value of `col`."""
    t = frame.groupby(col, observed=True)["Exited"].agg(Customers="count", ChurnRate="mean").reset_index()
    t["ChurnRate"] = (t["ChurnRate"] * 100).round(1)
    return t


df, checks, critical = load_data()
ICONS = {"ok": "OK", "warn": "Warning", "error": "Error", "info": "Info"}

with st.sidebar.expander("Data quality checks"):
    for level, message in checks:
        st.write(f"**{ICONS[level]}:** {message}")

if critical:
    st.error("The data failed a critical validation check, so the dashboard cannot be shown. "
             "See the data quality checks in the sidebar.")
    st.stop()

default_cutoff = float(df["Balance"].quantile(0.75))               # top quartile of all balances (about 127,644)

# ---------- sidebar filters ----------
st.sidebar.header("Filters")
status = st.sidebar.multiselect("Engagement status", ["Active", "Inactive"], default=["Active", "Inactive"])
prod_lo, prod_hi = st.sidebar.slider("Number of products", 1, 4, (1, 4))
min_balance = st.sidebar.slider("Minimum balance", 0, 251000, 0, step=5000)
sal_lo, sal_hi = st.sidebar.slider("Estimated salary range", 0, 200000, (0, 200000), step=1000)

f = df[df["Status"].isin(status)
       & df["NumOfProducts"].between(prod_lo, prod_hi)
       & (df["Balance"] >= min_balance)
       & df["EstimatedSalary"].between(sal_lo, sal_hi)]

st.title("Customer Engagement & Retention Analytics")
st.caption("European bank customers: engagement, product use, and retention strength")

with st.expander("How the profiles, KPIs, and scores are calculated"):
    st.markdown(f"""
**Engagement profiles** (each customer gets exactly one, checked in this order)
1. *Inactive high-balance:* inactive, with a balance of at least {default_cutoff:,.0f} (the top quartile of all customers).
2. *Inactive disengaged:* all other inactive customers.
3. *Active, low-product:* active with one product.
4. *Active engaged:* active with two or more products.

**KPIs**
- *Engagement Retention Ratio* = churn rate of inactive customers / churn rate of active customers.
- *Product Depth Index* = retention rate for a product count / overall retention rate (above 1 is better than average).
- *High-Balance Disengagement Rate* = share of high-balance customers who are inactive.
- *Credit Card Stickiness Score* = retention with a card minus retention without one, in percentage points.
- *Relationship Strength Index (RSI)* = see below.

**RSI (0-100)** = 40% activity + 40% product depth + 10% tenure + 10% credit card.
Each component is on a 0-1 scale before weighting (activity and card are 0 or 1, tenure is years / 10, and
product depth is the retention rate of customers with the same number of products), so no further normalisation is
needed. Product retention rates were learned from a random 70% training split; the weights are judgement-based.
Tiers: Low (up to 40), Medium (40 to 60), High (above 60).

**How well does the RSI work?** On 3,000 held-out customers (analysis notebook) it reaches an AUC of 0.701, and churn is
41.0% (Low), 24.5% (Medium), and 12.5% (High). The tier results in this dashboard cover all customers in the current filter.

**Limits:** the data is a single 2025 snapshot, so calendar trends cannot be measured. Results show association,
not cause, and age is a strong confounder.
""")

if f.empty:
    st.warning("No customers match these filters. Widen the selection in the sidebar.")
    st.stop()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Customers", f"{len(f):,}")
c2.metric("Churn rate", f"{f['Exited'].mean() * 100:.1f}%")
c3.metric("Inactive share", f"{(f['IsActiveMember'] == 0).mean() * 100:.1f}%")
c4.metric("Average RSI (0-100)", f"{f['RSI'].mean():.1f}")

tab_eng, tab_prod, tab_detect, tab_rsi, tab_scn = st.tabs(
    ["Engagement vs churn", "Product utilization", "High-value disengaged detector",
     "Retention strength", "Retention scenario"])

# ---------- 1. engagement vs churn ----------
with tab_eng:
    by_status = churn_table(f, "Status")
    rates = f.groupby("IsActiveMember")["Exited"].mean()
    if {0, 1} <= set(rates.index) and rates[1] > 0:
        st.metric("Engagement Retention Ratio (inactive churn / active churn)", f"{rates[0] / rates[1]:.2f}")
    left, right = st.columns(2)
    fig = px.bar(by_status, x="Status", y="ChurnRate", text="ChurnRate", hover_data=["Customers"],
                 labels={"ChurnRate": "Churn rate (%)"}, title="Churn rate by engagement status")
    left.plotly_chart(fig, width="stretch")
    by_profile = churn_table(f, "Profile")
    by_profile["Profile"] = pd.Categorical(by_profile["Profile"], categories=PROFILE_ORDER, ordered=True)
    fig = px.bar(by_profile.sort_values("Profile"), x="Profile", y="ChurnRate", text="ChurnRate",
                 hover_data=["Customers"], labels={"ChurnRate": "Churn rate (%)"},
                 title="Churn rate by engagement profile")
    right.plotly_chart(fig, width="stretch")
    st.caption("Profiles are assigned in priority order: Inactive high-balance, Inactive disengaged, "
               "Active low-product (one product), Active engaged (two or more products).")
    by_tenure = churn_table(f, "Tenure")
    fig = px.bar(by_tenure, x="Tenure", y="ChurnRate", text="ChurnRate", hover_data=["Customers"],
                 labels={"ChurnRate": "Churn rate (%)", "Tenure": "Years with the bank"},
                 title="Churn rate by tenure")
    st.plotly_chart(fig, width="stretch")
    st.caption("The data is one 2025 snapshot, so changes over calendar time cannot be measured. "
               "Tenure (years with the bank) is the closest view of how churn changes as a relationship ages.")

# ---------- 2. product utilization ----------
with tab_prod:
    by_prod = churn_table(f, "NumOfProducts")
    overall_retention = 1 - f["Exited"].mean()
    by_prod["ProductDepthIndex"] = ((1 - by_prod["ChurnRate"] / 100) / overall_retention).round(2) \
        if overall_retention > 0 else float("nan")
    left, right = st.columns(2)
    fig = px.bar(by_prod, x="NumOfProducts", y="ChurnRate", text="ChurnRate", hover_data=["Customers"],
                 labels={"ChurnRate": "Churn rate (%)", "NumOfProducts": "Number of products"},
                 title="Churn rate by number of products")
    left.plotly_chart(fig, width="stretch")
    mix = f.groupby(["Status", "NumOfProducts"])["Exited"].agg(Customers="count", ChurnRate="mean").reset_index()
    mix["ChurnRate"] = (mix["ChurnRate"] * 100).round(1)
    fig = px.bar(mix, x="NumOfProducts", y="ChurnRate", color="Status", barmode="group",
                 hover_data=["Customers"], labels={"ChurnRate": "Churn rate (%)", "NumOfProducts": "Number of products"},
                 title="Engagement and product count together")
    right.plotly_chart(fig, width="stretch")
    st.markdown("**Product Depth Index** (above 1 = keeps customers better than average)")
    st.dataframe(by_prod.rename(columns={"NumOfProducts": "Products", "ChurnRate": "Churn rate (%)",
                                         "ProductDepthIndex": "Product Depth Index"}),
                 hide_index=True, width="stretch")
    card_rate = f.groupby("HasCrCard")["Exited"].mean()
    if {0, 1} <= set(card_rate.index):
        st.metric("Credit Card Stickiness Score (percentage points)", f"{(card_rate[0] - card_rate[1]) * 100:+.2f}")
    st.caption("Three- and four-product groups are small, so read their rates with care. "
               "These are associations, not proof that products cause churn.")

# ---------- 3. high-value disengaged detector ----------
with tab_detect:
    st.subheader("Premium customers who are inactive")
    a, b = st.columns(2)
    threshold = a.number_input("High-balance threshold", min_value=0.0, max_value=251000.0,
                               value=default_cutoff, step=1000.0, format="%.2f")
    still_here = b.checkbox("Only customers still with the bank", value=True)
    flagged = f[(f["Balance"] >= threshold) & (f["IsActiveMember"] == 0)]
    m1, m2, m3 = st.columns(3)
    m1.metric("Inactive high-balance customers", f"{len(flagged):,}")
    m2.metric("Their historical churn rate", f"{flagged['Exited'].mean() * 100:.1f}%" if len(flagged) else "n/a")
    total_churners = f["Exited"].sum()
    m3.metric("Share of all churners", f"{flagged['Exited'].sum() / total_churners * 100:.1f}%" if total_churners else "n/a")
    shown = flagged[flagged["Exited"] == 0] if still_here else flagged
    cols = ["CustomerId", "Geography", "Balance", "EstimatedSalary", "NumOfProducts", "Tenure", "RSI", "Tier", "Exited"]
    shown = shown.sort_values("Balance", ascending=False)[cols].round({"RSI": 1})
    st.dataframe(shown, hide_index=True, width="stretch")
    st.download_button("Download this list (CSV)", shown.to_csv(index=False),
                       file_name="at_risk_premium_customers.csv", mime="text/csv")
    st.caption("Use the list to prioritise outreach by behaviour. Customer names are deliberately not shown.")

# ---------- 4. retention strength ----------
with tab_rsi:
    st.subheader("Retention strength")
    hb = f[f["Balance"] >= default_cutoff]
    sticky = f[(f["IsActiveMember"] == 1) & (f["NumOfProducts"] == 2)]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Engagement Retention Ratio",
              f"{rates[0] / rates[1]:.2f}" if {0, 1} <= set(rates.index) and rates[1] > 0 else "n/a")
    k2.metric("High-Balance Disengagement Rate",
              f"{(hb['IsActiveMember'] == 0).mean() * 100:.1f}%" if len(hb) else "n/a")
    card_rate = f.groupby("HasCrCard")["Exited"].mean()
    k3.metric("Credit Card Stickiness (points)",
              f"{(card_rate[0] - card_rate[1]) * 100:+.2f}" if {0, 1} <= set(card_rate.index) else "n/a")
    k4.metric("Sticky customers' churn (active, 2 products)",
              f"{sticky['Exited'].mean() * 100:.1f}%" if len(sticky) else "n/a")

    left, right = st.columns(2)
    by_tier = churn_table(f, "Tier")
    by_tier["Tier"] = pd.Categorical(by_tier["Tier"], categories=TIER_ORDER, ordered=True)
    fig = px.bar(by_tier.sort_values("Tier"), x="Tier", y="ChurnRate", text="ChurnRate", hover_data=["Customers"],
                 labels={"ChurnRate": "Churn rate (%)"}, title="Churn rate by RSI tier")
    left.plotly_chart(fig, width="stretch")
    fig = px.histogram(f, x="RSI", color="Outcome", nbins=30, barmode="overlay", opacity=0.65,
                       title="RSI distribution: customers who stayed vs left")
    right.plotly_chart(fig, width="stretch")

    st.markdown("**Look up one customer**")
    cid = st.selectbox("Customer ID", f["CustomerId"].sort_values().tolist())
    row = f[f["CustomerId"] == cid].iloc[0]
    r1, r2, r3, r4 = st.columns(4)
    r1.metric("RSI", f"{row['RSI']:.1f}")
    r2.metric("Tier", str(row["Tier"]))
    r3.markdown(f"**Engagement profile**\n\n{row['Profile']}")
    r4.metric("Balance", f"{row['Balance']:,.0f}")
    parts = pd.DataFrame({
        "Component": ["Activity (max 40)", "Product depth (max 40)", "Tenure (max 10)", "Credit card (max 10)"],
        "Points": [40 * row["IsActiveMember"],
                   row["RSI"] - 40 * row["IsActiveMember"] - row["Tenure"] - 10 * row["HasCrCard"],
                   row["Tenure"], 10 * row["HasCrCard"]]})
    st.plotly_chart(px.bar(parts, x="Points", y="Component", orientation="h", title="What makes up this score"),
                    width="stretch")

# ---------- 5. retention scenario ----------
with tab_scn:
    st.subheader("What if a retention campaign reduced churn?")
    groups = {
        "At-risk premium (inactive, high balance)": f[f["Profile"] == "Inactive high-balance"],
        "Inactive disengaged": f[f["Profile"] == "Inactive disengaged"],
        "Active, low-product (one product)": f[f["Profile"] == "Active, low-product"],
        "All customers in the current filter": f,
    }
    a, b, c = st.columns(3)
    group_name = a.selectbox("Target group", list(groups))
    reduction = b.slider("Reduction in churn (relative, %)", 0, 50, 10, step=5)
    revenue_rate = c.number_input("Annual revenue as % of balance (assumption)", min_value=0.0,
                                  max_value=10.0, value=2.0, step=0.5)
    g = groups[group_name]
    if g.empty:
        st.info("No customers in this group for the current filters.")
    else:
        churners = g[g["Exited"] == 1]
        n_churners = len(churners)
        saved = n_churners * reduction / 100
        avg_balance = churners["Balance"].mean() if n_churners else 0.0
        balance_protected = saved * avg_balance
        revenue_protected = balance_protected * revenue_rate / 100
        s1, s2, s3, s4, s5 = st.columns(5)
        s1.metric("Customers in group", f"{len(g):,}")
        s2.metric("Historical churn rate", f"{g['Exited'].mean() * 100:.1f}%")
        s3.metric("Customers retained (est.)", f"{saved:,.0f}")
        s4.metric("Balance protected (est.)", f"{balance_protected:,.0f}")
        s5.metric("Annual revenue protected (est.)", f"{revenue_protected:,.0f}")
        scenario = pd.DataFrame({"Scenario": ["Baseline", "With campaign"],
                                 "Customers who leave": [n_churners, n_churners - saved]})
        st.plotly_chart(px.bar(scenario, x="Scenario", y="Customers who leave", text_auto=".0f",
                               title="Customers who leave: baseline vs scenario"), width="stretch")
        st.caption("Assumptions: the historical churn rate is a proxy for future churn; customers who would be "
                   "retained have the same average balance as customers who left; balance is used as a proxy "
                   "for value; the revenue rate is an adjustable assumption, not a measured figure; campaign "
                   "costs are not included. Treat results as scenarios, not forecasts.")
