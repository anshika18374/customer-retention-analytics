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


# ---------- data ----------
@st.cache_data
def load_data():
    df = pd.read_csv(Path(__file__).parent / "customers_final.csv")
    df["Status"] = df["IsActiveMember"].map({1: "Active", 0: "Inactive"})
    df["Outcome"] = df["Exited"].map({1: "Left the bank", 0: "Stayed"})
    return df


def churn_table(frame, col):
    """Customers and churn rate (%) for each value of `col`."""
    t = frame.groupby(col, observed=True)["Exited"].agg(Customers="count", ChurnRate="mean").reset_index()
    t["ChurnRate"] = (t["ChurnRate"] * 100).round(1)
    return t


df = load_data()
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

if f.empty:
    st.warning("No customers match these filters. Widen the selection in the sidebar.")
    st.stop()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Customers", f"{len(f):,}")
c2.metric("Churn rate", f"{f['Exited'].mean() * 100:.1f}%")
c3.metric("Inactive share", f"{(f['IsActiveMember'] == 0).mean() * 100:.1f}%")
c4.metric("Average RSI (0-100)", f"{f['RSI'].mean():.1f}")

tab_eng, tab_prod, tab_detect, tab_rsi = st.tabs(
    ["Engagement vs churn", "Product utilization", "High-value disengaged detector", "Retention strength"])

# ---------- 1. engagement vs churn ----------
with tab_eng:
    by_status = churn_table(f, "Status")
    rates = f.groupby("IsActiveMember")["Exited"].mean()
    if {0, 1} <= set(rates.index) and rates[1] > 0:
        err = rates[0] / rates[1]
        st.metric("Engagement Retention Ratio (inactive churn / active churn)", f"{err:.2f}")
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
    st.subheader("Relationship Strength Index (RSI)")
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
    r3.metric("Engagement profile", row["Profile"])
    r4.metric("Balance", f"{row['Balance']:,.0f}")
    parts = pd.DataFrame({
        "Component": ["Activity (max 40)", "Product depth (max 40)", "Tenure (max 10)", "Credit card (max 10)"],
        "Points": [40 * row["IsActiveMember"],
                   row["RSI"] - 40 * row["IsActiveMember"] - row["Tenure"] - 10 * row["HasCrCard"],
                   row["Tenure"], 10 * row["HasCrCard"]]})
    st.plotly_chart(px.bar(parts, x="Points", y="Component", orientation="h", title="What makes up this score"),
                    width="stretch")

    with st.expander("How the RSI is built"):
        st.markdown(
            "RSI = 40% activity + 40% product depth + 10% tenure + 10% credit card, scaled to 0-100.\n\n"
            "- **Activity:** 1 if the customer is an active member.\n"
            "- **Product depth:** the retention rate of customers with the same number of products, "
            "learned from a 70% training split.\n"
            "- **Tenure:** years with the bank divided by 10.\n"
            "- **Credit card:** 1 if the customer has one.\n\n"
            "Tiers: Low (up to 40), Medium (40 to 60), High (above 60). The weights are judgement-based.")
