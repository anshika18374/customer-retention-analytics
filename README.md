# Customer Engagement & Product Utilization Analytics for Retention Strategy

European bank customer churn analysis | Unified Mentor internship project

## Problem
Retention strategies are often generic. This project analyses 10,000 bank customers
to show which behaviours are linked to churn, whether more products reduce churn,
and whether a high balance ensures loyalty.

## Approach
1. Data validation and EDA
2. Engagement profiles (four mutually exclusive groups)
3. Product utilization, balance, and salary analysis
4. Five KPIs, including a Relationship Strength Index (RSI) tested on held-out data
5. Streamlit dashboard

## Key findings
- Inactive customers churn at 26.9% versus 14.3% for active customers
- Two products is the most loyal group (7.6% churn); three and four products churn at 82.7% and 100%
- A high balance does not ensure loyalty
- 1,247 inactive high-balance customers churn at 30.5% (about 19% of all churners)
- RSI reaches an AUC of 0.701 on held-out customers

## Run the dashboard
pip install -r requirements.txt
streamlit run app.py

## Links
Live dashboard: https://customer-retention-analytics-hmzbkthldo9uzxaz8d45z9.streamlit.app/ 

## Tools
Python, pandas, NumPy, scikit-learn, Matplotlib, Plotly, Streamlit

## Limitations
Single data snapshot; results show association, not causation; age is a strong
confounder; RSI weights are judgement-based.

## Author
Anshika | ML Engineer Intern, Unified Mentor
