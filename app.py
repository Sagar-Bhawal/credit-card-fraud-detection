import json

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Fraud Risk Monitor",
    page_icon="💳",
    layout="wide",
)


# ---------- Load files ----------

@st.cache_resource
def load_files():
    model = joblib.load("fraud_model.joblib")
    scaler = joblib.load("scaler.joblib")
    with open("model_info.json") as file:
        info = json.load(file)
    return model, scaler, info


try:
    model, scaler, info = load_files()
except Exception as error:
    st.error("Model files could not be loaded.")
    st.error(f"Error: {error}")
    st.stop()

FEATURE_COLUMNS = info["feature_columns"]
FALSE_ALARM_COST = info["false_alarm_cost"]


# ---------- Helper functions ----------

def score_transactions(data):
    features = data[FEATURE_COLUMNS].copy()
    features[["Time", "Amount"]] = scaler.transform(
        features[["Time", "Amount"]]
    )
    return model.predict_proba(features)[:, 1]


def get_risk_level(score, threshold):
    if score >= threshold:
        return "High"
    if score >= threshold / 2:
        return "Medium"
    return "Low"


# ---------- Title ----------

st.title("💳 Credit Card Fraud Risk Monitor")
st.write(
    "Each transaction gets a fraud risk score from a Random Forest model. "
    "Transactions above the alert threshold are marked High risk."
)

# ---------- Sidebar ----------

st.sidebar.header("Settings")

threshold = st.sidebar.slider(
    "Alert threshold",
    min_value=0.05,
    max_value=0.95,
    value=float(info["threshold"]),
    step=0.05,
    help="Lower = more alerts and more fraud caught, but more false alarms.",
)

st.sidebar.header("Model (test set)")
st.sidebar.write(f"PR-AUC: {info['pr_auc']}")
st.sidebar.write(f"ROC-AUC: {info['roc_auc']}")
st.sidebar.caption(
    f"Default threshold {info['threshold']} gave the lowest cost, "
    f"with a false alarm cost of {FALSE_ALARM_COST}."
)

# ---------- Data ----------

st.subheader("1. Choose transactions")

source = st.radio(
    "Data source",
    ["Use the sample file", "Upload a CSV"],
    horizontal=True,
)

data = None

if source == "Use the sample file":
    data = pd.read_csv("sample_transactions.csv")
    st.caption(
        "The sample has every fraud from the test set (never seen in "
        "training) and 300 genuine transactions."
    )
else:
    uploaded_file = st.file_uploader("Upload a CSV file", type=["csv"])
    st.caption(
        "Needs the columns: Time, V1 to V28 and Amount. "
        "A Class column (0 or 1) is optional."
    )
    if uploaded_file is not None:
        data = pd.read_csv(uploaded_file)

if data is None:
    st.stop()

missing = [col for col in FEATURE_COLUMNS if col not in data.columns]

if missing:
    st.error(f"Missing columns: {', '.join(missing)}")
    st.stop()

# ---------- Scoring ----------

data = data.copy()
data["Risk_Score"] = score_transactions(data).round(4)
data["Risk_Level"] = [get_risk_level(s, threshold) for s in data["Risk_Score"]]

st.subheader("2. Results")

total = len(data)
high = data[data["Risk_Level"] == "High"]
medium = data[data["Risk_Level"] == "Medium"]

col1, col2, col3, col4 = st.columns(4)
col1.metric("Transactions", f"{total:,}")
col2.metric("High risk", f"{len(high):,}")
col3.metric("Medium risk", f"{len(medium):,}")
col4.metric("Amount flagged (High)", f"{high['Amount'].sum():,.2f}")

# If the file has the true labels, show how the alerts performed
if "Class" in data.columns:
    is_fraud = data["Class"] == 1
    flagged = data["Risk_Level"] == "High"

    caught = int((is_fraud & flagged).sum())
    missed = int((is_fraud & ~flagged).sum())
    false_alarms = int((~is_fraud & flagged).sum())

    recall = caught / max(caught + missed, 1)
    precision = caught / max(caught + false_alarms, 1)
    cost = (
        data.loc[is_fraud & ~flagged, "Amount"].sum()
        + false_alarms * FALSE_ALARM_COST
    )

    st.markdown("**Performance at this threshold (true labels found)**")
    p1, p2, p3, p4, p5 = st.columns(5)
    p1.metric("Frauds caught", caught)
    p2.metric("Frauds missed", missed)
    p3.metric("False alarms", false_alarms)
    p4.metric("Recall / Precision", f"{recall:.0%} / {precision:.0%}")
    p5.metric("Cost", f"{cost:,.0f}")

# ---------- Table ----------

st.subheader("3. Transactions to review")

show_columns = ["Time", "Amount", "Risk_Score", "Risk_Level"]
if "Class" in data.columns:
    show_columns.append("Class")

review = data[data["Risk_Level"] != "Low"].sort_values(
    "Risk_Score", ascending=False
)

if review.empty:
    st.success("No High or Medium risk transactions at this threshold.")
else:
    st.dataframe(review[show_columns].head(100), width="stretch")
    st.caption("Showing up to 100 transactions with the highest risk.")

csv = data.to_csv(index=False).encode("utf-8")
st.download_button(
    "Download all scores", csv, "fraud_risk_scores.csv", "text/csv"
)

# ---------- Threshold trade-off ----------

st.subheader("How the threshold changes the cost")

try:
    table = pd.read_csv("threshold_table.csv")
    st.line_chart(table.set_index("threshold")["cost"])
    st.caption(
        "Cost on the held-out test set: a missed fraud costs its amount, "
        f"a false alarm costs {FALSE_ALARM_COST}."
    )
except FileNotFoundError:
    st.info("threshold_table.csv not found.")

st.caption(
    "Demo project. V1 to V28 are anonymised features, so the app scores rows "
    "in the dataset format. It is not a production fraud system."
)
