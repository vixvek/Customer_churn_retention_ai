import streamlit as st
import pandas as pd
import joblib

# PAGE CONFIG
st.set_page_config(
    page_title="Churn Intelligence",
    page_icon="📊",
    layout="wide"
)

# CUSTOM DESIGN
st.markdown("""
<style>
[data-testid="stAppViewContainer"] {
    background: #f3f6fb;
}

[data-testid="stHeader"] {
    background: transparent;
}

[data-testid="stSidebar"] {
    background: #14243e;
}

[data-testid="stSidebar"] * {
    color: white !important;
}

.main .block-container {
    padding: 2rem 3rem;
}

.hero {
    background: linear-gradient(120deg, #14243e, #245b91);
    padding: 30px;
    border-radius: 16px;
    color: white;
    margin-bottom: 25px;
}

.hero h1 {
    color: white;
    font-size: 32px;
}

.hero p {
    color: #dce8f5;
    font-size: 15px;
}

[data-testid="stMetric"] {
    background: white;
    padding: 22px;
    border-radius: 14px;
    border: 1px solid #e2e8f0;
    box-shadow: 0 3px 12px rgba(20,36,62,0.05);
}

[data-testid="stMetricValue"] {
    color: #17365d;
    font-weight: 750;
}

h2, h3 {
    color: #17365d;
}

.stButton button, .stDownloadButton button {
    background: #17365d;
    color: white;
    border-radius: 9px;
    border: none;
    padding: 10px 20px;
    font-weight: 600;
}

.stButton button:hover, .stDownloadButton button:hover {
    background: #28669c;
    color: white;
}

[data-testid="stDataFrame"] {
    border-radius: 12px;
}

</style>
""", unsafe_allow_html=True)


# LOAD MODEL
model = joblib.load("churn_model.pkl")
model_columns = joblib.load("model_columns.pkl")


# SIDEBAR
with st.sidebar:
    st.markdown("# 📊 CHURN AI")
    st.caption("CUSTOMER INTELLIGENCE")
    st.divider()

    st.markdown("### Navigation")
    st.markdown("🏠 Dashboard")
    st.markdown("📁 Data Upload")
    st.markdown("🎯 Churn Predictions")
    st.markdown("📈 Risk Analytics")

    st.divider()

    st.markdown("### Model Information")
    st.write("Algorithm: Logistic Regression")
    st.write("Task: Binary Classification")
    st.write("Dataset: Telco Customer Churn")

    st.divider()
    st.caption("Customer Churn Prediction System")


# HEADER
st.markdown("""
<div class="hero">
    <h1>Customer Churn Intelligence</h1>
    <p>Predict customer churn, identify high-risk accounts
    and support data-driven retention decisions.</p>
</div>
""", unsafe_allow_html=True)


# INTRODUCTION
st.markdown("## 📁 Upload Customer Dataset")
st.write("Upload your Telco-compatible CSV or Excel dataset.")

uploaded_file = st.file_uploader(
    "Choose your dataset",
    type=["csv", "xlsx"]
)


if uploaded_file is not None:

    try:
        if uploaded_file.name.endswith(".csv"):
            data = pd.read_csv(uploaded_file)
        else:
            data = pd.read_excel(uploaded_file)

        st.success("Dataset uploaded successfully!")

        st.markdown("### Dataset Preview")
        st.dataframe(data.head(), use_container_width=True)

        st.caption(f"Dataset contains {len(data):,} customer records.")

        if st.button("🚀 Generate Churn Predictions"):

            customer_ids = (
                data["customerID"].astype(str)
                if "customerID" in data.columns
                else pd.Series(
                    [f"Customer_{i+1}" for i in range(len(data))]
                )
            )

            X_new = data.drop(
                columns=["Churn", "customerID"],
                errors="ignore"
            ).copy()

            if "TotalCharges" in X_new.columns:
                X_new["TotalCharges"] = pd.to_numeric(
                    X_new["TotalCharges"],
                    errors="coerce"
                )

                X_new["TotalCharges"] = X_new[
                    "TotalCharges"
                ].fillna(
                    X_new["TotalCharges"].median()
                )

            X_new = pd.get_dummies(
                X_new,
                drop_first=True,
                dtype=int
            )

            X_new = X_new.reindex(
                columns=model_columns,
                fill_value=0
            )

            probabilities = model.predict_proba(X_new)[:, 1]

            results = pd.DataFrame({
                "CustomerID": customer_ids,
                "ChurnProbability": probabilities
            })

            results["RiskCategory"] = results[
                "ChurnProbability"
            ].apply(
                lambda p: "High Risk" if p >= 0.70
                else "Medium Risk" if p >= 0.40
                else "Low Risk"
            )

            results = results.sort_values(
                "ChurnProbability",
                ascending=False
            )

            # KPI CALCULATIONS
            total = len(results)

            high = (results["RiskCategory"] == "High Risk").sum()
            medium = (results["RiskCategory"] == "Medium Risk").sum()
            low = (results["RiskCategory"] == "Low Risk").sum()

            high_pct = high / total * 100 if total else 0

            # DASHBOARD
            st.divider()
            st.markdown("## 📊 Analytics Overview")

            col1, col2, col3 = st.columns(3)

            col1.metric("Total Customers", f"{total:,}")
            col2.metric("High Risk Customers", f"{high:,}")
            col3.metric("High Risk Share", f"{high_pct:.1f}%")

            # RISK DISTRIBUTION
            st.divider()
            st.markdown("## 🎯 Customer Risk Analysis")

            left, right = st.columns(2)

            with left:
                st.markdown("### Risk Distribution")

                risk_counts = pd.Series({
                    "High Risk": high,
                    "Medium Risk": medium,
                    "Low Risk": low
                })

                st.bar_chart(risk_counts)

            with right:
                st.markdown("### Risk Category Summary")

                st.metric("🔴 High Risk", f"{high:,}")
                st.metric("🟠 Medium Risk", f"{medium:,}")
                st.metric("🟢 Low Risk", f"{low:,}")

            # HIGH RISK LEADERBOARD
            st.divider()
            st.markdown("## 🚨 Highest Risk Customers")

            high_risk = results[
                results["RiskCategory"] == "High Risk"
            ].head(10).copy()

            high_risk["ChurnProbability"] = (
                high_risk["ChurnProbability"] * 100
            ).round(2)

            high_risk = high_risk.rename(columns={
                "ChurnProbability": "Churn Probability (%)"
            })

            st.dataframe(
                high_risk,
                use_container_width=True,
                hide_index=True
            )

            # COMPLETE PREDICTIONS
            st.divider()
            st.markdown("## 📋 Complete Prediction Report")

            display_results = results.copy()

            display_results["ChurnProbability"] = (
                display_results["ChurnProbability"] * 100
            ).round(2)

            display_results = display_results.rename(columns={
                "ChurnProbability": "Churn Probability (%)"
            })

            st.dataframe(
                display_results,
                use_container_width=True,
                hide_index=True
            )

            # DOWNLOAD
            csv = results.to_csv(index=False).encode("utf-8")

            st.download_button(
                label="⬇️ Download Prediction Report",
                data=csv,
                file_name="customer_churn_predictions.csv",
                mime="text/csv"
            )

            st.success(
                "Customer churn analysis completed successfully!"
            )

    except Exception as e:
        st.error(f"Something went wrong: {e}")

else:
    st.info(
        "Upload a Telco-compatible dataset to start customer churn analysis."
    )

    st.markdown("### What this application provides")

    c1, c2, c3 = st.columns(3)

    c1.markdown("📊 **Churn Prediction**")
    c1.caption("Predict customer churn probability.")

    c2.markdown("🎯 **Risk Segmentation**")
    c2.caption("Identify high, medium and low-risk customers.")

    c3.markdown("📈 **Business Analytics**")
    c3.caption("Explore customer risk distribution and reports.")