import streamlit as st
import pandas as pd
import joblib
import sys
import os

# -------- Fix Path --------
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from features.transaction_features import build_features
from inference.explain_transaction import explain_transaction

# -------- Page Config --------
st.set_page_config(page_title="Fraud Detection System", layout="wide")

st.title("💳 Fraud Detection & Explanation System")
st.markdown("Enter transaction details below:")

# -------- Load Model Safely --------
@st.cache_resource
def load_model():
    bundle = joblib.load("models/fraud_model_with_threshold.pkl")
    return bundle["model"], bundle["threshold"]

model, threshold = load_model()

# -------- INPUT FORM --------
amount = st.number_input("Transaction Amount", min_value=0.0, value=100.0)

st.markdown("### PCA Features (V1–V28)")
v_features = {}
cols = st.columns(4)

for i in range(1, 29):
    with cols[(i - 1) % 4]:
        v_features[f"V{i}"] = st.number_input(f"V{i}", value=0.0)

# -------- BUTTON --------
if st.button("🚀 Analyze Transaction"):

    try:
        # -------- Create Data --------
        tx_dict = {"Amount": amount, "Class": 0}
        tx_dict.update(v_features)

        tx_df = pd.DataFrame([tx_dict])

        # Fix missing Time
        if "Time" not in tx_df.columns:
            tx_df["Time"] = 0

        # -------- Feature Engineering --------
        tx_df = build_features(tx_df)

        # -------- Inference --------
        result = explain_transaction(tx_df.iloc[0])

        # -------- OUTPUT UI --------
        st.divider()
        st.subheader("📊 Results")

        # 🔥 Highlight fraud clearly
        if result.get("is_fraud", False):
            st.error(f"🚨 FRAUD DETECTED | Score: {result['score']:.4f}")
        else:
            st.success(f"✅ LEGIT TRANSACTION | Score: {result['score']:.4f}")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Fraud Score", f"{result['score']:.4f}")

        with col2:
            st.metric("Threshold", f"{result.get('threshold', threshold)}")

        with col3:
            st.metric("Confidence", f"{result.get('confidence', 0)}")

        # -------- Consistency --------
        st.subheader("⚖️ Consistency Check")
        st.write(result.get("consistency_flag", "N/A"))

        # -------- Reason Tags --------
        st.subheader("📌 Reason Tags")
        tags = result.get("reason_tags", [])
        if tags:
            st.write(", ".join(tags))
        else:
            st.write("No strong rule-based signals")

        # -------- Top Features --------
        st.subheader("📊 Top Contributing Features")
        contributors = result.get("top_contributors", [])

        if contributors:
            contrib_df = pd.DataFrame(contributors, columns=["Feature", "Value", "Impact"])
            st.dataframe(contrib_df, use_container_width=True)
        else:
            st.write("No contributors available")

        # -------- Explanation --------
        st.subheader("🧠 Fraud Explanation")
        st.info(result.get("explanation", "No explanation available"))

    except Exception as e:
        st.error(f"❌ Error: {str(e)}")