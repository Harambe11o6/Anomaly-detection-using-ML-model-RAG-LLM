import joblib
import pandas as pd
import random

from features.transaction_features import build_features
from rag.evidence_builder import build_fraud_evidence
from rag.doc_builder import build_documents
from rag.vector_store import build_vector_store
from rag.explainer import explain_fraud

MODEL_PATH = "models/fraud_model_with_threshold.pkl"
DATA_PATH = "data/raw/creditcard.csv"


# -------- Load once --------
bundle = joblib.load(MODEL_PATH)
model = bundle["model"]
threshold = bundle["threshold"]

df = pd.read_csv(DATA_PATH)
df = build_features(df)


# -------- Confidence Function --------
def get_confidence(score, threshold):
    diff = abs(score - threshold)

    if diff > 0.4:
        return "High"
    elif diff > 0.2:
        return "Medium"
    else:
        return "Low"


# -------- Transaction Sampler --------
def get_random_transaction(fraud_ratio=0.3):
    if random.random() < fraud_ratio:
        return df[df["Class"] == 1].sample(1).iloc[0]
    return df[df["Class"] == 0].sample(1).iloc[0]


# -------- Core Explanation Logic --------
def explain_transaction(tx):
    X_tx = tx.drop("Class").to_frame().T

    # -------- Model Prediction --------
    score = model.predict_proba(X_tx)[0][1]
    is_fraud = score >= threshold

    # -------- Evidence Builder --------
    evidence = build_fraud_evidence(tx, score, threshold)

    # -------- CLEAN RULE FILTER (🔥 KEY FIX) --------
    raw_tags = evidence.get("reason_tags", [])

    # Keep only STRONG signals (avoid noise)
    reason_tags = []
    for tag in raw_tags:
        if tag in ["High Amount", "Anomalous V14", "Unusual Pattern V4", "Anomalous V12"]:
            reason_tags.append(tag)

    # -------- Improved Consistency Logic --------
    if not is_fraud and len(reason_tags) >= 2:
        consistency_flag = "⚠️ Rule-Model Mismatch Detected"

    elif is_fraud and len(reason_tags) == 0:
        consistency_flag = "⚠️ Model flagged fraud but rules found nothing"

    else:
        consistency_flag = "✅ Model and Rules Consistent"

    # -------- RAG Pipeline --------
    docs = build_documents(evidence)
    vs = build_vector_store(docs)

    explanation = explain_fraud(
        vs,
        fraud_score=score,
        threshold=threshold,
        reason_tags=reason_tags,
        top_features=evidence["top_contributors"],
        consistency_flag=consistency_flag
    )

    return {
        "score": score,
        "threshold": threshold,
        "is_fraud": is_fraud,
        "confidence": get_confidence(score, threshold),
        "reason_tags": reason_tags,
        "top_contributors": evidence["top_contributors"],
        "consistency_flag": consistency_flag,
        "explanation": explanation
    }


# -------- CLI Runner --------
def run_explanation():
    tx = get_random_transaction()
    result = explain_transaction(tx)

    print(f"\nFraud Score: {result['score']:.2f}")
    print(f"Threshold: {result['threshold']}")
    print(f"Flagged as Fraud: {result['is_fraud']}")
    print(f"Confidence: {result['confidence']}")
    print(f"Consistency Check: {result['consistency_flag']}")

    print("\n📌 Reason Tags:")
    print(result["reason_tags"])

    print("\n📊 Top Contributing Features:")
    for f, val, imp in result["top_contributors"]:
        print(f"  {f}: value={val:.4f}, weight={imp:.4f}")

    print("\n🧠 Fraud Explanation:")
    print(result["explanation"])


if __name__ == "__main__":
    run_explanation()