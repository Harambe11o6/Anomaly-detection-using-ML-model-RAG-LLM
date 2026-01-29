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


# -------- Load once (important for streaming) --------
bundle = joblib.load(MODEL_PATH)
model = bundle["model"]
threshold = bundle["threshold"]

df = pd.read_csv(DATA_PATH)
df = build_features(df)


# -------- Transaction Sampler --------
def get_random_transaction(fraud_ratio=0.3):
    if random.random() < fraud_ratio:
        return df[df["Class"] == 1].sample(1).iloc[0]
    return df[df["Class"] == 0].sample(1).iloc[0]


# -------- Core Explanation Logic --------
def explain_transaction(tx):
    X_tx = tx.drop("Class").to_frame().T
    score = model.predict_proba(X_tx)[0][1]
    is_fraud = score >= threshold

    evidence = build_fraud_evidence(tx, score, threshold)
    docs = build_documents(evidence)
    vs = build_vector_store(docs)

    explanation = explain_fraud(vs)

    return {
        "score": score,
        "threshold": threshold,
        "is_fraud": is_fraud,
        "explanation": explanation
    }


# -------- CLI Runner --------
def run_explanation():
    tx = get_random_transaction()

    result = explain_transaction(tx)

    print(f"\nFraud Score: {result['score']:.2f}")
    print(f"Threshold: {result['threshold']}")
    print(f"Flagged as Fraud: {result['is_fraud']}")
    print("\n🧠 Fraud Explanation:")
    print(result["explanation"])


if __name__ == "__main__":
    run_explanation()
