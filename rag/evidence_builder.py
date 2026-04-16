import joblib

# Load model
model_data = joblib.load("models/fraud_model_with_threshold.pkl")
model = model_data["model"]


# ✅ FEATURE IMPORTANCE (for tree models like XGBoost / RF)
def get_feature_importance(tx):
    try:
        importances = model.feature_importances_
    except Exception:
        return {}

    features = list(tx.keys())
    min_len = min(len(features), len(importances))

    return {
        features[i]: importances[i]
        for i in range(min_len)
    }


# ✅ REASON TAGGING (FIXED FOR YOUR DATASET)
def classify_reason(tx, model_score):
    reasons = []

    # Correct fields from your dataset
    if tx.get("amount_zscore", 0) > 1:
        reasons.append("High Transaction Amount")

    if tx.get("tx_count_1hr", 0) > 100:
        reasons.append("High Transaction Frequency (1hr)")

    if tx.get("tx_count_1min", 0) > 10:
        reasons.append("Burst Transactions (1 min)")

    # Fallback (ALWAYS ensures output)
    if not reasons:
        if model_score > 0.9:
            reasons.append("Strong Fraud Pattern Detected by Model")
        elif model_score > 0.7:
            reasons.append("Moderate Fraud Risk Pattern")
        else:
            reasons.append("Low Risk Transaction Pattern")

    return reasons


# ✅ MAIN FUNCTION
def build_fraud_evidence(tx, model_score, threshold):
    tx = tx.to_dict() if hasattr(tx, "to_dict") else tx

    evidence = []

    # -----------------------------
    # Rule-based explanations
    # -----------------------------
    if tx.get("amount_zscore", 0) > 1:
        evidence.append(
            f"Transaction amount is high (z-score={tx.get('amount_zscore', 0):.2f})"
        )

    if tx.get("tx_count_1hr", 0) > 100:
        evidence.append(
            f"High transaction frequency ({int(tx.get('tx_count_1hr', 0))} transactions in 1 hour)"
        )

    if tx.get("tx_count_1min", 0) > 10:
        evidence.append(
            f"Burst activity detected ({int(tx.get('tx_count_1min', 0))} transactions in 1 minute)"
        )

    # -----------------------------
    # Model outputs
    # -----------------------------
    evidence.append(f"Model fraud probability = {model_score:.2f}")
    evidence.append(f"Decision threshold = {threshold:.2f}")

    if model_score >= threshold:
        evidence.append("Transaction flagged as FRAUD")
    else:
        evidence.append("Transaction NOT flagged as fraud")

    # -----------------------------
    # Feature Importance
    # -----------------------------
    try:
        feature_importance = get_feature_importance(tx)

        if feature_importance:
            top_features = sorted(
                [
                    (f, tx.get(f, 0), feature_importance.get(f, 0))
                    for f in feature_importance.keys()
                ],
                key=lambda x: abs(x[2]),
                reverse=True
            )[:5]

            formatted_features = [
                f"{f}={val:.4f} (importance={imp:.4f})"
                for f, val, imp in top_features
            ]

            evidence.append("Top contributing features: " + ", ".join(formatted_features))
        else:
            top_features = []
            evidence.append("Feature importance unavailable")

    except Exception:
        top_features = []
        evidence.append("Feature importance unavailable")

    # -----------------------------
    # Reason Tags
    # -----------------------------
    reason_tags = classify_reason(tx, model_score)

    # -----------------------------
    # FINAL OUTPUT
    # -----------------------------
    return {
        "evidence_text": evidence,
        "reason_tags": reason_tags,
        "top_contributors": top_features
    }