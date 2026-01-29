def build_fraud_evidence(tx, model_score, threshold):
    evidence = []

    if "amount_zscore" in tx and tx["amount_zscore"] > 3:
        evidence.append(
            f"Transaction amount is unusually high (z-score={tx['amount_zscore']:.2f})"
        )

    if "is_night_tx" in tx and tx["is_night_tx"] == 1:
        evidence.append("Transaction occurred during unusual hours")

    if "tx_velocity_1h" in tx and tx["tx_velocity_1h"] > 5:
        evidence.append(
            f"High transaction velocity detected ({int(tx['tx_velocity_1h'])} transactions in last hour)"
        )

    evidence.append(f"Model fraud probability = {model_score:.2f}")
    evidence.append(f"Decision threshold = {threshold}")

    if model_score < threshold:
        evidence.append("Transaction was NOT flagged as fraud")

    return evidence
