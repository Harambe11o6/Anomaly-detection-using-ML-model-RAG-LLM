from inference.explain_transaction import explain_transaction

def predict_transaction(transaction):
    """
    Runs fraud prediction + explanation for a single transaction
    """
    result = explain_transaction(transaction)

    return {
        "fraud_score": result["fraud_score"],
        "is_fraud": result["is_fraud"],
        "explanation": result["explanation"]
    }
