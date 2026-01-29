import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score, precision_score, recall_score, f1_score
from xgboost import XGBClassifier

from features.transaction_features import build_features

DATA_PATH = "data/raw/creditcard.csv"
MODEL_PATH = "models/fraud_model_with_threshold.pkl"

def load_data():
    df = pd.read_csv(DATA_PATH)
    df = build_features(df)
    return df

def find_best_threshold(y_true, y_proba):
    thresholds = np.arange(0.05, 0.9, 0.05)

    best_threshold = 0.5
    best_f1 = 0

    print("\nThreshold tuning results:")
    for t in thresholds:
        y_pred_t = (y_proba >= t).astype(int)

        precision = precision_score(y_true, y_pred_t)
        recall = recall_score(y_true, y_pred_t)
        f1 = f1_score(y_true, y_pred_t)

        print(f"Threshold={t:.2f} | Precision={precision:.2f} | Recall={recall:.2f} | F1={f1:.2f}")

        if f1 > best_f1:
            best_f1 = f1
            best_threshold = t

    return best_threshold

def train_model(df):
    X = df.drop("Class", axis=1)
    y = df["Class"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

    model = XGBClassifier(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.1,
        scale_pos_weight=scale_pos_weight,
        eval_metric="auc",
        random_state=42
    )

    model.fit(X_train, y_train)

    y_proba = model.predict_proba(X_test)[:, 1]

    best_threshold = find_best_threshold(y_test, y_proba)

    y_pred_final = (y_proba >= best_threshold).astype(int)

    print("\nFinal Evaluation (Tuned Threshold):")
    print(f"Chosen Threshold: {best_threshold}")
    print(classification_report(y_test, y_pred_final))
    print("ROC-AUC:", roc_auc_score(y_test, y_proba))

    return model, best_threshold

if __name__ == "__main__":
    df = load_data()
    model, threshold = train_model(df)

    joblib.dump(
        {"model": model, "threshold": threshold},
        MODEL_PATH
    )

    print(f"\nModel and threshold saved to {MODEL_PATH}")
