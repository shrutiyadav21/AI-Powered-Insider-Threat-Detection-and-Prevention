# train.py
import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
import joblib

DATA_FILE = "email.csv"
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

def load_data():
    if not os.path.exists(DATA_FILE):
        raise FileNotFoundError(f"{DATA_FILE} not found.")
    df = pd.read_csv(DATA_FILE)
    return df

def feature_engineering(df):
    # Make sure columns are correct
    required = ["id","date","user","pc","to","cc","bcc","from","size","attachments","content"]
    for col in required:
        if col not in df.columns:
            raise ValueError(f"Missing column: {col}")

    # Convert date to datetime
    df['date'] = pd.to_datetime(df['date'], errors='coerce')

    # Extract simple text features
    df['content_length'] = df['content'].astype(str).apply(len)

    # Count recipients
    df['to_count']  = df['to'].astype(str).apply(lambda x: len(x.split(",")) if pd.notnull(x) else 0)
    df['cc_count']  = df['cc'].astype(str).apply(lambda x: len(x.split(",")) if pd.notnull(x) else 0)
    df['bcc_count'] = df['bcc'].astype(str).apply(lambda x: len(x.split(",")) if pd.notnull(x) else 0)

    # Aggregation per user
    features = df.groupby("user").agg({
        "size"          : "sum",
        "attachments"   : "sum",
        "content_length": "mean",
        "to_count"      : "sum",
        "cc_count"      : "sum",
        "bcc_count"     : "sum",
        "id"            : "count"     # email count
    }).rename(columns={"id": "email_count"})

    # --- IMPORTANT ---
    # Since your dataset has NO insider labels, we generate a synthetic label.
    # You MUST replace this with real labels later.
    print("\n⚠ WARNING: No 'insider' column found → generating synthetic labels.\n")
    features["insider"] = np.random.randint(0, 2, size=len(features))

    return features.reset_index()

def train(features):
    X = features.drop(columns=["user", "insider"])
    y = features["insider"]

    # Scale
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.3, random_state=42, stratify=y
    )

    # Handle imbalance
    sm = SMOTE()
    X_train_bal, y_train_bal = sm.fit_resample(X_train, y_train)

    # Models
    rf = RandomForestClassifier(n_estimators=200, random_state=42)
    rf.fit(X_train_bal, y_train_bal)

    # Evaluate
    preds = rf.predict(X_test)
    probs = rf.predict_proba(X_test)[:, 1]

    print("\n===== RANDOM FOREST REPORT =====")
    print(classification_report(y_test, preds))
    print("ROC-AUC:", roc_auc_score(y_test, probs))
    print(confusion_matrix(y_test, preds))

    # Save model
    joblib.dump(
        {"model": rf, "scaler": scaler, "features": list(X.columns)},
        os.path.join(MODEL_DIR, "rf_model.joblib"),
    )

    print("\nModel saved → models/rf_model.joblib")

def main():
    df = load_data()
    features = feature_engineering(df)
    train(features)

if __name__ == "__main__":
    main()
