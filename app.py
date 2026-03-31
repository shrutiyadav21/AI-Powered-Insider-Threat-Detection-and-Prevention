import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report
import joblib

st.title("Insider Threat Detection System (Email-Based ML)")

# -------------------------
# 1. FILE UPLOAD
# -------------------------
uploaded_file = st.file_uploader("Upload email.csv", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file)

    st.subheader("Preview of Uploaded Data")
    st.write(df.head())

    # -------------------------
    # 2. Feature Engineering
    # -------------------------
    st.subheader("Processing Data...")

    # Convert necessary fields to string
    df['content'] = df['content'].astype(str)
    df['to'] = df['to'].astype(str)
    df['cc'] = df['cc'].astype(str)
    df['bcc'] = df['bcc'].astype(str)

    # ENGINEERED FEATURES
    df['content_length'] = df['content'].apply(len)
    df['to_count'] = df['to'].apply(lambda x: len(x.split(',')) if x else 0)
    df['cc_count'] = df['cc'].apply(lambda x: len(x.split(',')) if x else 0)
    df['bcc_count'] = df['bcc'].apply(lambda x: len(x.split(',')) if x else 0)
    df['email_count'] = df.groupby('user')['id'].transform('count')

    # -------------------------
    # 3. Encoding user & pc
    # -------------------------
    le_user = LabelEncoder()
    le_pc = LabelEncoder()

    df['user_encoded'] = le_user.fit_transform(df['user'].astype(str))
    df['pc_encoded'] = le_pc.fit_transform(df['pc'].astype(str))

    # -------------------------
    # 4. Feature Columns
    # -------------------------
    feature_cols = [
        'size', 'attachments',
        'content_length', 'to_count', 'cc_count', 'bcc_count', 'email_count',
        'user_encoded', 'pc_encoded'
    ]

    X = df[feature_cols]

    # TEMP LABEL (you can replace this with real labels)
    # Create anomaly labels based on heuristic:
    # High size, many attachments, unknown emails → threat
    df['label'] = (
        (df['size'] > 500) |
        (df['attachments'] > 3) |
        (df['to'].str.contains("external|gmail|yahoo|proton", case=False))
    ).astype(int)

    y = df['label']

    # -------------------------
    # 5. TRAIN - TEST SPLIT
    # -------------------------
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # -------------------------
    # 6. MODEL TRAINING
    # -------------------------
    model = RandomForestClassifier(n_estimators=200, random_state=42)
    model.fit(X_train, y_train)

    st.success("Model Training Completed!")

    # -------------------------
    # 7. MODEL EVALUATION
    # -------------------------
    st.subheader("Model Performance Report")
    y_pred = model.predict(X_test)
    report = classification_report(y_test, y_pred, output_dict=False)
    st.text(report)

    # -------------------------
    # 8. PREDICTION ON FULL DATASET
    # -------------------------
    st.subheader("Threat Predictions on Uploaded Data")

    df['prediction'] = model.predict(X)
    df['threat_score'] = model.predict_proba(X)[:, 1]

    st.write(df[['id', 'user', 'from', 'to', 'size', 'attachments', 'content_length', 'prediction', 'threat_score']].head(20))

    # -------------------------
    # 9. DOWNLOAD RESULT FILE
    # -------------------------
    csv_output = df.to_csv(index=False).encode('utf-8')

    st.download_button(
        label="Download Predictions CSV",
        data=csv_output,
        file_name="insider_threat_predictions.csv",
        mime="text/csv"
    )

    st.success("Prediction File Ready to Download!")

    