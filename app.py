# breast_cancer_app.py – Breast Cancer Classifier

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# -------------------------------
# Page Config
# -------------------------------
st.set_page_config(page_title="Breast Cancer Classifier", layout="wide")

# Title (slightly different style for internship)
st.markdown(
    """
    <h1 style='text-align: center; color: #34495E; font-size: 30px;'>
        Breast Cancer Prediction System <br> (Random Forest & Logistic Regression)
    </h1>
    """,
    unsafe_allow_html=True
)

st.write("This app predicts whether breast cancer is benign or malignant using two ML models.")

# -------------------------------
# Load Dataset
# -------------------------------
data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = data.target

# -------------------------------
# Train/Test Split
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -------------------------------
# Pipelines (Scaling + Models)
# -------------------------------
rf_model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", RandomForestClassifier(random_state=42))
])

lr_model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(max_iter=5000, random_state=42))
])

# Train both models
rf_model.fit(X_train, y_train)
lr_model.fit(X_train, y_train)

# Predictions
rf_pred = rf_model.predict(X_test)
lr_pred = lr_model.predict(X_test)

# -------------------------------
# Model Evaluation
# -------------------------------
rf_acc = accuracy_score(y_test, rf_pred)
lr_acc = accuracy_score(y_test, lr_pred)

st.subheader("Model Performance")
st.write(f"Random Forest Accuracy: *{rf_acc:.2f}*")
st.write(f"Logistic Regression Accuracy: *{lr_acc:.2f}*")

# Confusion Matrix (Random Forest)
st.write("#### Confusion Matrix (Random Forest)")
cm = confusion_matrix(y_test, rf_pred)
st.write(pd.DataFrame(cm, index=data.target_names, columns=data.target_names))

# Classification Report (Random Forest)
st.write("#### Classification Report (Random Forest)")
report = classification_report(y_test, rf_pred, target_names=data.target_names, output_dict=True)
st.dataframe(pd.DataFrame(report).transpose())

# -------------------------------
# Accuracy Comparison Graph (Line Chart)
# -------------------------------
st.subheader("Accuracy Comparison")

fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(["Random Forest"], [rf_acc], marker="o", markersize=10, color="purple", label="Random Forest")
ax.plot(["Logistic Regression"], [lr_acc], marker="s", markersize=10, color="orange", label="Logistic Regression")

ax.set_ylim(0.8, 1.0)
ax.set_ylabel("Accuracy")
ax.set_title("Accuracy of Two Models", fontsize=14, fontweight="bold")
ax.legend()
st.pyplot(fig)

# -------------------------------
# Feature Importance Graph (Random Forest)
# -------------------------------
st.subheader("Top 10 Features (Random Forest)")

rf_classifier = rf_model.named_steps["classifier"]
importances = rf_classifier.feature_importances_
indices = np.argsort(importances)[-10:]

fig2, ax2 = plt.subplots(figsize=(8, 6))
bars = ax2.barh(range(len(indices)), importances[indices], color=plt.cm.plasma(np.linspace(0.3, 0.8, len(indices))))
ax2.set_yticks(range(len(indices)))
ax2.set_yticklabels(X.columns[indices])
ax2.set_xlabel("Importance Score")
ax2.set_title("Most Important Features", fontsize=14, fontweight="bold")
st.pyplot(fig2)

# -------------------------------
# User Prediction
# -------------------------------
st.subheader("Try Prediction Yourself")

user_input = []
for feature in data.feature_names:
    val = st.number_input(
        f"{feature}",
        float(X[feature].min()),
        float(X[feature].max()),
        float(X[feature].mean())
    )
    user_input.append(val)

if st.button("Run Prediction"):
    user_data = np.array(user_input).reshape(1, -1)

    rf_prediction = rf_model.predict(user_data)[0]
    lr_prediction = lr_model.predict(user_data)[0]

    st.success(f"Random Forest says: *{data.target_names[rf_prediction]}*")
    st.success(f"Logistic Regression says: *{data.target_names[lr_prediction]}*")
