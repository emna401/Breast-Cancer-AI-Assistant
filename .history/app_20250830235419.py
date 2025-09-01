import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import numpy as np

# ---------------------------
# Load dataset
# ---------------------------
cancer = load_breast_cancer()
df = pd.DataFrame(cancer.data, columns=cancer.feature_names)
df['target'] = cancer.target  # 0=malignant, 1=benign

st.title("🩺 Breast Cancer Prediction Dashboard")

# ---------------------------
# Dataset Preview
# ---------------------------
st.subheader("Dataset Preview")
st.write(df.head())

# ---------------------------
# Target Distribution
# ---------------------------
st.subheader("Benign vs Malignant Distribution")
fig, ax = plt.subplots()
sns.countplot(x='target', data=df, ax=ax)
ax.set_xticklabels(['Malignant (0)', 'Benign (1)'])
st.pyplot(fig)

# ---------------------------
# Correlation Heatmap
# ---------------------------
st.subheader("Feature Correlation Heatmap")
fig, ax = plt.subplots(figsize=(10, 6))
sns.heatmap(df.corr(), cmap="coolwarm", ax=ax)
st.pyplot(fig)

# ---------------------------
# Train models
# ---------------------------
X = df.drop('target', axis=1)
y = df['target']

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

models = {
    "Logistic Regression": LogisticRegression(max_iter=5000),
    "Random Forest": RandomForestClassifier(),
    "SVM": SVC(probability=True)
}

results = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    results[name] = accuracy_score(y_test, y_pred)

# ---------------------------
# Model Comparison
# ---------------------------
st.subheader("Model Comparison (Accuracy)")
st.bar_chart(pd.Series(results))

# Pick best model
best_model_name = max(results, key=results.get)
best_model = models[best_model_name]
st.write(f"✅ Best model: **{best_model_name}** with accuracy {results[best_model_name]:.2f}")

# ---------------------------
# Interactive Prediction
# ---------------------------
st.subheader("Try Your Own Prediction")

input_data = []
for feature in cancer.feature_names[:10]:  # show only first 10 features for demo
    value = st.slider(
        feature,
        float(df[feature].min()),
        float(df[feature].max()),
        float(df[feature].mean())
    )
    input_data.append(value)

if st.button("Predict"):
    # Fill missing features with mean if not all shown
    if len(input_data) < X.shape[1]:
        input_data.extend(list(df.mean().values[len(input_data):]))

    input_scaled = scaler.transform([input_data])
    prediction = best_model.predict(input_scaled)[0]
    prob = best_model.predict_proba(input_scaled)[0]

    st.write("### 🩺 Prediction Result:")
    st.write("➡️ **Benign ✅**" if prediction == 1 else "➡️ **Malignant ⚠️**")
    st.write("📊 Probabilities:", {"Malignant": prob[0], "Benign": prob[1]})
