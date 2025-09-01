import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.decomposition import PCA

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
st.subheader("📊 Dataset Preview")
st.write(df.head())

# ---------------------------
# Target Distribution
# ---------------------------
st.subheader("🎯 Target Distribution")
fig, ax = plt.subplots()
sns.countplot(x='target', data=df, ax=ax, palette="Set2")
ax.set_xticklabels(['Malignant (0)', 'Benign (1)'])
st.pyplot(fig)

# ---------------------------
# Correlation Heatmap
# ---------------------------
st.subheader("🔥 Feature Correlation Heatmap")
fig, ax = plt.subplots(figsize=(12, 6))
sns.heatmap(df.corr(), cmap="coolwarm", ax=ax)
st.pyplot(fig)

# ---------------------------
# PCA Visualization
# ---------------------------
st.subheader("🌀 PCA Visualization (2D)")
X = df.drop('target', axis=1)
y = df['target']
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

fig, ax = plt.subplots()
scatter = ax.scatter(X_pca[:, 0], X_pca[:, 1], c=y, cmap="coolwarm", alpha=0.7)
legend = ax.legend(handles=scatter.legend_elements()[0], labels=["Malignant", "Benign"])
ax.add_artist(legend)
st.pyplot(fig)

# ---------------------------
# Train models
# ---------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

models = {
    "Logistic Regression": LogisticRegression(max_iter=5000),
    "Random Forest": RandomForestClassifier(),
    "SVM": SVC(probability=True)
}

results = {}
reports = {}
conf_matrices = {}

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    results[name] = accuracy_score(y_test, y_pred)
    reports[name] = classification_report(y_test, y_pred, output_dict=True)
    conf_matrices[name] = confusion_matrix(y_test, y_pred)

# ---------------------------
# Model Comparison
# ---------------------------
st.subheader("🏆 Model Accuracy Comparison")
st.bar_chart(pd.Series(results))

best_model_name = max(results, key=results.get)
best_model = models[best_model_name]
st.success(f"✅ Best model: **{best_model_name}** with accuracy {results[best_model_name]:.2f}")

# ---------------------------
# Confusion Matrices
# ---------------------------
st.subheader("🔍 Confusion Matrices")
for name, cm in conf_matrices.items():
    st.write(f"**{name}**")
    fig, ax = plt.subplots()
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    st.pyplot(fig)

# ---------------------------
# Classification Reports
# ---------------------------
st.subheader("📑 Classification Reports")
for name, report in reports.items():
    st.write(f"**{name}**")
    st.json(report)

# ---------------------------
# Interactive Prediction
# ---------------------------
st.subheader("🧪 Try Your Own Prediction")

input_data = []
for feature in cancer.feature_names[:10]:  # sliders for first 10 features
    value = st.slider(
        feature,
        float(df[feature].min()),
        float(df[feature].max()),
        float(df[feature].mean())
    )
    input_data.append(value)

if st.button("Predict"):
    if len(input_data) < X.shape[1]:
        input_data.extend(list(df.mean().values[len(input_data):]))  # fill rest
    
    input_scaled = scaler.transform([input_data])
    prediction = best_model.predict(input_scaled)[0]
    prob = best_model.predict_proba(input_scaled)[0]

    st.write("### 🩺 Prediction Result:")
    st.write("➡️ **Benign ✅**" if prediction == 1 else "➡️ **Malignant ⚠️**")
    st.write("📊 Probabilities:", {"Malignant": prob[0], "Benign": prob[1]})
