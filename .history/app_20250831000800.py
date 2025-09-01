# app.py
# -*- coding: utf-8 -*-
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from mpl_toolkits.mplot3d import Axes3D

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.decomposition import PCA
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

st.set_page_config(layout="wide")
st.title("Breast Cancer Analysis & Prediction App")

# Load dataset
cancer = load_breast_cancer()
df = pd.DataFrame(cancer.data, columns=cancer.feature_names)
df['target'] = cancer.target  # 0=malignant, 1=benign

st.header("Dataset Overview")
st.dataframe(df.head())
st.write("Shape:", df.shape)
st.write(df.describe())

# Distribution plot
st.header("Target Distribution")
fig, ax = plt.subplots()
sns.countplot(x='target', data=df, ax=ax)
ax.set_xticklabels(['Malignant', 'Benign'])
st.pyplot(fig)

# Correlation heatmap
st.header("Correlation Heatmap")
fig, ax = plt.subplots(figsize=(12,8))
sns.heatmap(df.corr(), cmap="coolwarm", ax=ax)
st.pyplot(fig)

# Split features and target
X = df.drop('target', axis=1)
y = df['target']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Standardize
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Train models
st.header("Model Training & Evaluation")

models = {
    "Logistic Regression": LogisticRegression(max_iter=500),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "SVM": SVC(kernel='linear', probability=True)
}

results = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    results[name] = acc
    st.subheader(f"{name}")
    st.write("Accuracy:", acc)
    st.text("Classification Report:\n" + classification_report(y_test, y_pred))
    st.text("Confusion Matrix:\n" + str(confusion_matrix(y_test, y_pred)))

best_model_name = max(results, key=results.get)
st.success(f"Best Model: {best_model_name}")
best_model = models[best_model_name]

# Feature importance (for Random Forest)
st.header("Top 10 Important Features (Random Forest)")
rf = models["Random Forest"]
importances = rf.feature_importances_
feat_imp = pd.Series(importances, index=X.columns).sort_values(ascending=False)
fig, ax = plt.subplots(figsize=(12,6))
sns.barplot(x=feat_imp[:10], y=feat_imp.index[:10], ax=ax)
st.pyplot(fig)

# PCA 2D
st.header("2D PCA Visualization")
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_train)
fig, ax = plt.subplots()
ax.scatter(X_pca[y_train==0,0], X_pca[y_train==0,1], label='Malignant', alpha=0.7)
ax.scatter(X_pca[y_train==1,0], X_pca[y_train==1,1], label='Benign', alpha=0.7)
ax.set_xlabel("PCA Component 1")
ax.set_ylabel("PCA Component 2")
ax.set_title("2D PCA of Breast Cancer Dataset")
ax.legend()
st.pyplot(fig)

# PCA 3D
st.header("3D PCA Visualization")
pca_3d = PCA(n_components=3)
X_pca_3d = pca_3d.fit_transform(X_train)
fig = plt.figure(figsize=(10,8))
ax = fig.add_subplot(111, projection='3d')
ax.scatter(X_pca_3d[y_train==0,0], X_pca_3d[y_train==0,1], X_pca_3d[y_train==0,2], c='r', label='Malignant', alpha=0.7)
ax.scatter(X_pca_3d[y_train==1,0], X_pca_3d[y_train==1,1], X_pca_3d[y_train==1,2], c='b', label='Benign', alpha=0.7)
ax.set_xlabel('PCA 1')
ax.set_ylabel('PCA 2')
ax.set_zlabel('PCA 3')
ax.set_title("3D PCA of Breast Cancer Dataset")
ax.legend()
st.pyplot(fig)

# Pairplot of top 5 features
st.header("Pairplot of Top 5 Features vs Target")
top_features = feat_imp[:5].index.tolist()
top_features.append('target')
sns.set(style="ticks")
pair_fig = sns.pairplot(df[top_features], hue='target', diag_kind='kde', palette='Set2')
st.pyplot(pair_fig)

# Optional: Cross-validation comparison
st.header("Cross-Validation Scores")
for name, model in models.items():
    scores = cross_val_score(model, X, y, cv=5)
    st.write(f"{name}: Mean Accuracy = {scores.mean():.4f}, Std = {scores.std():.4f}")

# Try Your Own Prediction
st.header("Try Your Own Prediction")
input_data = []
for feature in cancer.feature_names:
    value = st.slider(feature, float(df[feature].min()), float(df[feature].max()), float(df[feature].mean()))
    input_data.append(value)

if st.button("Predict"):
    input_scaled = scaler.transform([input_data])
    prediction = best_model.predict(input_scaled)[0]
    prediction_proba = best_model.predict_proba(input_scaled)[0]
    st.write("Prediction:", "Benign ✅" if prediction==1 else "Malignant ⚠️")
    st.write("Probability:", {"Malignant": prediction_proba[0], "Benign": prediction_proba[1]})
