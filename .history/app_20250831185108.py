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

st.set_page_config(layout="wide", page_title="Breast Cancer Prediction App")

# Load dataset
cancer = load_breast_cancer()
df = pd.DataFrame(cancer.data, columns=cancer.feature_names)
df['target'] = cancer.target  # 0=malignant, 1=benign

# Sidebar navigation
st.sidebar.title("Navigation")
section = st.sidebar.radio("Go to", ["Dataset Overview", "EDA & Visualizations", "Model Training", "Try Your Own Prediction"])

# Standardize features for modeling
X = df.drop('target', axis=1)
y = df['target']
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# Train models
lr = LogisticRegression(max_iter=500)
rf = RandomForestClassifier(n_estimators=100, random_state=42)
svm = SVC(kernel='linear', probability=True)

lr.fit(X_train, y_train)
rf.fit(X_train, y_train)
svm.fit(X_train, y_train)

y_pred_lr = lr.predict(X_test)
y_pred_rf = rf.predict(X_test)
y_pred_svm = svm.predict(X_test)

# Feature importance
feat_imp = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)

# PCA
pca_2d = PCA(n_components=2)
X_pca_2d = pca_2d.fit_transform(X_train)
pca_df_2d = pd.DataFrame(X_pca_2d, columns=['PCA1','PCA2'])
pca_df_2d['target'] = y_train.values

pca_3d = PCA(n_components=3)
X_pca_3d = pca_3d.fit_transform(X_train)
pca_df_3d = pd.DataFrame(X_pca_3d, columns=['PCA1','PCA2','PCA3'])
pca_df_3d['target'] = y_train.values

# ----------------------------
# Section: Dataset Overview
# ----------------------------
if section == "Dataset Overview":
    st.title("Breast Cancer Dataset Overview")
    st.write(df.head())
    st.write("Shape:", df.shape)
    st.write("Target distribution:")
    st.bar_chart(df['target'].value_counts())

# ----------------------------
# Section: EDA & Visualizations
# ----------------------------
elif section == "EDA & Visualizations":
    st.title("Exploratory Data Analysis & Visualizations")

    # ... (your other plots)

    # ✅ Fix target labels before saving
    pca_df_2d['target'] = pca_df_2d['target'].map({0: "Malignant", 1: "Benign"})
    pca_df_3d['target'] = pca_df_3d['target'].map({0: "Malignant", 1: "Benign"})

    # Download buttons with proper headers & labels
    st.subheader("Download PCA Data")
    st.download_button(
        "Download 2D PCA CSV",
        pca_df_2d.to_csv(index=False).encode('utf-8'),
        file_name='pca_2d.csv',
        mime='text/csv'
    )
    st.download_button(
        "Download 3D PCA CSV",
        pca_df_3d.to_csv(index=False).encode('utf-8'),
        file_name='pca_3d.csv',
        mime='text/csv'
    )


# ----------------------------
# Section: Model Training
# ----------------------------
elif section == "Model Training":
    st.title("Model Performance Metrics")
    models = {"Logistic Regression": lr, "Random Forest": rf, "SVM": svm}

    for name, model in models.items():
        scores = cross_val_score(model, X_scaled, y, cv=5)
        st.write(f"**{name}:** Mean Accuracy = {scores.mean():.4f}, Std = {scores.std():.4f}")

    st.subheader("Confusion Matrices & Classification Reports")
    st.write("Random Forest Example:")
    st.write("Confusion Matrix:")
    st.write(confusion_matrix(y_test, y_pred_rf))
    st.write("Classification Report:")
    st.text(classification_report(y_test, y_pred_rf))

# ----------------------------
# Section: Try Your Own Prediction
# ----------------------------
elif section == "Try Your Own Prediction":
    st.title("Try Your Own Prediction")

    input_data = []
    st.write("Enter values for all 30 features:")
    for feature in cancer.feature_names:
        value = st.slider(f"{feature}", float(df[feature].min()), float(df[feature].max()), float(df[feature].mean()))
        input_data.append(value)

    if st.button("Predict"):
        input_scaled = scaler.transform([input_data])
        pred_rf = rf.predict(input_scaled)
        pred_proba = rf.predict_proba(input_scaled)

        st.write("Prediction:", "Benign" if pred_rf[0]==1 else "Malignant")
        st.write("Probability:", pred_proba)

        # Download prediction
        pred_df = pd.DataFrame([input_data], columns=cancer.feature_names)
        pred_df['Prediction'] = "Benign" if pred_rf[0]==1 else "Malignant"
        st.download_button("Download Prediction as CSV", pred_df.to_csv(index=False).encode('utf-8'), file_name='breast_cancer_prediction.csv', mime='text/csv')
