# app.py
# -*- coding: utf-8 -*-

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import io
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

    # ---------------- Correlation Heatmap ----------------
    col1, col2 = st.columns([6,1])
    with col1:
        st.subheader("Correlation Heatmap")
    with col2:
        corr_excel = io.BytesIO()
        pd.DataFrame(df.corr()).to_excel(corr_excel, index=True, engine="openpyxl")
        st.download_button(
            "📥",
            corr_excel.getvalue(),
            file_name="correlation_heatmap.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )

    plt.figure(figsize=(12,8))
    sns.heatmap(df.corr(), cmap="coolwarm")
    st.pyplot(plt)

    # ---------------- Top 10 Important Features ----------------
    col1, col2 = st.columns([6,1])
    with col1:
        st.subheader("Top 10 Important Features")
    with col2:
        feat_excel = io.BytesIO()
        feat_imp[:10].to_frame().to_excel(feat_excel, index=True, engine="openpyxl")
        st.download_button(
            "📥",
            feat_excel.getvalue(),
            file_name="top10_features.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )

    plt.figure(figsize=(12,6))
    sns.barplot(x=feat_imp[:10], y=feat_imp.index[:10])
    st.pyplot(plt)

    # ---------------- Pairplot of Top 5 Features ----------------
    col1, col2 = st.columns([6,1])
    with col1:
        st.subheader("Pairplot of Top 5 Features")
    with col2:
        pair_excel = io.BytesIO()
        df[feat_imp[:5].index.tolist() + ['target']].to_excel(pair_excel, index=False, engine="openpyxl")
        st.download_button(
            "📥",
            pair_excel.getvalue(),
            file_name="pairplot_data.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )

    top_features = feat_imp[:5].index.tolist() + ['target']
    sns.pairplot(df[top_features], hue='target', diag_kind='kde', palette='Set2')
    st.pyplot(plt)

    # ---------------- 2D PCA ----------------
    col1, col2 = st.columns([6,1])
    with col1:
        st.subheader("2D PCA")
    with col2:
        pca2d_excel = io.BytesIO()
        pca_df_2d.to_excel(pca2d_excel, index=False, engine="openpyxl")
        st.download_button(
            "📥",
            pca2d_excel.getvalue(),
            file_name="pca_2d.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )

    plt.figure(figsize=(8,6))
    plt.scatter(X_pca_2d[y_train==0,0], X_pca_2d[y_train==0,1], label='Malignant', alpha=0.7)
    plt.scatter(X_pca_2d[y_train==1,0], X_pca_2d[y_train==1,1], label='Benign', alpha=0.7)
    plt.xlabel('PCA1')
    plt.ylabel('PCA2')
    plt.title('2D PCA')
    plt.legend()
    st.pyplot(plt)

    # ---------------- 3D PCA ----------------
    col1, col2 = st.columns([6,1])
    with col1:
        st.subheader("3D PCA")
    with col2:
        pca3d_excel = io.BytesIO()
        pca_df_3d.to_excel(pca3d_excel, index=False, engine="openpyxl")
        st.download_button(
            "📥",
            pca3d_excel.getvalue(),
            file_name="pca_3d.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )

    fig = plt.figure(figsize=(10,8))
    ax = fig.add_subplot(111, projection='3d')
    ax.scatter(X_pca_3d[y_train==0,0], X_pca_3d[y_train==0,1], X_pca_3d[y_train==0,2], c='r', label='Malignant', alpha=0.7)
    ax.scatter(X_pca_3d[y_train==1,0], X_pca_3d[y_train==1,1], X_pca_3d[y_train==1,2], c='b', label='Benign', alpha=0.7)
    ax.set_xlabel('PCA1')
    ax.set_ylabel('PCA2')
    ax.set_zlabel('PCA3')
    ax.set_title('3D PCA')
    ax.legend()
    st.pyplot(fig)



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
