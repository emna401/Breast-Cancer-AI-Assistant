# app.py
# -*- coding: utf-8 -*-

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import io

import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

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
pca_df_2d['target_name'] = pca_df_2d['target'].map({0: 'Malignant', 1: 'Benign'})

pca_3d = PCA(n_components=3)
X_pca_3d = pca_3d.fit_transform(X_train)
pca_df_3d = pd.DataFrame(X_pca_3d, columns=['PCA1','PCA2','PCA3'])
pca_df_3d['target'] = y_train.values
pca_df_3d['target_name'] = pca_df_3d['target'].map({0: 'Malignant', 1: 'Benign'})

# ----------------------------
# Section: Dataset Overview
# ----------------------------
if section == "Dataset Overview":
    st.title("Breast Cancer Dataset Overview")
    st.write(df.head())
    st.write("Shape:", df.shape)
    
    st.write("Target distribution:")
    target_counts = df['target'].value_counts().rename({0: 'Malignant', 1: 'Benign'})
    fig = px.bar(target_counts, 
                 x=target_counts.index, 
                 y=target_counts.values,
                 labels={'x': 'Diagnosis', 'y': 'Count'},
                 title='Target Distribution')
    st.plotly_chart(fig, use_container_width=True)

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

    fig = px.imshow(df.corr(), 
                    aspect="auto", 
                    color_continuous_scale='RdBu_r',
                    title="Feature Correlation Heatmap")
    st.plotly_chart(fig, use_container_width=True)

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

    fig = px.bar(feat_imp[:10], 
                 x=feat_imp[:10].values, 
                 y=feat_imp[:10].index,
                 orientation='h',
                 labels={'x': 'Importance', 'y': 'Feature'},
                 title='Top 10 Important Features')
    st.plotly_chart(fig, use_container_width=True)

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

    top_features = feat_imp[:5].index.tolist()
    df['target_name'] = df['target'].map({0: 'Malignant', 1: 'Benign'})
    
    fig = px.scatter_matrix(df, 
                            dimensions=top_features,
                            color='target_name',
                            title="Pairplot of Top 5 Features",
                            hover_data=df.columns)
    fig.update_traces(diagonal_visible=False)
    st.plotly_chart(fig, use_container_width=True)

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

    fig = px.scatter(pca_df_2d, 
                     x='PCA1', 
                     y='PCA2', 
                     color='target_name',
                     title='2D PCA Visualization',
                     hover_data=['target'])
    st.plotly_chart(fig, use_container_width=True)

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

    fig = px.scatter_3d(pca_df_3d, 
                        x='PCA1', 
                        y='PCA2', 
                        z='PCA3',
                        color='target_name',
                        title='3D PCA Visualization',
                        hover_data=['target'])
    st.plotly_chart(fig, use_container_width=True)

# ----------------------------
# Section: Model Training
# ----------------------------
elif section == "Model Training":
    st.title("Model Performance Metrics")
    models = {"Logistic Regression": lr, "Random Forest": rf, "SVM": svm}

    # Cross-validation results
    cv_results = []
    for name, model in models.items():
        scores = cross_val_score(model, X_scaled, y, cv=5)
        cv_results.append({
            'Model': name,
            'Mean Accuracy': scores.mean(),
            'Std': scores.std()
        })
    
    cv_df = pd.DataFrame(cv_results)
    fig = px.bar(cv_df, 
                 x='Model', 
                 y='Mean Accuracy',
                 error_y='Std',
                 title='Cross-Validation Results (5-fold)')
    st.plotly_chart(fig, use_container_width=True)

    # Confusion Matrix and Classification Report
    st.subheader("Confusion Matrices & Classification Reports")
    
    model_choice = st.selectbox("Select a model to view details:", list(models.keys()))
    
    if model_choice == "Logistic Regression":
        y_pred = y_pred_lr
    elif model_choice == "Random Forest":
        y_pred = y_pred_rf
    else:
        y_pred = y_pred_svm
        
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    fig = px.imshow(cm,
                    labels=dict(x="Predicted", y="Actual", color="Count"),
                    x=['Malignant', 'Benign'],
                    y=['Malignant', 'Benign'],
                    title=f'Confusion Matrix - {model_choice}',
                    text_auto=True)
    st.plotly_chart(fig, use_container_width=True)
    
    # Classification report
    st.write("Classification Report:")
    report = classification_report(y_test, y_pred, output_dict=True)
    report_df = pd.DataFrame(report).transpose()
    st.dataframe(report_df)

# ----------------------------
# Section: Try Your Own Prediction
# ----------------------------
elif section == "Try Your Own Prediction":
    st.title("Try Your Own Prediction")

    # Create two columns for better organization
    col1, col2 = st.columns([2, 1])
    
    with col1:
        input_data = []
        st.write("Enter values for the top 10 most important features:")
        
        # Only show top 10 features for simplicity
        for feature in feat_imp[:10].index:
            value = st.slider(
                f"{feature}", 
                float(df[feature].min()), 
                float(df[feature].max()), 
                float(df[feature].mean()),
                help=f"Range: {df[feature].min():.2f} to {df[feature].max():.2f}"
            )
            input_data.append(value)
            
        # Fill the rest with mean values
        for feature in feat_imp[10:].index:
            input_data.append(float(df[feature].mean()))

    if st.button("Predict"):
        input_scaled = scaler.transform([input_data])
        pred_rf = rf.predict(input_scaled)
        pred_proba = rf.predict_proba(input_scaled)

        with col2:
            st.subheader("Prediction Result")
            if pred_rf[0] == 1:
                st.success("Prediction: Benign (Non-cancerous)")
            else:
                st.error("Prediction: Malignant (Cancerous)")
                
            st.write("Probability:")
            prob_df = pd.DataFrame({
                'Diagnosis': ['Malignant', 'Benign'],
                'Probability': pred_proba[0]
            })
            fig = px.bar(prob_df, x='Diagnosis', y='Probability', 
                         title='Prediction Probability', text_auto='.2%')
            st.plotly_chart(fig, use_container_width=True)

        # Download prediction
        pred_df = pd.DataFrame([input_data], columns=cancer.feature_names)
        pred_df['Prediction'] = "Benign" if pred_rf[0]==1 else "Malignant"
        pred_df['Malignant_Probability'] = pred_proba[0][0]
        pred_df['Benign_Probability'] = pred_proba[0][1]
        
        st.download_button(
            "Download Prediction as CSV", 
            pred_df.to_csv(index=False).encode('utf-8'), 
            file_name='breast_cancer_prediction.csv', 
            mime='text/csv'
        )