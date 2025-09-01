# app.py
import streamlit as st
import pandas as pd
import numpy as np

# ML libraries
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.decomposition import PCA
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# Plotly for interactive plots
import plotly.express as px
import plotly.graph_objects as go

st.title("Breast Cancer Prediction and Analysis App")

# ===========================
# 1️⃣ Load dataset
# ===========================
cancer = load_breast_cancer()
df = pd.DataFrame(cancer.data, columns=cancer.feature_names)
df['target'] = cancer.target  # 0=malignant, 1=benign

st.subheader("Dataset Overview")
st.write(df.head())

# ===========================
# 2️⃣ Split and scale data
# ===========================
X = df.drop('target', axis=1)
y = df['target']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ===========================
# 3️⃣ Train models
# ===========================
lr = LogisticRegression(max_iter=500)
rf = RandomForestClassifier(n_estimators=100, random_state=42)
svm = SVC(kernel='linear', probability=True)

lr.fit(X_train_scaled, y_train)
rf.fit(X_train_scaled, y_train)
svm.fit(X_train_scaled, y_train)

# Predictions
y_pred_lr = lr.predict(X_test_scaled)
y_pred_rf = rf.predict(X_test_scaled)
y_pred_svm = svm.predict(X_test_scaled)

st.subheader("Model Performance on Test Set")
st.write("**Logistic Regression Accuracy:**", accuracy_score(y_test, y_pred_lr))
st.write("**Random Forest Accuracy:**", accuracy_score(y_test, y_pred_rf))
st.write("**SVM Accuracy:**", accuracy_score(y_test, y_pred_svm))

# ===========================
# 4️⃣ Feature Importances
# ===========================
importances = rf.feature_importances_
feat_imp = pd.Series(importances, index=X.columns).sort_values(ascending=False)

st.subheader("Top 10 Important Features (Random Forest)")
top_features = feat_imp[:10].index
top_values = feat_imp[:10].values
fig_imp = go.Figure([go.Bar(x=top_values, y=top_features, orientation='h')])
fig_imp.update_layout(xaxis_title="Importance", yaxis_title="Feature")
st.plotly_chart(fig_imp, use_container_width=True)

# ===========================
# 5️⃣ PCA Visualization
# ===========================
# 2D PCA
pca_2d = PCA(n_components=2)
X_pca_2d = pca_2d.fit_transform(X_train_scaled)
pca_df_2d = pd.DataFrame(X_pca_2d, columns=["PCA1", "PCA2"])
pca_df_2d["target"] = y_train.values
pca_df_2d["target_label"] = pca_df_2d["target"].map({0:"Malignant", 1:"Benign"})

st.subheader("2D PCA")
fig2d = px.scatter(pca_df_2d, x="PCA1", y="PCA2", color="target_label",
                   hover_data=["PCA1","PCA2"])
st.plotly_chart(fig2d, use_container_width=True)

# 3D PCA
pca_3d = PCA(n_components=3)
X_pca_3d = pca_3d.fit_transform(X_train_scaled)
pca_df_3d = pd.DataFrame(X_pca_3d, columns=["PCA1","PCA2","PCA3"])
pca_df_3d["target"] = y_train.values
pca_df_3d["target_label"] = pca_df_3d["target"].map({0:"Malignant",1:"Benign"})

st.subheader("3D PCA")
fig3d = px.scatter_3d(pca_df_3d, x="PCA1", y="PCA2", z="PCA3", color="target_label",
                      hover_data=["PCA1","PCA2","PCA3"])
st.plotly_chart(fig3d, use_container_width=True)

# ===========================
# 6️⃣ Pairplot of Top 5 Features
# ===========================
top5_features = feat_imp[:5].index
scatter_df = df[top5_features.tolist() + ["target"]].copy()
scatter_df["target_label"] = scatter_df["target"].map({0:"Malignant",1:"Benign"})

st.subheader("Pairplot of Top 5 Features")
fig_pair = px.scatter_matrix(scatter_df, dimensions=top5_features, color="target_label", height=800)
st.plotly_chart(fig_pair, use_container_width=True)

# ===========================
# 7️⃣ Try Your Own Prediction
# ===========================
st.subheader("Try Your Own Prediction")

input_data = []
for feature in cancer.feature_names:
    value = st.slider(f"{feature}", float(df[feature].min()), float(df[feature].max()), float(df[feature].mean()))
    input_data.append(value)

input_scaled = scaler.transform([input_data])
pred_rf = rf.predict(input_scaled)
pred_proba_rf = rf.predict_proba(input_scaled)

st.write("**Prediction:**", "Benign" if pred_rf[0]==1 else "Malignant")
st.write("**Probability:**", pred_proba_rf)
