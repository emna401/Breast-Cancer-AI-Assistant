import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from mpl_toolkits.mplot3d import Axes3D

# =========================
# Load dataset
# =========================
data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Standardize
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# =========================
# Train Random Forest model
# =========================
clf = RandomForestClassifier(random_state=42, n_estimators=200)
clf.fit(X_train_scaled, y_train)
y_pred = clf.predict(X_test_scaled)

# Feature importances
feature_importances = pd.Series(
    clf.feature_importances_, index=data.feature_names
).sort_values(ascending=False)

# =========================
# Streamlit App
# =========================
st.set_page_config(page_title="Breast Cancer Analysis", layout="wide")

# Sidebar
st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Go to:",
    [
        "Dataset Overview",
        "2D PCA",
        "3D PCA",
        "Top 10 Features",
        "Pairplot (Top 5 Features)",
        "Model Metrics",
    ],
)

# =========================
# Pages
# =========================
if page == "Dataset Overview":
    st.title("Breast Cancer Dataset Overview")
    st.write(f"Dataset shape: {X.shape}")
    st.write("Target classes:", dict(zip(data.target_names, np.bincount(y))))
    st.dataframe(X.head())

elif page == "2D PCA":
    st.title("2D PCA of Breast Cancer Dataset")
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_train_scaled)

    plt.figure(figsize=(6, 4))
    plt.scatter(X_pca[y_train == 0, 0], X_pca[y_train == 0, 1], label="Malignant", alpha=0.7)
    plt.scatter(X_pca[y_train == 1, 0], X_pca[y_train == 1, 1], label="Benign", alpha=0.7)
    plt.xlabel("PCA Component 1")
    plt.ylabel("PCA Component 2")
    plt.legend()
    plt.title("2D PCA")
    st.pyplot(plt)

elif page == "3D PCA":
    st.title("3D PCA of Breast Cancer Dataset")
    pca_3d = PCA(n_components=3)
    X_pca_3d = pca_3d.fit_transform(X_train_scaled)

    fig = plt.figure(figsize=(6, 4))
    ax = fig.add_subplot(111, projection="3d")
    ax.scatter(
        X_pca_3d[y_train == 0, 0],
        X_pca_3d[y_train == 0, 1],
        X_pca_3d[y_train == 0, 2],
        c="r",
        label="Malignant",
        alpha=0.7,
    )
    ax.scatter(
        X_pca_3d[y_train == 1, 0],
        X_pca_3d[y_train == 1, 1],
        X_pca_3d[y_train == 1, 2],
        c="b",
        label="Benign",
        alpha=0.7,
    )
    ax.set_xlabel("PCA 1")
    ax.set_ylabel("PCA 2")
    ax.set_zlabel("PCA 3")
    ax.legend()
    ax.set_title("3D PCA")
    st.pyplot(fig)

elif page == "Top 10 Features":
    st.title("Top 10 Important Features")
    top_features = feature_importances.head(10)

    plt.figure(figsize=(6, 4))
    sns.barplot(x=top_features.values, y=top_features.index, palette="viridis")
    plt.title("Top 10 Feature Importances")
    st.pyplot(plt)

elif page == "Pairplot (Top 5 Features)":
    st.title("Pairplot of Top 5 Features vs Target")
    top5 = feature_importances.head(5).index.tolist()
    df_pair = X[top5].copy()
    df_pair["target"] = y.map({0: "malignant", 1: "benign"})
    sns.set(style="ticks")
    fig = sns.pairplot(df_pair, hue="target", corner=True, diag_kind="kde", plot_kws={"alpha":0.7})
    st.pyplot(fig)

elif page == "Model Metrics":
    st.title("Model Performance Metrics")
    st.write("**Accuracy:**", accuracy_score(y_test, y_pred))
    st.text("Classification Report:\n" + classification_report(y_test, y_pred, target_names=data.target_names))

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(4, 3))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=data.target_names, yticklabels=data.target_names)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix")
    st.pyplot(plt)
