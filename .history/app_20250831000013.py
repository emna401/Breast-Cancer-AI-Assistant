import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from mpl_toolkits.mplot3d import Axes3D
from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.decomposition import PCA

# ---------------------------
# Load dataset
# ---------------------------
cancer = load_breast_cancer()
df = pd.DataFrame(cancer.data, columns=cancer.feature_names)
df['target'] = cancer.target  # 0=malignant, 1=benign

# Standardize features
X = df.drop('target', axis=1)
y = df['target']
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# Train models
models = {
    "Logistic Regression": LogisticRegression(max_iter=5000),
    "Random Forest": RandomForestClassifier(),
    "SVM": SVC(probability=True)
}
results = {}
feat_imp = None
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    results[name] = accuracy_score(y_test, y_pred)
    if name=="Random Forest":
        feat_imp = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)

best_model_name = max(results, key=results.get)
best_model = models[best_model_name]

# ---------------------------
# Sidebar Navigation
# ---------------------------
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["Accueil", "EDA", "Models", "Prediction"])

# ---------------------------
# Accueil
# ---------------------------
if page=="Accueil":
    st.title("🩺 Breast Cancer Prediction Dashboard")
    st.write("""
    This dashboard replicates the full Colab workflow:
    - Exploratory Data Analysis (EDA)
    - PCA visualization (2D & 3D)
    - Top feature importance
    - Pairplot of top features
    - Model training and comparison
    - Interactive prediction
    """)

# ---------------------------
# EDA
# ---------------------------
if page=="EDA":
    st.subheader("📊 Dataset Preview")
    st.write(df.head())

    st.subheader("🎯 Target Distribution")
    fig, ax = plt.subplots()
    sns.countplot(x='target', data=df, palette="Set2", ax=ax)
    ax.set_xticklabels(['Malignant', 'Benign'])
    st.pyplot(fig)

    st.subheader("🔥 Correlation Heatmap")
    fig, ax = plt.subplots(figsize=(12,6))
    sns.heatmap(df.corr(), cmap="coolwarm", ax=ax)
    st.pyplot(fig)

    st.subheader("🌀 PCA Visualization (2D)")
    pca2 = PCA(n_components=2)
    X_pca2 = pca2.fit_transform(X_scaled)
    fig, ax = plt.subplots()
    scatter = ax.scatter(X_pca2[:,0], X_pca2[:,1], c=y, cmap="coolwarm", alpha=0.7)
    ax.set_xlabel("PCA 1"); ax.set_ylabel("PCA 2"); ax.set_title("2D PCA")
    legend = ax.legend(handles=scatter.legend_elements()[0], labels=["Malignant","Benign"])
    ax.add_artist(legend)
    st.pyplot(fig)

    st.subheader("🌀 PCA Visualization (3D)")
    pca3 = PCA(n_components=3)
    X_pca3 = pca3.fit_transform(X_scaled)
    fig = plt.figure(figsize=(10,8))
    ax = fig.add_subplot(111, projection='3d')
    ax.scatter(X_pca3[y==0,0], X_pca3[y==0,1], X_pca3[y==0,2], c='r', label='Malignant', alpha=0.7)
    ax.scatter(X_pca3[y==1,0], X_pca3[y==1,1], X_pca3[y==1,2], c='b', label='Benign', alpha=0.7)
    ax.set_xlabel('PCA 1'); ax.set_ylabel('PCA 2'); ax.set_zlabel('PCA 3'); ax.set_title("3D PCA")
    ax.legend()
    st.pyplot(fig)

    st.subheader("📊 Top 10 Important Features (Random Forest)")
    fig, ax = plt.subplots(figsize=(10,6))
    sns.barplot(x=feat_imp[:10], y=feat_imp.index[:10], ax=ax)
    ax.set_title("Top 10 Important Features")
    st.pyplot(fig)

    st.subheader("🔗 Pairplot of Top 5 Features")
    top5 = feat_imp[:5].index.tolist()
    top5.append('target')
    sns.set(style='darkgrid', palette='Set2')
    pair_fig = sns.pairplot(df[top5], hue='target', diag_kind='kde')
    pair_fig.fig.suptitle("Pairplot of Top 5 Features vs Target", y=1.02)
    st.pyplot(pair_fig)

# ---------------------------
# Models
# ---------------------------
if page=="Models":
    st.subheader("🏆 Model Accuracy Comparison")
    st.bar_chart(pd.Series(results))

    st.subheader("🔍 Confusion Matrices")
    for name, model in models.items():
        y_pred = model.predict(X_test)
        cm = confusion_matrix(y_test, y_pred)
        st.write(f"**{name}**")
        fig, ax = plt.subplots()
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
        st.pyplot(fig)

    st.subheader("📑 Classification Reports")
    for name, model in models.items():
        y_pred = model.predict(X_test)
        report = classification_report(y_test, y_pred, output_dict=True)
        st.write(f"**{name}**")
        st.json(report)

# ---------------------------
# Prediction
# ---------------------------
if page=="Prediction":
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
        if len(input_data)<X.shape[1]:
            input_data.extend(list(df.mean().values[len(input_data):]))
        input_scaled = scaler.transform([input_data])
        prediction = best_model.predict(input_scaled)[0]
        prob = best_model.predict_proba(input_scaled)[0]
        st.write("### 🩺 Prediction Result:")
        st.write("➡️ **Benign ✅**" if prediction==1 else "➡️ **Malignant ⚠️**")
        st.write("📊 Probabilities:", {"Malignant": prob[0], "Benign": prob[1]})
