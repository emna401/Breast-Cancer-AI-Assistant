import streamlit as st
import pandas as pd
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

import plotly.express as px
import plotly.figure_factory as ff

# ============================
# Sidebar navigation
# ============================
st.sidebar.title("🔎 Navigation")
page = st.sidebar.radio("Aller à :", [
    "🏠 Accueil",
    "📊 Aperçu des données",
    "🔬 PCA (2D / 3D)",
    "📈 Corrélation",
    "🌟 Importance des variables",
    "🔗 Pairplot",
    "🤖 Prédiction & Modèle"
])

# ============================
# Charger dataset
# ============================
data = load_breast_cancer()
df = pd.DataFrame(data.data, columns=data.feature_names)
df["target"] = data.target

X = df.drop("target", axis=1)
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# ============================
# Pages
# ============================

if page == "🏠 Accueil":
    st.title("🏥 Cancer du sein - Dashboard ML")
    st.write("Application interactive Streamlit avec **30 features** : PCA, Pairplots, Heatmaps, Features Importance et Prédictions.")
    st.write("Basé sur le dataset `breast_cancer` de Scikit-learn.")

# ----------------------------
elif page == "📊 Aperçu des données":
    st.header("📊 Aperçu des données")
    st.write(df.head())

# ----------------------------
elif page == "🔬 PCA (2D / 3D)":
    st.header("🔬 Analyse en Composantes Principales (PCA)")

    pca2 = PCA(n_components=2)
    pca2_result = pca2.fit_transform(X)
    pca_df2 = pd.DataFrame(pca2_result, columns=["PCA1", "PCA2"])
    pca_df2["target"] = y

    fig_pca2d = px.scatter(
        pca_df2,
        x="PCA1", y="PCA2",
        color=pca_df2["target"].astype(str),
        title="PCA 2D (interactif)"
    )
    st.plotly_chart(fig_pca2d, use_container_width=True)

    pca3 = PCA(n_components=3)
    pca3_result = pca3.fit_transform(X)
    pca_df3 = pd.DataFrame(pca3_result, columns=["PCA1", "PCA2", "PCA3"])
    pca_df3["target"] = y

    fig_pca3d = px.scatter_3d(
        pca_df3,
        x="PCA1", y="PCA2", z="PCA3",
        color=pca_df3["target"].astype(str),
        title="PCA 3D (interactif)"
    )
    st.plotly_chart(fig_pca3d, use_container_width=True)

# ----------------------------
elif page == "📈 Corrélation":
    st.header("📈 Matrice de corrélation")
    corr = df.corr()

    fig_corr = ff.create_annotated_heatmap(
        z=corr.values,
        x=list(corr.columns),
        y=list(corr.index),
        annotation_text=corr.round(2).values,
        colorscale="Viridis",
        showscale=True
    )
    fig_corr.update_layout(title="Matrice de Corrélation (interactive)")
    st.plotly_chart(fig_corr, use_container_width=True)

# ----------------------------
elif page == "🌟 Importance des variables":
    st.header("🌟 Importance des variables (Random Forest)")
    importances = model.feature_importances_
    features = X.columns

    fig_feat = px.bar(
        x=features,
        y=importances,
        title="Importance des variables",
        labels={"x": "Features", "y": "Importance"}
    )
    fig_feat.update_xaxes(tickangle=45)
    st.plotly_chart(fig_feat, use_container_width=True)

# ----------------------------
elif page == "🔗 Pairplot":
    st.header("🔗 Pairplot interactif")
    fig_pair = px.scatter_matrix(
        df,
        dimensions=X.columns[:5],  # prend les 5 premières features sinon trop lourd
        color=df["target"].astype(str)
    )
    fig_pair.update_layout(title="Pairplot interactif")
    st.plotly_chart(fig_pair, use_container_width=True)

# ----------------------------
elif page == "🤖 Prédiction & Modèle":
    st.header("🤖 Évaluation du modèle")
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    st.metric("Accuracy", f"{acc:.2f}")

    st.subheader("📋 Rapport de classification")
    st.text(classification_report(y_test, y_pred))

    st.subheader("🔍 Matrice de confusion")
    cm = confusion_matrix(y_test, y_pred)
    cm_df = pd.DataFrame(cm, index=data.target_names, columns=data.target_names)

    fig_cm = px.imshow(
        cm_df,
        text_auto=True,
        color_continuous_scale="Blues",
        title="Matrice de confusion"
    )
    st.plotly_chart(fig_cm, use_container_width=True)

    st.subheader("🔮 Faire une prédiction manuelle")
    inputs = []
    for col in X.columns:
        val = st.number_input(f"{col}", float(X[col].min()), float(X[col].max()), float(X[col].mean()))
        inputs.append(val)

    if st.button("Prédire"):
        pred = model.predict([inputs])[0]
        st.success(f"Résultat : **{data.target_names[pred]}**")
