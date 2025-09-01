# app.py
# -*- coding: utf-8 -*-

import streamlit as st
import pandas as pd
import numpy as np
import io
import hashlib
import sqlite3
from datetime import datetime

import plotly.express as px
import plotly.graph_objects as go

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.decomposition import PCA
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, precision_score, recall_score, f1_score, roc_curve, auc
)
from sklearn.calibration import CalibratedClassifierCV

# ----------------------------
# Configuration de la page
# ----------------------------
st.set_page_config(
    layout="wide", 
    page_title="Breast Cancer Prediction App",
    page_icon="🧬",
    initial_sidebar_state="collapsed"
)

# ----------------------------
# Base de données utilisateurs
# ----------------------------
def init_user_database():
    conn = sqlite3.connect('users.db')
    c = conn.cursor()
    c.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            full_name TEXT NOT NULL,
            role TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    
    default_users = [
        ('dr.dupont', 'motdepasse123', 'Dr. Marie Dupont', 'oncologue'),
        ('dr.martin', 'password456', 'Dr. Pierre Martin', 'radiologue'),
        ('inf.leroy', 'secret789', 'Infirmière Sophie Leroy', 'infirmier')
    ]
    
    for username, password, full_name, role in default_users:
        c.execute('SELECT * FROM users WHERE username = ?', (username,))
        if not c.fetchone():
            password_hash = hashlib.sha256(password.encode()).hexdigest()
            c.execute(
                'INSERT INTO users (username, password_hash, full_name, role) VALUES (?, ?, ?, ?)',
                (username, password_hash, full_name, role)
            )
    conn.commit()
    conn.close()

init_user_database()

def verify_user(username, password):
    conn = sqlite3.connect('users.db')
    c = conn.cursor()
    password_hash = hashlib.sha256(password.encode()).hexdigest()
    c.execute('SELECT * FROM users WHERE username = ? AND password_hash = ?', (username, password_hash))
    user = c.fetchone()
    conn.close()
    if user:
        return {'id': user[0], 'username': user[1], 'full_name': user[3], 'role': user[4]}
    return None

# ----------------------------
# États de session
# ----------------------------
if 'authenticated' not in st.session_state:
    st.session_state.authenticated = False
if 'current_user' not in st.session_state:
    st.session_state.current_user = None
if 'patient_history' not in st.session_state:
    st.session_state.patient_history = pd.DataFrame()

# ----------------------------
# Page de login
# ----------------------------
def show_login_page():
    st.title("🧬 Breast Cancer AI Assistant")
    st.markdown("---")
    col1, col2, col3 = st.columns([1,2,1])
    with col2:
        st.subheader("🔐 Authentification Médicale")
        with st.form("login_form"):
            username = st.text_input("Nom d'utilisateur")
            password = st.text_input("Mot de passe", type="password")
            submit = st.form_submit_button("Se connecter")
            if submit:
                user = verify_user(username, password)
                if user:
                    st.session_state.authenticated = True
                    st.session_state.current_user = user
                    st.rerun()
                else:
                    st.error("❌ Identifiants incorrects")

        with st.expander("ℹ️ Comptes de démonstration"):
            st.markdown("""
            | Utilisateur | Mot de passe | Rôle |
            |-------------|--------------|------|
            | dr.dupont   | motdepasse123 | Oncologue |
            | dr.martin   | password456   | Radiologue |
            | inf.leroy   | secret789     | Infirmier |
            """)

# ----------------------------
# Chargement des données
# ----------------------------
@st.cache_data
def load_data():
    cancer = load_breast_cancer()
    df = pd.DataFrame(cancer.data, columns=cancer.feature_names)
    df['target'] = cancer.target
    df['target_name'] = df['target'].map({0:'Malignant', 1:'Benign'})
    return cancer, df

# ----------------------------
# Page principale
# ----------------------------
def show_main_app():
    cancer, df = load_data()
    st.sidebar.title("🧬 Breast Cancer AI Assistant")
    st.sidebar.success(f"Connecté: **{st.session_state.current_user['full_name']}**")
    st.sidebar.info(f"Rôle: **{st.session_state.current_user['role']}**")

    section = st.sidebar.radio("Navigation", [
        "Aperçu des Données", 
        "Analyse Exploratoire", 
        "Performance des Modèles", 
        "Prédiction Personnalisée",
        "Guide d'Utilisation"
    ])

    if st.sidebar.button("🔒 Se déconnecter"):
        st.session_state.authenticated = False
        st.session_state.current_user = None
        st.rerun()

    # Préparation données
    X = df.drop(['target','target_name'], axis=1)
    y = df['target']
    feature_names = X.columns.tolist()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_train,X_test,y_train,y_test = train_test_split(
        X_scaled,y,test_size=0.2,random_state=42,stratify=y
    )

    # Modèles
    lr = LogisticRegression(max_iter=1000, random_state=42)
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    svm = SVC(kernel='linear', probability=True, random_state=42)
    rf.fit(X_train,y_train)
    lr_calibrated = CalibratedClassifierCV(lr,cv=5).fit(X_train,y_train)
    rf_calibrated = CalibratedClassifierCV(rf,cv=5).fit(X_train,y_train)
    svm_calibrated = CalibratedClassifierCV(svm,cv=5).fit(X_train,y_train)
    feat_imp = pd.Series(rf.feature_importances_, index=feature_names).sort_values(ascending=False)

    # PCA
    pca_2d = PCA(n_components=2).fit_transform(X_train)
    pca_df_2d = pd.DataFrame(pca_2d,columns=['PCA1','PCA2'])
    pca_df_2d['target']=y_train.values
    pca_df_2d['target_name']=pca_df_2d['target'].map({0:'Malignant',1:'Benign'})

    # --- Sections ---
    if section=="Aperçu des Données":
        st.title("📊 Aperçu des Données")
        st.dataframe(df.head(10))
        st.metric("Échantillons", df.shape[0])
        st.metric("Caractéristiques", df.shape[1]-2)

    elif section=="Analyse Exploratoire":
        st.title("🔍 Analyse Exploratoire")
        st.subheader("Corrélations")
        corr = df.drop('target_name',axis=1).corr()
        fig = px.imshow(corr,aspect="auto",color_continuous_scale='RdBu_r')
        st.plotly_chart(fig,use_container_width=True)
        excel = io.BytesIO()
        corr.to_excel(excel, engine="openpyxl")
        st.download_button("📥 Télécharger", excel.getvalue(), "correlation.xlsx")

        st.subheader("Top Caractéristiques")
        fig2=px.bar(feat_imp[:10],x=feat_imp[:10].values,y=feat_imp[:10].index,orientation='h')
        st.plotly_chart(fig2,use_container_width=True)

    elif section=="Performance des Modèles":
        st.title("📈 Performance des Modèles")
        models = {
            "Logistic": (lr_calibrated, lr_calibrated.predict(X_test), lr_calibrated.predict_proba(X_test)),
            "RandomForest": (rf_calibrated, rf_calibrated.predict(X_test), rf_calibrated.predict_proba(X_test)),
            "SVM": (svm_calibrated, svm_calibrated.predict(X_test), svm_calibrated.predict_proba(X_test))
        }
        metrics=[]
        for name,(m,y_pred,y_prob) in models.items():
            metrics.append({
                "Modèle":name,
                "Accuracy":accuracy_score(y_test,y_pred),
                "Précision":precision_score(y_test,y_pred),
                "Rappel":recall_score(y_test,y_pred),
                "F1":f1_score(y_test,y_pred)
            })
        st.dataframe(pd.DataFrame(metrics))

    elif section=="Prédiction Personnalisée":
        st.title("🔮 Prédiction Personnalisée")
        # Exemple simplifié (saisie complète conservée dans ton code initial)
        input_vals = [float(df[c].mean()) for c in feature_names]
        input_scaled = scaler.transform([input_vals])
        pred = rf_calibrated.predict(input_scaled)[0]
        proba = rf_calibrated.predict_proba(input_scaled)[0]
        if pred==1:
            st.success(f"Tumeur bénigne (proba {proba[1]:.1%})")
        else:
            st.error(f"Tumeur maligne (proba {proba[0]:.1%})")

    elif section=="Guide d'Utilisation":
        st.title("📖 Guide d'Utilisation")
        st.markdown("Explications d'usage de l'application...")

# ----------------------------
# Main
# ----------------------------
def main():
    if not st.session_state.authenticated:
        show_login_page()
    else:
        show_main_app()

if __name__=="__main__":
    main()
