# app.py
# -*- coding: utf-8 -*-

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import io
import base64
from datetime import datetime
import sqlite3
import hashlib
import tempfile
import os

import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, cross_val_score, learning_curve
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.decomposition import PCA
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score, roc_curve, auc
from sklearn.calibration import calibration_curve, CalibratedClassifierCV
from sklearn.inspection import permutation_importance

# Configuration de la page
st.set_page_config(
    layout="wide", 
    page_title="Breast Cancer Prediction App",
    page_icon="🧬",
    initial_sidebar_state="collapsed"  # Cacher la sidebar initialement
)

# Fonctions utilitaires pour le téléchargement
def get_table_download_link(df, filename="data.csv", text="Télécharger le tableau"):
    """Génère un lien pour télécharger un DataFrame en CSV"""
    csv = df.to_csv(index=False, encoding='utf-8-sig')
    b64 = base64.b64encode(csv.encode('utf-8-sig')).decode()
    href = f'<a href="data:file/csv;base64,{b64}" download="{filename}">{text}</a>'
    return href

def get_excel_download_link(df, filename="data.xlsx", text="Télécharger en Excel"):
    """Génère un lien pour télécharger un DataFrame en Excel"""
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine='openpyxl') as writer:
        df.to_excel(writer, index=False, sheet_name='Data')
    excel_data = output.getvalue()
    b64 = base64.b64encode(excel_data).decode()
    href = f'<a href="data:application/vnd.openxmlformats-officedocument.spreadsheetml.sheet;base64,{b64}" download="{filename}">{text}</a>'
    return href

def get_plot_download_link(fig, filename="plot.png", text="Télécharger le graphique"):
    """Génère un lien pour télécharger un graphique Plotly"""
    img_bytes = fig.to_image(format="png", scale=2)
    b64 = base64.b64encode(img_bytes).decode()
    href = f'<a href="data:image/png;base64,{b64}" download="{filename}">{text}</a>'
    return href

def get_matplotlib_download_link(fig, filename="plot.png", text="Télécharger le graphique"):
    """Génère un lien pour télécharger un graphique matplotlib"""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=300, bbox_inches="tight")
    buf.seek(0)
    b64 = base64.b64encode(buf.getvalue()).decode()
    href = f'<a href="data:image/png;base64,{b64}" download="{filename}">{text}</a>'
    return href

# Initialisation de la base de données utilisateurs
def init_user_database():
    conn = sqlite3.connect('users.db')
    c = conn.cursor()
    
    # Création de la table utilisateurs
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
    
    # Insertion d'utilisateurs par défaut
    default_users = [
        ('dr.dupont', 'motdepasse123', 'Dr. Marie Dupont', 'oncologue'),
        ('dr.martin', 'password456', 'Dr. Pierre Martin', 'radiologue'),
        ('inf.leroy', 'secret789', 'Infirmière Sophie Leroy', 'infirmier')
    ]
    
    for username, password, full_name, role in default_users:
        # Vérifier si l'utilisateur existe déjà
        c.execute('SELECT * FROM users WHERE username = ?', (username,))
        if not c.fetchone():
            password_hash = hashlib.sha256(password.encode()).hexdigest()
            c.execute('INSERT INTO users (username, password_hash, full_name, role) VALUES (?, ?, ?, ?)',
                     (username, password_hash, full_name, role))
    
    conn.commit()
    conn.close()

# Initialisation de la base de données
init_user_database()

# Fonction de vérification des identifiants
def verify_user(username, password):
    conn = sqlite3.connect('users.db')
    c = conn.cursor()
    
    password_hash = hashlib.sha256(password.encode()).hexdigest()
    c.execute('SELECT * FROM users WHERE username = ? AND password_hash = ?', (username, password_hash))
    user = c.fetchone()
    
    conn.close()
    
    if user:
        return {
            'id': user[0],
            'username': user[1],
            'full_name': user[3],
            'role': user[4]
        }
    return None

# Initialisation de l'état de session
if 'authenticated' not in st.session_state:
    st.session_state.authenticated = False

if 'current_user' not in st.session_state:
    st.session_state.current_user = None

if 'patient_history' not in st.session_state:
    st.session_state.patient_history = pd.DataFrame()

# Page d'authentification
def show_login_page():
    st.title("🧬 Breast Cancer AI Assistant")
    st.markdown("---")
    
    # Centrer le formulaire de connexion
    col1, col2, col3 = st.columns([1, 2, 1])
    
    with col2:
        st.subheader("🔐 Authentification Médicale")
        
        with st.form("login_form"):
            username = st.text_input("**Nom d'utilisateur**", placeholder="Entrez votre nom d'utilisateur")
            password = st.text_input("**Mot de passe**", type="password", placeholder="Entrez votre mot de passe")
            submit_button = st.form_submit_button("**Se connecter**")
            
            if submit_button:
                if not username or not password:
                    st.error("Veuillez remplir tous les champs")
                else:
                    user = verify_user(username, password)
                    if user:
                        st.session_state.authenticated = True
                        st.session_state.current_user = user
                        st.rerun()
                    else:
                        st.error("❌ Identifiants incorrects")
        
        # Informations sur les comptes de démonstration
        with st.expander("ℹ️ Comptes de démonstration"):
            st.markdown("""
            **Comptes disponibles pour tester l'application:**
            
            | Nom d'utilisateur | Mot de passe | Rôle |
            |-------------------|--------------|------|
            | dr.dupont         | motdepasse123 | Oncologue |
            | dr.martin         | password456   | Radiologue |
            | inf.leroy         | secret789     | Infirmier |
            """)
        
        st.markdown("---")
        st.warning("""
        **⚠️ Avertissement important:**  
        Cette application est réservée aux professionnels de santé qualifiés.  
        Les données médicales sont sensibles et confidentielles.
        """)

# Chargement des données (seulement après authentification)
@st.cache_data
def load_data():
    cancer = load_breast_cancer()
    df = pd.DataFrame(cancer.data, columns=cancer.feature_names)
    df['target'] = cancer.target  # 0=malignant, 1=benign
    df['target_name'] = df['target'].map({0: 'Malignant', 1: 'Benign'})
    return cancer, df

# Page principale de l'application
def show_main_app():
    # Charger les données après authentification
    cancer, df = load_data()
    
    # Configuration de la sidebar principale
    st.sidebar.title("🧬 Breast Cancer AI Assistant")
    
    
    # Informations utilisateur
    st.sidebar.success(f"Connecté en tant que: **{st.session_state.current_user['full_name']}**")
    st.sidebar.info(f"Rôle: **{st.session_state.current_user['role']}**")
    
    # Navigation principale
    section = st.sidebar.radio("**Navigation**", [
        "Aperçu des Données", 
        "Analyse Exploratoire", 
        "Performance des Modèles", 
        "Prédiction Personnalisée",
        "Guide d'Utilisation"
    ])
    
    st.sidebar.markdown("---")
    st.sidebar.info("""
    **📋 Avertissement Important**:  
    Cet outil est un assistant décisionnel et ne remplace pas 
    le diagnostic d'un professionnel de santé qualifié.
    """)
    
    if st.sidebar.button("🔒 Se déconnecter"):
        st.session_state.authenticated = False
        st.session_state.current_user = None
        st.rerun()
    
    # Préparation des données
    X = df.drop(['target', 'target_name'], axis=1)
    y = df['target']
    feature_names = X.columns.tolist()

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )

    # Entraînement des modèles avec calibration
    lr = LogisticRegression(max_iter=1000, random_state=42)
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    svm = SVC(kernel='linear', probability=True, random_state=42)

    # Entraîner d'abord les modèles non calibrés pour obtenir les feature importances
    rf.fit(X_train, y_train)  # CORRECTION: Ajouter cette ligne
    
    # Calibration des modèles
    lr_calibrated = CalibratedClassifierCV(lr, cv=5)
    rf_calibrated = CalibratedClassifierCV(rf, cv=5)
    svm_calibrated = CalibratedClassifierCV(svm, cv=5)

    lr_calibrated.fit(X_train, y_train)
    rf_calibrated.fit(X_train, y_train)
    svm_calibrated.fit(X_train, y_train)

    # Prédictions
    y_pred_lr = lr_calibrated.predict(X_test)
    y_pred_rf = rf_calibrated.predict(X_test)
    y_pred_svm = svm_calibrated.predict(X_test)

    y_proba_lr = lr_calibrated.predict_proba(X_test)
    y_proba_rf = rf_calibrated.predict_proba(X_test)
    y_proba_svm = svm_calibrated.predict_proba(X_test)

    # Importance des caractéristiques - CORRECTION: Utiliser le modèle rf déjà entraîné
    feat_imp = pd.Series(rf.feature_importances_, index=feature_names).sort_values(ascending=False)

    # Analyse PCA
    pca_2d = PCA(n_components=2)
    X_pca_2d = pca_2d.fit_transform(X_train)
    pca_df_2d = pd.DataFrame(X_pca_2d, columns=['PCA1', 'PCA2'])
    pca_df_2d['target'] = y_train.values
    pca_df_2d['target_name'] = pca_df_2d['target'].map({0: 'Malignant', 1: 'Benign'})

    pca_3d = PCA(n_components=3)
    X_pca_3d = pca_3d.fit_transform(X_train)
    pca_df_3d = pd.DataFrame(X_pca_3d, columns=['PCA1', 'PCA2', 'PCA3'])
    pca_df_3d['target'] = y_train.values
    pca_df_3d['target_name'] = pca_df_3d['target'].map({0: 'Malignant', 1: 'Benign'})

    # Fonction pour l'interprétation clinique
    def provide_clinical_interpretation(prediction, probabilities, feature_values):
        interpretation = ""
        
        if prediction == 1:
            interpretation += "## 🔍 Résultat: Tumeur Bénigne\n"
            interpretation += f"- **Probabilité de bénignité**: {probabilities[1]:.1%}\n"
            interpretation += "- **Recommandation**: Surveillance standard recommandée\n"
        else:
            interpretation += "## ⚠️ Résultat: Tumeur Maligne\n"
            interpretation += f"- **Probabilité de malignité**: {probabilities[0]:.1%}\n"
            interpretation += "- **Recommandation**: Consultation oncologique urgente\n"
        
        # Insights basés sur les valeurs des caractéristiques
        if feature_values.get('worst radius', 0) > 17:
            interpretation += "- 📏 **Taille cellulaire élevée** détectée (valeur préoccupante)\n"
        if feature_values.get('worst concave points', 0) > 0.15:
            interpretation += "- 🔺 **Forme cellulaire irrégulière** observée\n"
        if feature_values.get('mean smoothness', 0) > 0.1:
            interpretation += "- 🔍 **Texture cellulaire anormale** notée\n"
        
        interpretation += "\n**⚠️ Avertissement**: Cette analyse doit être confirmée par un oncologue."
        return interpretation

    # Fonction pour générer un rapport PDF
    def generate_medical_report(patient_data, prediction, probabilities, features):
        report = f"""
        RAPPORT D'ANALYSE - SYSTÈME D'AIDE AU DIAGNOSTIC
        Date: {datetime.now().strftime('%Y-%m-%d %H:%M')}
        Patient ID: {patient_data.get('id', 'N/A')}
        Médecin: {st.session_state.current_user['full_name']}
        
        RÉSULTATS:
        - Prédiction: {'Bénigne' if prediction == 1 else 'Maligne'}
        - Probabilité de malignité: {probabilities[0]:.1%}
        - Probabilité de bénignité: {probabilities[1]:.1%}
        
        CARACTÉRISTIQUES CLINIQUES NOTABLES:
        - Taille cellulaire (worst radius): {features.get('worst radius', 0):.2f}
        - Forme cellulaire (worst concave points): {features.get('worst concave points', 0):.3f}
        - Texture cellulaire (mean smoothness): {features.get('mean smoothness', 0):.3f}
        
        RECOMMANDATIONS:
        {'Surveillance standard recommandée' if prediction == 1 else 'Consultation oncologique urgente'}
        
        AVERTISSEMENTS:
        - Ce rapport ne constitue pas un diagnóstico médical définitif
        - Les résultats doivent être interprétés par un oncologue qualifié
        - Des examens complémentaires peuvent être nécessaires
        
        Signé: {st.session_state.current_user['full_name']} ({st.session_state.current_user['role']})
        """
        return report

    # ----------------------------
    # Section: Aperçu des Données
    # ----------------------------
    if section == "Aperçu des Données":
        st.title("📊 Aperçu des Données sur le Cancer du Sein")
        
        col1, col2 = st.columns([2, 1])
        with col1:
            st.subheader("Jeu de données complet")
            st.dataframe(df.head(10), use_container_width=True)
            
            # Boutons de téléchargement pour le tableau
            col_dl1, col_dl2 = st.columns(2)
            with col_dl1:
                st.markdown(get_table_download_link(df.head(10), "donnees_echantillon.csv", "📥 Télécharger l'échantillon CSV"), unsafe_allow_html=True)
            with col_dl2:
                st.markdown(get_excel_download_link(df.head(10), "donnees_echantillon.xlsx", "📊 Télécharger l'échantillon Excel"), unsafe_allow_html=True)
        
        with col2:
            st.subheader("Informations générales")
            st.metric("Nombre d'échantillons", df.shape[0])
            st.metric("Nombre de caractéristiques", df.shape[1] - 2)
            st.metric("Tumeurs malignes", df[df['target'] == 0].shape[0])
            st.metric("Tumeurs bénignes", df[df['target'] == 1].shape[0])
            
            # Téléchargement des statistiques
            stats_df = pd.DataFrame({
                'Statistique': ['Nombre d\'échantillons', 'Nombre de caractéristiques', 'Tumeurs malignes', 'Tumeurs bénignes'],
                'Valeur': [df.shape[0], df.shape[1] - 2, df[df['target'] == 0].shape[0], df[df['target'] == 1].shape[0]]
            })
            st.markdown(get_excel_download_link(stats_df, "statistiques_generales.xlsx", "📊 Télécharger les statistiques"), unsafe_allow_html=True)
        
        st.subheader("Distribution des diagnostics")
        target_counts = df['target_name'].value_counts()
        fig = px.pie(
            values=target_counts.values, 
            names=target_counts.index,
            title='Répartition des Diagnostics',
            color=target_counts.index,
            color_discrete_map={'Malignant': 'red', 'Benign': 'green'}
        )
        st.plotly_chart(fig, use_container_width=True)
        
        # Bouton de téléchargement pour le graphique
        st.markdown(get_plot_download_link(fig, "distribution_diagnostics.png", "📷 Télécharger le graphique"), unsafe_allow_html=True)
        
        st.subheader("Statistiques descriptives")
        desc_df = df.describe()
        st.dataframe(desc_df, use_container_width=True)
        
        # Boutons de téléchargement pour les statistiques descriptives
        col_dl1, col_dl2 = st.columns(2)
        with col_dl1:
            st.markdown(get_table_download_link(desc_df, "statistiques_descriptives.csv", "📥 Télécharger les statistiques CSV"), unsafe_allow_html=True)
        with col_dl2:
            st.markdown(get_excel_download_link(desc_df, "statistiques_descriptives.xlsx", "📊 Télécharger les statistiques Excel"), unsafe_allow_html=True)

    # ----------------------------
    # Section: Analyse Exploratoire
    # ----------------------------
    elif section == "Analyse Exploratoire":
        st.title("🔍 Analyse Exploratoire des Données")
        
        tab1, tab2, tab3, tab4, tab5 = st.tabs([
            "Corrélations", "Importance des Caractéristiques", 
            "Analyse Multivariée", "Analyse PCA", "Distribution des Variables"
        ])
        
        with tab1:
            st.subheader("Matrice de Corrélation")
            
            # CORRECTION: Utiliser uniquement les colonnes numériques pour la corrélation
            numeric_df = df.drop(['target_name'], axis=1)
            corr_matrix = numeric_df.corr()
            
            fig = px.imshow(
                corr_matrix, 
                aspect="auto", 
                color_continuous_scale='RdBu_r',
                title="Matrice de Corrélation des Caractéristiques"
            )
            st.plotly_chart(fig, use_container_width=True)
            
            # Boutons de téléchargement
            col_dl1, col_dl2, col_dl3 = st.columns(3)
            with col_dl1:
                st.markdown(get_plot_download_link(fig, "matrice_correlation.png", "📷 Télécharger le graphique"), unsafe_allow_html=True)
            with col_dl2:
                st.markdown(get_table_download_link(pd.DataFrame(corr_matrix), "matrice_correlation.csv", "📥 Télécharger la matrice CSV"), unsafe_allow_html=True)
            with col_dl3:
                st.markdown(get_excel_download_link(pd.DataFrame(corr_matrix), "matrice_correlation.xlsx", "📊 Télécharger la matrice Excel"), unsafe_allow_html=True)
        
        with tab2:
            st.subheader("Top 10 des Caractéristiques Importantes")
            feat_imp_df = pd.DataFrame({
                'Caractéristique': feat_imp[:10].index,
                'Importance': feat_imp[:10].values
            })
            
            fig = px.bar(
                feat_imp_df, 
                x='Importance', 
                y='Caractéristique',
                orientation='h',
                labels={'x': 'Importance', 'y': 'Caractéristique'},
                title='Top 10 des Caractéristiques les Plus Importantes'
            )
            st.plotly_chart(fig, use_container_width=True)
            
            # Boutons de téléchargement
            col_dl1, col_dl2, col_dl3 = st.columns(3)
            with col_dl1:
                st.markdown(get_plot_download_link(fig, "importance_caracteristiques.png", "📷 Télécharger le graphique"), unsafe_allow_html=True)
            with col_dl2:
                st.markdown(get_table_download_link(feat_imp_df, "importance_caracteristiques.csv", "📥 Télécharger les données CSV"), unsafe_allow_html=True)
            with col_dl3:
                st.markdown(get_excel_download_link(feat_imp_df, "importance_caracteristiques.xlsx", "📊 Télécharger les données Excel"), unsafe_allow_html=True)
            
            # Explication des caractéristiques importantes
            with st.expander("📋 Explication des caractéristiques"):
                st.markdown("""
                - **worst radius**: Le plus grand rayon observé dans les cellules tumorales
                - **worst perimeter**: Le plus grand périmètre observé
                - **worst area**: La plus grande surface observée
                - **mean concave points**: Nombre moyen de points concaves
                - **worst concave points**: Le plus grand nombre de points concaves observés
                """)
            
        with tab3:
            st.subheader("Analyse Multivariée (Top 5 Caractéristiques)")
            top_features = feat_imp[:5].index.tolist()
            
            fig = px.scatter_matrix(
                df, 
                dimensions=top_features,
                color='target_name',
                title="Analyse des Relations entre les Caractéristiques Principales",
                hover_data=df.columns,
                color_discrete_map={'Malignant': 'red', 'Benign': 'green'}
            )
            fig.update_traces(diagonal_visible=False)
            st.plotly_chart(fig, use_container_width=True)
            
            # Bouton de téléchargement pour le graphique
            st.markdown(get_plot_download_link(fig, "analyse_multivariee.png", "📷 Télécharger le graphique"), unsafe_allow_html=True)
        
        with tab4:
            st.subheader("Analyse en Composantes Principales (PCA)")
            
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("**Visualisation 2D**")
                fig_2d = px.scatter(
                    pca_df_2d, 
                    x='PCA1', 
                    y='PCA2', 
                    color='target_name',
                    title='Projection 2D des Données (PCA)',
                    hover_data=['target'],
                    color_discrete_map={'Malignant': 'red', 'Benign': 'green'}
                )
                st.plotly_chart(fig_2d, use_container_width=True)
                
                # Bouton de téléchargement pour le graphique 2D
                st.markdown(get_plot_download_link(fig_2d, "pca_2d.png", "📷 Télécharger le graphique 2D"), unsafe_allow_html=True)
            
            with col2:
                st.markdown("**Visualisation 3D**")
                fig_3d = px.scatter_3d(
                    pca_df_3d, 
                    x='PCA1', 
                    y='PCA2', 
                    z='PCA3',
                    color='target_name',
                    title='Projection 3D des Données (PCA)',
                    hover_data=['target'],
                    color_discrete_map={'Malignant': 'red', 'Benign': 'green'}
                )
                st.plotly_chart(fig_3d, use_container_width=True)
                
                # Bouton de téléchargement pour le graphique 3D
                st.markdown(get_plot_download_link(fig_3d, "pca_3d.png", "📷 Télécharger le graphique 3D"), unsafe_allow_html=True)
            
            # Téléchargement des données PCA
            col_dl1, col_dl2 = st.columns(2)
            with col_dl1:
                st.markdown(get_table_download_link(pca_df_2d, "pca_2d.csv", "📥 Télécharger les données PCA 2D"), unsafe_allow_html=True)
            with col_dl2:
                st.markdown(get_table_download_link(pca_df_3d, "pca_3d.csv", "📥 Télécharger les données PCA 3D"), unsafe_allow_html=True)
            
            st.info("""
            **À propos de l'ACP**: L'Analyse en Composantes Principales permet de visualiser 
            les données dans un espace réduit tout en conservant au maximum leur variabilité.
            """)
        
        with tab5:
            st.subheader("Distribution des Caractéristiques")
            selected_feature = st.selectbox("Sélectionnez une caractéristique", feature_names)
            
            fig = px.histogram(
                df, 
                x=selected_feature, 
                color='target_name',
                marginal="box",
                title=f"Distribution de {selected_feature}",
                color_discrete_map={'Malignant': 'red', 'Benign': 'green'}
            )
            st.plotly_chart(fig, use_container_width=True)
            
            # Boutons de téléchargement
            col_dl1, col_dl2 = st.columns(2)
            with col_dl1:
                st.markdown(get_plot_download_link(fig, f"distribution_{selected_feature}.png", "📷 Télécharger le graphique"), unsafe_allow_html=True)
            
            # Données de distribution
            dist_data = df[[selected_feature, 'target_name']]
            with col_dl2:
                st.markdown(get_excel_download_link(dist_data, f"distribution_{selected_feature}.xlsx", "📊 Télécharger les données Excel"), unsafe_allow_html=True)

    # ----------------------------
    # Section: Performance des Modèles
    # ----------------------------
    elif section == "Performance des Modèles":
        st.title("📈 Performance des Modèles d'IA")
        
        models = {
            "Régression Logistique": (lr_calibrated, y_pred_lr, y_proba_lr),
            "Forêt Aléatoire": (rf_calibrated, y_pred_rf, y_proba_rf), 
            "SVM": (svm_calibrated, y_pred_svm, y_proba_svm)
        }
        
        # Métriques de performance
        st.subheader("Comparaison des Performances")
        
        metrics_data = []
        for name, (model, y_pred, y_proba) in models.items():
            metrics_data.append({
                'Modèle': name,
                'Exactitude': accuracy_score(y_test, y_pred),
                'Précision': precision_score(y_test, y_pred),
                'Rappel': recall_score(y_test, y_pred),
                'F1-Score': f1_score(y_test, y_pred)
            })
        
        metrics_df = pd.DataFrame(metrics_data)
        fig = px.bar(
            metrics_df.melt(id_vars='Modèle'), 
            x='Modèle', 
            y='value', 
            color='variable',
            barmode='group',
            title='Métriques de Performance par Modèle',
            labels={'value': 'Score', 'variable': 'Métrique'}
        )
        st.plotly_chart(fig, use_container_width=True)
        
        # Boutons de téléchargement pour les métriques
        col_dl1, col_dl2, col_dl3 = st.columns(3)
        with col_dl1:
            st.markdown(get_plot_download_link(fig, "performance_modeles.png", "📷 Télécharger le graphique"), unsafe_allow_html=True)
        with col_dl2:
            st.markdown(get_table_download_link(metrics_df, "performance_modeles.csv", "📥 Télécharger les métriques CSV"), unsafe_allow_html=True)
        with col_dl3:
            st.markdown(get_excel_download_link(metrics_df, "performance_modeles.xlsx", "📊 Télécharger les métriques Excel"), unsafe_allow_html=True)
        
        # Courbes ROC
        st.subheader("Courbes ROC")
        fig_roc = go.Figure()
        
        for name, (model, y_pred, y_proba) in models.items():
            fpr, tpr, _ = roc_curve(y_test, y_proba[:, 1])
            roc_auc = auc(fpr, tpr)
            
            fig_roc.add_trace(go.Scatter(
                x=fpr, y=tpr,
                name=f'{name} (AUC = {roc_auc:.2f})',
                mode='lines'
            ))
        
        fig_roc.add_trace(go.Scatter(
            x=[0, 1], y=[0, 1],
            name='Aléatoire (AUC = 0.50)',
            line=dict(dash='dash')
        ))
        
        fig_roc.update_layout(
            title='Courbes ROC des Modèles',
            xaxis_title='Taux de Faux Positifs',
            yaxis_title='Taux de Vrais Positifs',
            yaxis=dict(scaleanchor="x", scaleratio=1),
            xaxis=dict(constrain='domain')
        )
        st.plotly_chart(fig_roc, use_container_width=True)
        
        # Bouton de téléchargement pour les courbes ROC
        st.markdown(get_plot_download_link(fig_roc, "courbes_roc.png", "📷 Télécharger les courbes ROC"), unsafe_allow_html=True)
        
        # Matrices de confusion
        st.subheader("Matrices de Confusion")
        model_choice = st.selectbox("Sélectionnez un modèle", list(models.keys()))
        
        model, y_pred, y_proba = models[model_choice]
        cm = confusion_matrix(y_test, y_pred)
        
        fig_cm = px.imshow(
            cm,
            labels=dict(x="Prédit", y="Réel", color="Nombre"),
            x=['Bénin', 'Malin'],
            y=['Bénin', 'Malin'],
            title=f'Matrice de Confusion - {model_choice}',
            text_auto=True,
            aspect="auto"
        )
        st.plotly_chart(fig_cm, use_container_width=True)
        
        # Boutons de téléchargement pour la matrice de confusion
        col_dl1, col_dl2 = st.columns(2)
        with col_dl1:
            st.markdown(get_plot_download_link(fig_cm, f"matrice_confusion_{model_choice}.png", "📷 Télécharger la matrice"), unsafe_allow_html=True)
        with col_dl2:
            cm_df = pd.DataFrame(cm, index=['Bénin', 'Malin'], columns=['Bénin', 'Malin'])
            st.markdown(get_excel_download_link(cm_df, f"matrice_confusion_{model_choice}.xlsx", "📊 Télécharger les données Excel"), unsafe_allow_html=True)
        
        # Rapport de classification détaillé
        st.subheader("Rapport de Classification Détaillé")
        report = classification_report(y_test, y_pred, output_dict=True)
        report_df = pd.DataFrame(report).transpose()
        st.dataframe(report_df.style.highlight_max(axis=0), use_container_width=True)
        
        # Boutons de téléchargement pour le rapport de classification
        col_dl1, col_dl2 = st.columns(2)
        with col_dl1:
            st.markdown(get_table_download_link(report_df, f"rapport_classification_{model_choice}.csv", "📥 Télécharger le rapport CSV"), unsafe_allow_html=True)
        with col_dl2:
            st.markdown(get_excel_download_link(report_df, f"rapport_classification_{model_choice}.xlsx", "📊 Télécharger le rapport Excel"), unsafe_allow_html=True)

    # ----------------------------
    # Section: Prédiction Personnalisée
    # ----------------------------
    elif section == "Prédiction Personnalisée":
        st.title("🔮 Prédiction Personnalisée")
        
        # Informations patient
        st.subheader("Informations Patient")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            patient_id = st.text_input("ID Patient", value=f"PAT_{datetime.now().strftime('%Y%m%d_%H%M')}")
        with col2:
            patient_age = st.slider("Âge", 20, 100, 50)
        with col3:
            patient_gender = st.radio("Sexe", ["Féminin", "Masculin"], index=0)
        
        # Saisie des caractéristiques
        st.subheader("Caractéristiques de la Tumeur")
        
        # CORRECTION: Inclure toutes les caractéristiques dans les catégories
        feature_categories = {
            "Taille": ['mean radius', 'mean area', 'mean perimeter', 'worst radius', 'worst area', 'worst perimeter'],
            "Forme": ['mean compactness', 'mean concavity', 'mean concave points', 
                     'worst compactness', 'worst concavity', 'worst concave points'],
            "Texture": ['mean smoothness', 'mean symmetry', 'mean fractal dimension',
                       'worst smoothness', 'worst symmetry', 'worst fractal dimension',
                       'mean texture', 'worst texture'],
            "Erreurs": ['radius error', 'texture error', 'perimeter error', 
                       'area error', 'smoothness error', 'compactness error',
                       'concavity error', 'concave points error', 'symmetry error',
                       'fractal dimension error']
        }
        
        tabs = st.tabs(list(feature_categories.keys()))
        feature_values = {}
        
        for tab, category in zip(tabs, feature_categories):
            with tab:
                for feature in feature_categories[category]:
                    min_val = float(df[feature].min())
                    max_val = float(df[feature].max())
                    mean_val = float(df[feature].mean())
                    
                    feature_values[feature] = st.slider(
                        feature, min_val, max_val, mean_val,
                        help=f"Plage: {min_val:.2f} à {max_val:.2f}"
                    )
        
        # Prédiction
        if st.button("🔍 Lancer l'Analyse", type="primary"):
            # Préparation des données
            # CORRECTION: S'assurer que toutes les caractéristiques sont présentes
            input_data = []
            for feature in feature_names:
                if feature in feature_values:
                    input_data.append(feature_values[feature])
                else:
                    # Valeur par défaut si caractéristique manquante
                    input_data.append(float(df[feature].mean()))
            
            input_scaled = scaler.transform([input_data])
            
            # Prédiction avec le modèle Forêt Aléatoire (le plus performant)
            prediction = rf_calibrated.predict(input_scaled)[0]
            probabilities = rf_calibrated.predict_proba(input_scaled)[0]
            
            # Affichage des résultats
            st.subheader("Résultats de l'Analyse")
            
            col1, col2 = st.columns(2)
            
            with col1:
                if prediction == 1:
                    st.success(f"""
                    ## 🟢 Résultat: Tumeur Bénigne
                    **Probabilité**: {probabilities[1]:.1%}
                    """)
                else:
                    st.error(f"""
                    ## 🔴 Résultat: Tumeur Maligne  
                    **Probabilité**: {probabilities[0]:.1%}
                    """)
                
                # Jauge de probabilité
                fig = go.Figure(go.Indicator(
                    mode = "gauge+number",
                    value = probabilities[0] * 100,
                    title = {'text': "Risque de malignité"},
                    gauge = {
                        'axis': {'range': [0, 100]},
                        'bar': {'color': "darkred"},
                        'steps': [
                            {'range': [0, 20], 'color': "lightgreen"},
                            {'range': [20, 60], 'color': "yellow"},
                            {'range': [60, 100], 'color': "red"}
                        ],
                        'threshold': {
                            'line': {'color': "black", 'width': 4},
                            'thickness': 0.75,
                            'value': 50
                        }
                    }
                ))
                st.plotly_chart(fig, use_container_width=True)
                
                # Bouton de téléchargement pour la jauge
                st.markdown(get_plot_download_link(fig, "jauge_risque.png", "📷 Télécharger la jauge de risque"), unsafe_allow_html=True)
            
            with col2:
                # Interprétation clinique
                interpretation = provide_clinical_interpretation(prediction, probabilities, feature_values)
                st.markdown(interpretation)
                
                # Graphique de probabilité
                prob_df = pd.DataFrame({
                    'Diagnostic': ['Malin', 'Benin'],
                    'Probabilité': probabilities
                })
                
                fig_prob = px.bar(
                    prob_df, 
                    x='Diagnostic', 
                    y='Probabilité', 
                    color='Diagnostic',
                    title='Probabilités de Diagnostic',
                    text_auto='.1%',
                    color_discrete_map={'Malin': 'red', 'Benin': 'green'}
                )
                st.plotly_chart(fig_prob, use_container_width=True)
                
                # Bouton de téléchargement pour le graphique de probabilité
                st.markdown(get_plot_download_link(fig_prob, "probabilites_diagnostic.png", "📷 Télécharger le graphique"), unsafe_allow_html=True)
            
            # Rapport médical téléchargeable
            st.subheader("Rapport Médical")
            report = generate_medical_report(
                {'id': patient_id, 'age': patient_age, 'gender': patient_gender},
                prediction, probabilities, feature_values
            )
            
            # Téléchargement du rapport
            col_dl1, col_dl2 = st.columns(2)
            with col_dl1:
                st.download_button(
                    "📄 Télécharger le Rapport Complet (TXT)",
                    report,
                    file_name=f"rapport_medical_{patient_id}.txt",
                    mime="text/plain"
                )
            
            # Création d'un rapport structuré pour Excel
            rapport_excel = pd.DataFrame({
                'Champ': ['ID Patient', 'Âge', 'Sexe', 'Prédiction', 'Probabilité Malin', 
                         'Probabilité Benin', 'Taille cellulaire (worst radius)', 
                         'Forme cellulaire (worst concave points)', 'Texture cellulaire (mean smoothness)'],
                'Valeur': [patient_id, patient_age, patient_gender, 
                          'Malin' if prediction == 0 else 'Benin', 
                          f"{probabilities[0]:.1%}", f"{probabilities[1]:.1%}",
                          f"{feature_values.get('worst radius', 0):.2f}",
                          f"{feature_values.get('worst concave points', 0):.3f}",
                          f"{feature_values.get('mean smoothness', 0):.3f}"]
            })
            
            with col_dl2:
                st.markdown(get_excel_download_link(rapport_excel, f"rapport_medical_{patient_id}.xlsx", "📊 Télécharger le rapport Excel"), unsafe_allow_html=True)
            
            # Historique des prédictions
            new_entry = pd.DataFrame([{
                'Date': datetime.now(),
                'Patient_ID': patient_id,
                'Âge': patient_age,
                'Sexe': patient_gender,
                'Prédiction': 'Bénin' if prediction == 1 else 'Malin',
                'Probabilité_Malin': probabilities[0],
                'Probabilité_Bénin': probabilities[1]
            }])
            
            st.session_state.patient_history = pd.concat(
                [st.session_state.patient_history, new_entry], ignore_index=True
            )
        
        # Affichage de l'historique
        if not st.session_state.patient_history.empty:
            st.subheader("Historique des Analyses")
            st.dataframe(st.session_state.patient_history, use_container_width=True)
            
            # Téléchargement de l'historique
            col_dl1, col_dl2 = st.columns(2)
            with col_dl1:
                st.download_button(
                    "📊 Télécharger l'Historique Complet (CSV)",
                    st.session_state.patient_history.to_csv(index=False),
                    file_name="historique_analyses.csv",
                    mime="text/csv"
                )
            with col_dl2:
                st.markdown(get_excel_download_link(st.session_state.patient_history, "historique_analyses.xlsx", "📊 Télécharger l'historique Excel"), unsafe_allow_html=True)

    # ----------------------------
    # Section: Guide d'Utilisation
    # ----------------------------
    elif section == "Guide d'Utilisation":
        st.title("📖 Guide d'Utilisation")
        
        st.markdown("""
        ## 🧭 Guide Complet d'Utilisation de l'Application
        
        ### 🔍 Aperçu des Données
        - Consultez les données brutes et les statistiques descriptives
        - Visualisez la distribution des diagnostics (bénin vs malin)
        - **Téléchargez** les tableaux et graphiques en CSV/Excel/PNG
        
        ### 📊 Analyse Exploratoire
        - **Corrélations**: Explorez les relations entre les différentes caractéristiques
        - **Importance des caractéristiques**: Identifiez les facteurs les plus prédictifs
        - **Analyse multivariée**: Visualisez les interactions entre variables
        - **Analyse PCA**: Réduction de dimensionnalité pour visualisation
        - **Téléchargez** toutes les analyses pour documentation
        
        ### 📈 Performance des Modèles
        - Comparez les performances de trois algorithmes d'IA
        - Analysez les matrices de confusion et courbes ROC
        - Consultez les rapports de classification détaillés
        - **Exportez** les résultats pour vos rapports médicaux
        
        ### 🔮 Prédiction Personnalisée
        1. **Entrez les informations patient** (ID, âge, sexe)
        2. **Saisissez les caractéristiques de la tumeur** via les onglets organisés
        3. **Lancez l'analyse** pour obtenir une prédiction
        4. **Consultez le rapport détaillé** avec interprétation clinique
        5. **Téléchargez le rapport** pour archivage (TXT, Excel)
        
        ### ⚠️ Avertissements Importants
        - Cet outil est un **assistant décisionnel** uniquement
        - Les résultats doivent **toujours être validés** par un oncologue
        - Ne pas utiliser comme unique méthode de diagnostic
        - Les données patients doivent être **anonymisées** pour respecter la confidentialité
        
        ### 🛠️ Conseils Techniques
        - Utilisez les valeurs par défaut comme référence
        - Concentrez-vous sur les caractéristiques les plus importantes
        - Téléchargez les rapports pour documentation
        - Maintenez la confidentialité des données patients
        """)
        
        st.success("""
        **Bon à savoir**: Cette application utilise l'apprentissage automatique pour analyser 
        les caractéristiques des tumeurs et fournir des insights basés sur des données historiques.
        """)

    # Pied de page
    st.sidebar.markdown("---")
    st.sidebar.markdown(
        f"""
        <div style='text-align: center'>
            <p>Connecté en tant que: <strong>{st.session_state.current_user['full_name']}</strong></p>
            <p>Développé avec ❤️ pour la communauté médicale</p>
            <p>v2.0 · © 2023 · Breast Cancer AI Assistant</p>
        </div>
        """,
        unsafe_allow_html=True
    )

# Point d'entrée principal de l'application
def main():
    if not st.session_state.authenticated:
        show_login_page()
    else:
        show_main_app()

if __name__ == "__main__":
    main()