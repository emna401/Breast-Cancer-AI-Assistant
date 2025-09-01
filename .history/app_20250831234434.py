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
    page_icon="🧬"
)

# Initialisation de l'état de session
if 'patient_history' not in st.session_state:
    st.session_state.patient_history = pd.DataFrame()

if 'authenticated' not in st.session_state:
    st.session_state.authenticated = False

# Fonction d'authentification simplifiée
def check_authentication():
    if not st.session_state.authenticated:
        st.sidebar.title("Authentification Médicale")
        password = st.sidebar.text_input("Mot de passe d'accès", type="password")
        if st.sidebar.button("Se connecter"):
            if password == "medical123":  # En production, utiliser st.secrets
                st.session_state.authenticated = True
                st.rerun()
            else:
                st.sidebar.error("Mot de passe incorrect")
        st.sidebar.info("🔒 Cette application est réservée aux professionnels de santé")
        st.stop()

# Chargement des données
@st.cache_data
def load_data():
    cancer = load_breast_cancer()
    df = pd.DataFrame(cancer.data, columns=cancer.feature_names)
    df['target'] = cancer.target  # 0=malignant, 1=benign
    df['target_name'] = df['target'].map({0: 'Malignant', 1: 'Benign'})
    return cancer, df

cancer, df = load_data()

# Barre latérale de navigation
st.sidebar.title("🧬 Breast Cancer AI Assistant")
st.sidebar.image("https://img.icons8.com/dusk/64/000000/breast-cancer-ribbon.png", width=64)

if st.session_state.authenticated:
    section = st.sidebar.radio("Navigation", [
        "Aperçu des Données", 
        "Analyse Exploratoire", 
        "Performance des Modèles", 
        "Prédiction Personnalisée",
        "Guide d'Utilisation"
    ])
    
    st.sidebar.markdown("---")
    st.sidebar.info("""
    **Avertissement Important**:  
    Cet outil est un assistant décisionnel et ne remplace pas 
    le diagnostic d'un professionnel de santé qualifié.
    """)
    
    if st.sidebar.button("🔒 Se déconnecter"):
        st.session_state.authenticated = False
        st.rerun()
else:
    check_authentication()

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

# Importance des caractéristiques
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
    - Ce rapport ne constitue pas un diagnostic médical définitif
    - Les résultats doivent être interprétés par un oncologue qualifié
    - Des examens complémentaires peuvent être nécessaires
    
    Signé: Système d'Intelligence Artificielle d'Aide au Diagnostic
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
    
    with col2:
        st.subheader("Informations générales")
        st.metric("Nombre d'échantillons", df.shape[0])
        st.metric("Nombre de caractéristiques", df.shape[1] - 2)
        st.metric("Tumeurs malignes", df[df['target'] == 0].shape[0])
        st.metric("Tumeurs bénignes", df[df['target'] == 1].shape[0])
    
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
    
    st.subheader("Statistiques descriptives")
    st.dataframe(df.describe(), use_container_width=True)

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
        fig = px.imshow(
            df.corr(), 
            aspect="auto", 
            color_continuous_scale='RdBu_r',
            title="Matrice de Corrélation des Caractéristiques"
        )
        st.plotly_chart(fig, use_container_width=True)
        
        # Téléchargement
        corr_excel = io.BytesIO()
        pd.DataFrame(df.corr()).to_excel(corr_excel, index=True, engine="openpyxl")
        st.download_button(
            "📥 Télécharger la matrice de corrélation",
            corr_excel.getvalue(),
            file_name="correlation_matrix.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )
    
    with tab2:
        st.subheader("Top 10 des Caractéristiques Importantes")
        fig = px.bar(
            feat_imp[:10], 
            x=feat_imp[:10].values, 
            y=feat_imp[:10].index,
            orientation='h',
            labels={'x': 'Importance', 'y': 'Caractéristique'},
            title='Top 10 des Caractéristiques les Plus Importantes'
        )
        st.plotly_chart(fig, use_container_width=True)
        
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
    
    with tab4:
        st.subheader("Analyse en Composantes Principales (PCA)")
        
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Visualisation 2D**")
            fig = px.scatter(
                pca_df_2d, 
                x='PCA1', 
                y='PCA2', 
                color='target_name',
                title='Projection 2D des Données (PCA)',
                hover_data=['target'],
                color_discrete_map={'Malignant': 'red', 'Benign': 'green'}
            )
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.markdown("**Visualisation 3D**")
            fig = px.scatter_3d(
                pca_df_3d, 
                x='PCA1', 
                y='PCA2', 
                z='PCA3',
                color='target_name',
                title='Projection 3D des Données (PCA)',
                hover_data=['target'],
                color_discrete_map={'Malignant': 'red', 'Benign': 'green'}
            )
            st.plotly_chart(fig, use_container_width=True)
        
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
    
    # Rapport de classification détaillé
    st.subheader("Rapport de Classification Détaillé")
    report = classification_report(y_test, y_pred, output_dict=True)
    report_df = pd.DataFrame(report).transpose()
    st.dataframe(report_df.style.highlight_max(axis=0), use_container_width=True)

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
    
    # Grouper les caractéristiques par catégorie
    feature_categories = {
        "Taille": ['mean radius', 'mean area', 'mean perimeter', 'worst radius', 'worst area', 'worst perimeter'],
        "Forme": ['mean compactness', 'mean concavity', 'mean concave points', 
                 'worst compactness', 'worst concavity', 'worst concave points'],
        "Texture": ['mean smoothness', 'mean symmetry', 'mean fractal dimension',
                   'worst smoothness', 'worst symmetry', 'worst fractal dimension'],
        "Autre": ['mean texture', 'worst texture', 'radius error', 'texture error', 
                 'perimeter error', 'area error', 'smoothness error']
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
        input_data = [feature_values[feature] for feature in feature_names]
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
        
        with col2:
            # Interprétation clinique
            interpretation = provide_clinical_interpretation(prediction, probabilities, feature_values)
            st.markdown(interpretation)
            
            # Graphique de probabilité
            prob_df = pd.DataFrame({
                'Diagnostic': ['Malin', 'Benin'],
                'Probabilité': probabilities
            })
            
            fig = px.bar(
                prob_df, 
                x='Diagnostic', 
                y='Probabilité', 
                color='Diagnostic',
                title='Probabilités de Diagnostic',
                text_auto='.1%',
                color_discrete_map={'Malin': 'red', 'Benin': 'green'}
            )
            st.plotly_chart(fig, use_container_width=True)
        
        # Rapport médical téléchargeable
        st.subheader("Rapport Médical")
        report = generate_medical_report(
            {'id': patient_id, 'age': patient_age, 'gender': patient_gender},
            prediction, probabilities, feature_values
        )
        
        st.download_button(
            "📄 Télécharger le Rapport Complet",
            report,
            file_name=f"rapport_medical_{patient_id}.txt",
            mime="text/plain"
        )
        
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
        history_csv = st.session_state.patient_history.to_csv(index=False).encode('utf-8')
        st.download_button(
            "📊 Télécharger l'Historique Complet",
            history_csv,
            file_name="historique_analyses.csv",
            mime="text/csv"
        )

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
    
    ### 📊 Analyse Exploratoire
    - **Corrélations**: Explorez les relations entre les différentes caractéristiques
    - **Importance des caractéristiques**: Identifiez les facteurs les plus prédictifs
    - **Analyse multivariée**: Visualisez les interactions entre variables
    - **Analyse PCA**: Réduction de dimensionnalité pour visualisation
    
    ### 📈 Performance des Modèles
    - Comparez les performances de trois algorithmes d'IA
    - Analysez les matrices de confusion et courbes ROC
    - Consultez les rapports de classification détaillés
    
    ### 🔮 Prédiction Personnalisée
    1. **Entrez les informations patient** (ID, âge, sexe)
    2. **Saisissez les caractéristiques de la tumeur** via les onglets organisés
    3. **Lancez l'analyse** pour obtenir une prédiction
    4. **Consultez le rapport détaillé** avec interprétation clinique
    5. **Téléchargez le rapport** pour archivage
    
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
    """
    <div style='text-align: center'>
        <p>Développé avec ❤️ pour la communauté médicale</p>
        <p>v1.0 · © 2023 · Breast Cancer AI Assistant</p>
    </div>
    """,
    unsafe_allow_html=True
)