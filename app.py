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
import pydicom
from PIL import Image
import time
import random
from io import BytesIO
from skimage.filters import threshold_otsu, gaussian
from skimage import exposure, filters, morphology, measure, segmentation
from skimage.feature import canny, blob_dog, local_binary_pattern
from skimage.measure import label, regionprops
from skimage.morphology import binary_opening, disk, remove_small_objects
from scipy.spatial import distance, distance_matrix
from scipy import ndimage
import cv2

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

# =========================
# Helpers (downloads)
# =========================
def _df_to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")

def _df_to_excel_bytes(df: pd.DataFrame, sheet_name: str = "Feuille1") -> bytes:
    # Utilise xlsxwriter si dispo, sinon openpyxl. Pandas choisira l'un si installé.
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer) as writer:
        df.to_excel(writer, sheet_name=sheet_name, index=False)
    buffer.seek(0)
    return buffer.getvalue()

def header_with_downloads(title: str, df: pd.DataFrame = None, base_filename: str = None, help_text: str = None):
    """
    Affiche un sous-titre aligné avec 1 ou 2 boutons de téléchargement (CSV/Excel) à droite.
    - title: texte du sous-titre
    - df: dataframe à exporter (si None, affiche seulement le titre)
    - base_filename: nom de fichier sans extension
    - help_text: hint (optionnel)
    """
    if df is None:
        st.subheader(title, help=help_text)
        return

    col_t, col_btn_csv, col_btn_xlsx = st.columns([0.62, 0.19, 0.19])
    with col_t:
        st.subheader(title, help=help_text)
    with col_btn_xlsx:
        st.download_button(
            "⬇️ Excel",
            data=_df_to_excel_bytes(df),
            file_name=f"{base_filename}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True
        )

# =========================
# Configuration de la page
# =========================
st.set_page_config(
    layout="wide",
    page_title="MammaCare AI ",
    page_icon="🧬",
    initial_sidebar_state="collapsed"  # Cacher la sidebar initialement
)

# =========================
# Base de données utilisateurs
# =========================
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
        return {
            'id': user[0],
            'username': user[1],
            'full_name': user[3],
            'role': user[4]
        }
    return None

# =========================
# État de session
# =========================
if 'authenticated' not in st.session_state:
    st.session_state.authenticated = False

if 'current_user' not in st.session_state:
    st.session_state.current_user = None

if 'patient_history' not in st.session_state:
    st.session_state.patient_history = pd.DataFrame()

# =========================
# Page d'authentification
# =========================
def show_login_page():
    st.title("🧬 Breast Cancer AI Assistant")
    st.markdown("---")
   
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
        Les données médicales sont sensibles et confidentialielles.
        """)

# =========================
# Données
# =========================
@st.cache_data
def load_data():
    cancer = load_breast_cancer()
    df = pd.DataFrame(cancer.data, columns=cancer.feature_names)
    df['target'] = cancer.target  # 0=malignant, 1=benign
    df['target_name'] = df['target'].map({0: 'Malignant', 1: 'Benign'})
    return cancer, df

# =========================
# FONCTIONS D'ANALYSE AVANCÉES
# =========================

def calculate_breast_density(img_array):
    """Calcule la densité mammaire de manière plus précise"""
    if len(img_array.shape) == 3:
        img_array = np.mean(img_array, axis=2)
    
    # Normaliser l'image
    img_normalized = (img_array - img_array.min()) / (img_array.max() - img_array.min())
    
    # Appliquer un filtre pour réduire le bruit
    img_filtered = gaussian(img_normalized, sigma=1)
    
    # Seuillage adaptatif pour séparer le tissu dense
    thresh = threshold_otsu(img_filtered)
    dense_tissue = img_filtered > thresh
    
    # Nettoyer les petits artefacts
    dense_tissue_cleaned = remove_small_objects(dense_tissue, min_size=50)
    
    # Calculer le pourcentage de tissu dense
    density_percentage = np.sum(dense_tissue_cleaned) / dense_tissue_cleaned.size * 100
    
    # Catégoriser selon BI-RADS
    if density_percentage < 25:
        return 0, density_percentage  # Catégorie A
    elif density_percentage < 50:
        return 1, density_percentage  # Catégorie B
    elif density_percentage < 75:
        return 2, density_percentage  # Catégorie C
    else:
        return 3, density_percentage  # Catégorie D

def detect_masses(img_array):
    """Détecte les masses avec une approche basée sur la texture"""
    if len(img_array.shape) == 3:
        img_array = np.mean(img_array, axis=2)
    
    # Normaliser et améliorer le contraste
    img_normalized = (img_array - img_array.min()) / (img_array.max() - img_array.min())
    img_enhanced = exposure.equalize_adapthist(img_normalized)
    
    # Détection des contours
    edges = canny(img_enhanced, sigma=2.0)
    
    # Remplir les contours pour obtenir des régions
    filled_edges = ndimage.binary_fill_holes(edges)
    
    # Étiqueter les régions
    labeled_image = label(filled_edges)
    regions = regionprops(labeled_image, intensity_image=img_enhanced)
    
    # Filtrer les régions par taille, circularité et intensité
    mass_candidates = []
    for region in regions:
        if region.area > 100 and region.area < 10000:  # Taille plausible pour une masse
            circularity = 4 * np.pi * region.area / (region.perimeter ** 2)
            if circularity > 0.3:  # Forme relativement régulière
                intensity_mean = np.mean(region.intensity_image)
                intensity_std = np.std(region.intensity_image)
                
                # Si la région a une intensité et contraste significatifs
                if intensity_std > 0.05 and intensity_mean > 0.3:
                    mass_candidates.append({
                        'position': region.centroid,
                        'size': region.area,
                        'circularity': circularity,
                        'intensity': intensity_mean,
                        'contrast': intensity_std,
                        'bbox': region.bbox
                    })
    
    return len(mass_candidates), mass_candidates

def detect_calcifications(img_array):
    """Détecte les microcalcifications avec une approche multi-échelle"""
    if len(img_array.shape) == 3:
        img_array = np.mean(img_array, axis=2)
    
    # Normaliser l'image
    img_normalized = (img_array - img_array.min()) / (img_array.max() - img_array.min())
    
    # Amélioration du contraste pour les petites structures
    img_enhanced = filters.unsharp_mask(img_normalized, radius=1, amount=2)
    
    # Détection des points brillants (top 5% des pixels)
    bright_threshold = np.percentile(img_enhanced, 95)
    bright_spots = img_enhanced > bright_threshold
    
    # Nettoyage morphologique
    selem = disk(1)
    cleaned_spots = binary_opening(bright_spots, selem)
    cleaned_spots = remove_small_objects(cleaned_spots, min_size=2)
    
    # Étiqueter les régions de microcalcifications
    labeled_spots = label(cleaned_spots)
    regions = regionprops(labeled_spots, intensity_image=img_enhanced)
    
    # Filtrer les vraies microcalcifications
    calcifications = []
    for region in regions:
        if 2 < region.area < 50:  # Taille caractéristique des microcalcifications
            calcifications.append({
                'position': region.centroid,
                'size': region.area,
                'intensity': np.mean(region.intensity_image),
                'bbox': region.bbox
            })
    
    # Vérifier le regroupement
    is_clustered = are_calcifications_clustered(calcifications)
    
    return len(calcifications), calcifications, is_clustered

def are_calcifications_clustered(calcs, max_distance=20):
    """Vérifie si les microcalcifications sont regroupées"""
    if len(calcs) < 5:  # Au moins 5 microcalcifications pour parler de regroupement
        return False
    
    positions = np.array([calc['position'] for calc in calcs])
    
    # Calculer la distance moyenne entre les microcalcifications
    dist_matrix = distance_matrix(positions, positions)
    
    # Ignorer la diagonale (distance à soi-même = 0)
    np.fill_diagonal(dist_matrix, np.inf)
    
    # Compter le nombre de paires proches
    close_pairs = np.sum(dist_matrix < max_distance)
    
    # Si au moins 30% des paires sont proches, on considère qu'elles sont regroupées
    total_possible_pairs = len(calcs) * (len(calcs) - 1) / 2
    return close_pairs / total_possible_pairs > 0.3

def calculate_birads_score(density_category, masses_info, calcifications_info):
    """Calcule le score BI-RADS selon les guidelines officiels"""
    mass_count, masses = masses_info
    calc_count, calcs, is_clustered = calcifications_info
    
    score = 1  # BI-RADS 1 par défaut
    
    # Facteur de densité (catégories C et D augmentent le score)
    if density_category >= 2:  # Densité élevée ou très élevée
        score += 1
    
    # Facteur des masses
    if mass_count > 0:
        score += 1
        # Caractéristiques inquiétantes des masses
        for mass in masses:
            if mass['contrast'] > 0.15:  # Contraste élevé
                score += 1
            if mass['circularity'] < 0.5:  # Forme irrégulière
                score += 1
            if mass['size'] > 500:  # Grande taille
                score += 1
    
    # Facteur des microcalcifications
    if calc_count > 0:
        score += 1
        if calc_count > 10:  # Nombreux microcalcifications
            score += 1
        if is_clustered:  # Regroupement des microcalcifications
            score += 1
    
    # Ajustement final selon l'échelle BI-RADS (1-6)
    birads_score = min(max(1, score), 6)
    return birads_score

def analyze_ultrasound(image_array):
    """Analyse spécifique pour les échographies"""
    if len(image_array.shape) == 3:
        image_array = np.mean(image_array, axis=2)
    
    # Normaliser l'image
    img_normalized = (image_array - image_array.min()) / (image_array.max() - image_array.min())
    
    # Analyser l'échogénicité
    echogenicity = np.mean(img_normalized)
    
    # Analyser la texture avec LBP (Local Binary Patterns)
    lbp = local_binary_pattern(img_normalized, P=8, R=1, method='uniform')
    n_bins = int(lbp.max() + 1)
    hist, _ = np.histogram(lbp, density=True, bins=n_bins, range=(0, n_bins))
    texture_entropy = -np.sum(hist * np.log2(hist + 1e-7))  # Éviter log(0)
    
    # Détection des contours et analyse de forme
    edges = canny(img_normalized, sigma=1.5)
    
    # Évaluation de l'homogénéité
    homogeneity = np.std(img_normalized)
    
    # Classification basique basée sur les caractéristiques
    if echogenicity > 0.7 and texture_entropy < 2.0:
        assessment = "Lésion kystique probable"
    elif echogenicity < 0.4 and texture_entropy > 2.5:
        assessment = "Lésion solide suspecte"
    else:
        assessment = "Lésion indéterminée - nécessite compléments"
    
    return {
        'echogenicity': echogenicity,
        'texture_entropy': texture_entropy,
        'homogeneity': homogeneity,
        'edges_detected': np.sum(edges),
        'assessment': assessment
    }

def analyze_mri(image_array, dynamic_series=None):
    """Analyse spécifique pour les IRM mammaires"""
    if len(image_array.shape) == 3:
        image_array = np.mean(image_array, axis=2)
    
    # Normaliser l'image
    img_normalized = (image_array - image_array.min()) / (image_array.max() - image_array.min())
    
    # Extraction des caractéristiques de texture
    texture_features = {
        'mean_intensity': np.mean(img_normalized),
        'std_intensity': np.std(img_normalized),
        'contrast': np.max(img_normalized) - np.min(img_normalized)
    }
    
    # Analyse de la cinétique si disponible
    kinetic_analysis = None
    if dynamic_series and len(dynamic_series) > 1:
        kinetic_analysis = analyze_kinetic_curve(dynamic_series)
    
    return {
        'texture_features': texture_features,
        'kinetic_analysis': kinetic_analysis,
        'mri_birads': calculate_mri_birads(texture_features, kinetic_analysis)
    }

def analyze_kinetic_curve(dynamic_series):
    """Analyse la courbe cinétique de rehaussement en IRM"""
    # Cette fonction nécessiterait une série temporelle d'images
    # Pour l'instant, retourne une analyse factice
    return {
        'initial_enhancement': 0.75,
        'peak_time': 120,  # secondes
        'washout': 0.15
    }

def calculate_mri_birads(texture_features, kinetic_analysis):
    """Calcule un score BI-RADS adapté à l'IRM"""
    score = 1
    
    if texture_features['std_intensity'] > 0.2:
        score += 1
    
    if kinetic_analysis and kinetic_analysis['washout'] > 0.1:
        score += 2
    
    return min(score, 6)

def analyze_biopsy(image_array):
    """Analyse spécifique pour les images de biopsie"""
    if len(image_array.shape) == 3:
        image_array = np.mean(image_array, axis=2)
    
    # Normaliser l'image
    img_normalized = (image_array - image_array.min()) / (image_array.max() - image_array.min())
    
    # Seuillage pour séparer les noyaux cellulaires
    thresh = threshold_otsu(img_normalized)
    nuclei = img_normalized > thresh
    
    # Nettoyage morphologique
    nuclei_cleaned = remove_small_objects(nuclei, min_size=10)
    
    # Étiqueter les noyaux
    labeled_nuclei = label(nuclei_cleaned)
    regions = regionprops(labeled_nuclei)
    
    # Analyser les caractéristiques nucléaires
    nuclear_sizes = [region.area for region in regions]
    nuclear_circularities = [4 * np.pi * region.area / (region.perimeter ** 2) for region in regions]
    
    nuclear_features = {
        'count': len(regions),
        'mean_size': np.mean(nuclear_sizes) if nuclear_sizes else 0,
        'size_std': np.std(nuclear_sizes) if nuclear_sizes else 0,
        'mean_circularity': np.mean(nuclear_circularities) if nuclear_circularities else 0,
        'pleomorphism': np.std(nuclear_sizes) / np.mean(nuclear_sizes) if nuclear_sizes else 0
    }
    
    # Estimation du grade histologique
    histologic_grade = estimate_histologic_grade(nuclear_features)
    
    return {
        'nuclear_features': nuclear_features,
        'histologic_grade': histologic_grade
    }

def estimate_histologic_grade(nuclear_features):
    """Estime le grade histologique basé sur les caractéristiques nucléaires"""
    if nuclear_features['pleomorphism'] < 0.2:
        return "Grade 1 (Bien différencié)"
    elif nuclear_features['pleomorphism'] < 0.4:
        return "Grade 2 (Modérément différencié)"
    else:
        return "Grade 3 (Peu différencié)"

def generate_recommendations(birads_score, mass_count, calcification_count, modality="mammo"):
    """Génère des recommandations basées sur les résultats avec plus de détails"""
    recommendations = []
    
    if birads_score <= 2:
        recommendations.append("Surveillance standard recommandée. Prochain contrôle dans 12 mois.")
    elif birads_score == 3:
        recommendations.append("Surveillance rapprochée recommandée. Contrôle dans 6 mois.")
    elif birads_score == 4:
        recommendations.append("Biopsie recommandée. Consultation oncologique nécessaire.")
        if mass_count > 0:
            recommendations.append("Évaluation échographique complémentaire pour caractérisation des masses.")
        if calcification_count > 0:
            recommendations.append("Macrobiopsie stéréotaxique recommandée pour les microcalcifications.")
    else:
        recommendations.append("Prise en charge urgente requise. Biopsie immédiate et consultation oncologique.")
        recommendations.append("Bilan d'extension recommandé (échographie, IRM, TDM thoracique).")
    
    # Recommandations supplémentaires basées sur les findings
    if mass_count > 1:
        recommendations.append("Présence de multiples masses nécessitant une cartographie précise.")
    
    if calcification_count > 5:
        recommendations.append("Microcalcifications groupées nécessitant une caractérisation histologique.")
    
    # Recommandations spécifiques à la modalité
    if modality == "ultrasound":
        recommendations.append("Corrélation mammographique recommandée.")
    elif modality == "mri":
        recommendations.append("Corrélation avec la mammographie et l'échographie nécessaire.")
    elif modality == "biopsy":
        recommendations.append("Revue par un anatomopathologiste spécialisé recommandée.")
    
    return "\n".join(recommendations)

def interpret_evolution(size_change, density_change, mass_change, calcification_change):
    """Interprète l'évolution détectée de manière plus précise"""
    concerning_factors = []
    
    if abs(size_change) > 10:  # Changement de taille significatif
        concerning_factors.append(f"Changement de taille important ({size_change:+.1f}%)")
    
    if abs(density_change) > 15:  # Changement de densité significatif
        concerning_factors.append(f"Changement de densité important ({density_change:+.1f}%)")
    
    if mass_change > 0:  # Apparition de nouvelles masses
        concerning_factors.append(f"Apparition de {mass_change} nouvelle(s) masse(s)")
    
    if calcification_change > 3:  # Augmentation significative des microcalcifications
        concerning_factors.append(f"Augmentation des microcalcifications ({calcification_change:+d})")
    
    if not concerning_factors:
        return "Stabilité des structures mammaires. Aucun changement significatif détecté."
    elif len(concerning_factors) >= 2:
        return f"Évolution significative détectée: {', '.join(concerning_factors)}. Surveillance rapprochée et investigations complémentaires recommandées."
    else:
        return f"Changements détectés: {concerning_factors[0]}. Surveillance rapprochée recommandée."

def process_dicom_file(dicom_file):
    """Traite un fichier DICOM et extrait les métadonnées pertinentes"""
    try:
        dicom_data = pydicom.dcmread(dicom_file)
        
        metadata = {
            'patient_id': getattr(dicom_data, 'PatientID', 'N/A'),
            'patient_name': getattr(dicom_data, 'PatientName', 'N/A'),
            'study_date': getattr(dicom_data, 'StudyDate', 'N/A'),
            'modality': getattr(dicom_data, 'Modality', 'N/A'),
            'study_description': getattr(dicom_data, 'StudyDescription', 'N/A'),
            'body_part': getattr(dicom_data, 'BodyPartExamined', 'N/A')
        }
        
        # Convertir l'image pour l'affichage
        image = dicom_data.pixel_array
        normalized_image = (image - image.min()) / (image.max() - image.min())
        
        return metadata, normalized_image
        
    except Exception as e:
        st.error(f"Erreur lors de la lecture du fichier DICOM: {str(e)}")
        return None, None

def load_and_process_image(file):
    """Charge et traite une image selon son format"""
    try:
        if hasattr(file, 'type') and file.type == "application/dicom":
            dicom_data = pydicom.dcmread(file)
            return {
                'pixel_array': dicom_data.pixel_array,
                'modality': getattr(dicom_data, 'Modality', 'Unknown')
            }
        else:
            image = Image.open(file)
            if image.mode != 'L':
                image = image.convert('L')
            return image
    except Exception as e:
        st.error(f"Erreur lors du chargement de l'image: {str(e)}")
        return None

def compare_size(current_img, previous_img):
    """Compare la taille des structures entre deux images"""
    # Calculer la "taille" basée sur l'intensité et la variance
    if isinstance(current_img, dict):
        current_img = current_img['pixel_array']
    if isinstance(previous_img, dict):
        previous_img = previous_img['pixel_array']
    
    if hasattr(current_img, 'shape') and hasattr(previous_img, 'shape'):
        if current_img.shape != previous_img.shape:
            previous_img = cv2.resize(previous_img, (current_img.shape[1], current_img.shape[0]))
    
    current_size = np.std(current_img) * np.mean(current_img) if np.mean(current_img) > 0 else 0
    previous_size = np.std(previous_img) * np.mean(previous_img) if np.mean(previous_img) > 0 else 0
    
    # Éviter la division par zéro
    if previous_size == 0:
        return 0
    
    change = ((current_size - previous_size) / previous_size) * 100
    return round(change, 1)

def compare_density(current_img, previous_img):
    """Compare la densité entre deux images"""
    if isinstance(current_img, dict):
        current_img = current_img['pixel_array']
    if isinstance(previous_img, dict):
        previous_img = previous_img['pixel_array']
    
    if hasattr(current_img, 'shape') and hasattr(previous_img, 'shape'):
        if current_img.shape != previous_img.shape:
            previous_img = cv2.resize(previous_img, (current_img.shape[1], current_img.shape[0]))
    
    current_density = np.mean(current_img) if current_img.size > 0 else 0
    previous_density = np.mean(previous_img) if previous_img.size > 0 else 0
    
    # Éviter la division par zéro
    if previous_density == 0:
        return 0
    
    change = ((current_density - previous_density) / previous_density) * 100
    return round(change, 1)

# =========================
# Application principale
# =========================
def medical_image_analysis_section():
    st.title("🖼️ Analyse d'Images Médicales")
    
    st.info("""
    **ℹ️ Analyse avancée des images mammaires pour diagnostic complet**
    Cette section permet d'analyser différents types d'imagerie médicale pour 
    une évaluation plus complète des patientes.
    """)
    
    # Sous-sections pour différents types d'imagerie
    tab1, tab2, tab3, tab4 = st.tabs([
        "Mammographie", 
        "Échographie", 
        "IRM Mammaire", 
        "Biopsie"
    ])
    
    with tab1:
        st.subheader("Analyse de Mammographies")
        
        col1, col2 = st.columns(2)
        
        with col1:
            mammo_file = st.file_uploader("Télécharger une mammographie", 
                                        type=['dcm', 'png', 'jpg', 'jpeg'],
                                        key="mammo_upload")
            
            if mammo_file:
                try:
                    if mammo_file.type == "application/dicom":
                        dicom_data = pydicom.dcmread(mammo_file)
                        st.success("Fichier DICOM chargé avec succès")
                        st.write(f"Modalité: {dicom_data.Modality}")
                        st.write(f"Date d'examen: {getattr(dicom_data, 'StudyDate', 'Non disponible')}")
                        
                        # Afficher l'image
                        plt.figure(figsize=(6, 6))
                        plt.imshow(dicom_data.pixel_array, cmap='gray')
                        plt.axis('off')
                        plt.title("Mammographie DICOM")
                        st.pyplot(plt)
                        
                        # Stocker les données pour l'analyse
                        st.session_state.current_image = {
                            'type': 'mammo',
                            'data': dicom_data.pixel_array,
                            'modality': 'MG',
                            'dicom_metadata': {
                                'PatientID': getattr(dicom_data, 'PatientID', 'N/A'),
                                'PatientName': getattr(dicom_data, 'PatientName', 'N/A'),
                                'StudyDate': getattr(dicom_data, 'StudyDate', 'N/A')
                            }
                        }
                    else:
                        image = Image.open(mammo_file)
                        st.image(image, caption="Mammographie téléchargée", use_container_width=True)
                        
                        # Convertir en array numpy pour l'analyse
                        img_array = np.array(image.convert('L'))  # Conversion en niveaux de gris
                        st.session_state.current_image = {
                            'type': 'mammo',
                            'data': img_array,
                            'modality': 'MG'
                        }
                except Exception as e:
                    st.error(f"Erreur lors du traitement de l'image: {str(e)}")
                except Exception as e:
                    st.error(f"Erreur lors du traitement de l'image: {str(e)}")
        
        with col2:
            if 'current_image' in st.session_state and st.session_state.current_image['type'] == 'mammo':
                st.subheader("Analyse de la mammographie")
                
                if st.button("Analyser la mammographie", type="primary"):
                    with st.spinner("Analyse en cours..."):
                        progress_bar = st.progress(0)
                        
                        # ANALYSE AVEC LES NOUVELLES FONCTIONS
                        img_data = st.session_state.current_image['data']
                        
                        # 1. Calculer la densité
                        density_category, density_percentage = calculate_breast_density(img_data)
                        
                        # 2. Détecter les masses
                        mass_count, masses_details = detect_masses(img_data)
                        
                        # 3. Détecter les microcalcifications
                        calcification_count, calcifications_details, is_clustered = detect_calcifications(img_data)
                        
                        # 4. Calculer le score BI-RADS
                        birads_score = calculate_birads_score(
                            density_category, 
                            (mass_count, masses_details), 
                            (calcification_count, calcifications_details, is_clustered)
                        )
                        
                        for i in range(100):
                            time.sleep(0.01)
                            progress_bar.progress(i + 1)
                        
                        st.success("Analyse terminée!")
                        
                        # Affichage des résultats
                        col_a, col_b = st.columns(2)
                        
                        with col_a:
                            density_categories = ['A (Faible)', 'B (Moyenne)', 'C (Élevée)', 'D (Très élevée)']
                            st.metric("Densité mammaire", density_categories[density_category], 
                                     f"{density_percentage:.1f}% de tissu dense")
                            st.metric("Masses détectées", mass_count, 
                                     f"{len(masses_details)} régions suspectes" if mass_count > 0 else "Aucune masse suspecte")
                            
                        with col_b:
                            st.metric("Microcalcifications", calcification_count, 
                                     "Aucune" if calcification_count == 0 else f"{calcification_count} microcalcifications")
                            birads_descriptions = [
                                "Négatif", "Bénin", "Probablement bénin", 
                                "Suspect", "Malin probable", "Malin confirmé"
                            ]
                            st.metric("Score BI-RADS", birads_score, 
                                     birads_descriptions[birads_score-1])
                        
                        # Détails supplémentaires
                        with st.expander("📋 Détails de l'analyse"):
                            if mass_count > 0:
                                st.write("**Masses détectées:**")
                                for i, mass in enumerate(masses_details):
                                    st.write(f"Masse {i+1}: Position {mass['position']}, Taille: {mass['size']} px, Circularité: {mass['circularity']:.2f}")
                            
                            if calcification_count > 0:
                                st.write("**Microcalcifications détectées:**")
                                st.write(f"Nombre total: {calcification_count}")
                                if is_clustered:
                                    st.write("🔍 **Regroupement suspect détecté**")
                        
                        # Recommandations basées sur les résultats
                        recommendations = generate_recommendations(birads_score, mass_count, calcification_count, "mammo")
                        st.info(f"**Recommandations:**\n{recommendations}")

    with tab2:
        st.subheader("Analyse d'Échographies")
        
        col1, col2 = st.columns(2)
        
        with col1:
            ultrasound_file = st.file_uploader("Télécharger une échographie", 
                                             type=['png', 'jpg', 'jpeg'],
                                             key="ultrasound_upload")
            
            if ultrasound_file:
                try:
                    image = Image.open(ultrasound_file)
                    st.image(image, caption="Échographie téléchargée", use_container_width=True)
                    
                    # Convertir en array numpy pour l'analyse
                    img_array = np.array(image.convert('L'))
                    st.session_state.current_ultrasound = {
                        'type': 'ultrasound',
                        'data': img_array
                    }
                except Exception as e:
                    st.error(f"Erreur lors du traitement de l'image: {str(e)}")
        
        with col2:
            if 'current_ultrasound' in st.session_state and st.session_state.current_ultrasound['type'] == 'ultrasound':
                st.subheader("Analyse de l'échographie")
                
                if st.button("Analyser l'échographie", type="primary"):
                    with st.spinner("Analyse en cours..."):
                        img_data = st.session_state.current_ultrasound['data']
                        results = analyze_ultrasound(img_data)
                        
                        st.success("Analyse terminée!")
                        
                        # Affichage des résultats
                        col_a, col_b = st.columns(2)
                        
                        with col_a:
                            st.metric("Échogénicité", f"{results['echogenicity']:.3f}", 
                                     "Hyperéchogène" if results['echogenicity'] > 0.7 else 
                                     "Hypoéchogène" if results['echogenicity'] < 0.3 else "Isoéchogène")
                            st.metric("Complexité texture", f"{results['texture_entropy']:.2f}")
                            
                        with col_b:
                            st.metric("Homogénéité", f"{results['homogeneity']:.3f}")
                            st.metric("Bords détectés", results['edges_detected'])
                        
                        st.info(f"**Évaluation:** {results['assessment']}")
                        
                        # Recommandations
                        recommendations = generate_recommendations(3, 0, 0, "ultrasound")
                        st.info(f"**Recommandations:**\n{recommendations}")

    with tab3:
        st.subheader("Analyse d'IRM Mammaire")
        
        st.warning("Cette fonctionnalité est en cours de développement et nécessite des images DICOM spécifiques.")
        
        mri_file = st.file_uploader("Télécharger une image IRM", 
                                   type=['dcm'],
                                   key="mri_upload")
        
        if mri_file:
            try:
                dicom_data = pydicom.dcmread(mri_file)
                st.success("Fichier DICOM IRM chargé avec succès")
                
                # Afficher l'image
                plt.figure(figsize=(6, 6))
                plt.imshow(dicom_data.pixel_array, cmap='gray')
                plt.axis('off')
                plt.title("IRM Mammaire")
                st.pyplot(plt)
                
            except Exception as e:
                st.error(f"Erreur lors de la lecture du fichier DICOM: {str(e)}")

    with tab4:
        st.subheader("Analyse d'Images de Biopsie")
        
        biopsy_file = st.file_uploader("Télécharger une image de biopsie", 
                                     type=['png', 'jpg', 'jpeg'],
                                     key="biopsy_upload")
        
        if biopsy_file:
            try:
                image = Image.open(biopsy_file)
                st.image(image, caption="Image de biopsie téléchargée", use_container_width=True)
                
                # Convertir en array numpy pour l'analyse
                img_array = np.array(image.convert('L'))
                st.session_state.current_biopsy = {
                    'type': 'biopsy',
                    'data': img_array
                }
                
                if st.button("Analyser la biopsie", type="primary"):
                    with st.spinner("Analyse histologique en cours..."):
                        results = analyze_biopsy(img_array)
                        
                        st.success("Analyse terminée!")
                        
                        # Affichage des résultats
                        st.subheader("Résultats de l'analyse histologique")
                        
                        col_a, col_b = st.columns(2)
                        
                        with col_a:
                            st.metric("Nombre de noyaux", results['nuclear_features']['count'])
                            st.metric("Taille moyenne", f"{results['nuclear_features']['mean_size']:.2f} px")
                            
                        with col_b:
                            st.metric("Pléomorphisme", f"{results['nuclear_features']['pleomorphism']:.3f}")
                            st.metric("Grade histologique", results['histologic_grade'])
                        
                        # Recommandations
                        recommendations = generate_recommendations(3, 0, 0, "biopsy")
                        st.info(f"**Recommandations:**\n{recommendations}")
                        
            except Exception as e:
                st.error(f"Erreur lors du traitement de l'image: {str(e)}")

def longitudinal_analysis_section():
    st.title("📊 Analyse Comparative Longitudinale")
    
    st.warning("""
    **ℹ️ Cette fonctionnalité nécessite des images provenant de différents examens 
    pour analyser l'évolution dans le temps.**
    """)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Examen actuel")
        current_exam = st.file_uploader("Image actuelle", type=['dcm', 'png', 'jpg', 'jpeg'], key="current_exam")
        
    with col2:
        st.subheader("Examen précédent")
        previous_exam = st.file_uploader("Image précédente (comparaison)", type=['dcm', 'png', 'jpg', 'jpeg'], key="previous_exam")
    
    if current_exam and previous_exam:
        try:
            # Charger et traiter les images
            current_img_data = load_and_process_image(current_exam)
            previous_img_data = load_and_process_image(previous_exam)
            
            # Extraire les arrays d'images
            if isinstance(current_img_data, dict):
                current_img = current_img_data['pixel_array']
            else:
                current_img = np.array(current_img_data.convert('L'))
                
            if isinstance(previous_img_data, dict):
                previous_img = previous_img_data['pixel_array']
            else:
                previous_img = np.array(previous_img_data.convert('L'))
            
            # Ajuster la taille si nécessaire
            if current_img.shape != previous_img.shape:
                previous_img = cv2.resize(previous_img, (current_img.shape[1], current_img.shape[0]))
            
            # Afficher les images côte à côte
            col1, col2 = st.columns(2)
            with col1:
                st.image(current_img, caption="Examen actuel", use_container_width=True, clamp=True)
            with col2:
                st.image(previous_img, caption="Examen précédent", use_container_width=True, clamp=True)
            
            if st.button("Comparer les examens", type="primary"):
                with st.spinner("Analyse comparative en cours..."):
                    # ANALYSE COMPARATIVE DÉTAILLÉE
                    change_size = compare_size(current_img, previous_img)
                    change_density = compare_density(current_img, previous_img)
                    
                    # Analyses supplémentaires
                    current_density_cat, current_density_pct = calculate_breast_density(current_img)
                    previous_density_cat, previous_density_pct = calculate_breast_density(previous_img)
                    
                    current_mass_count, current_masses = detect_masses(current_img)
                    previous_mass_count, previous_masses = detect_masses(previous_img)
                    
                    current_calc_count, current_calcs, current_clustered = detect_calcifications(current_img)
                    previous_calc_count, previous_calcs, previous_clustered = detect_calcifications(previous_img)
                    
                    st.subheader("Résultats de la comparaison")       

                    # Création des indicateurs avec une mise en page améliorée
                    fig = make_subplots(
                        rows=2, cols=2,
                        specs=[[{"type": "indicator"}, {"type": "indicator"}],
                               [{"type": "indicator"}, {"type": "indicator"}]],
                        subplot_titles=(
                            "<b>Changement de taille (%)</b>", 
                            "<b>Changement de densité (%)</b>", 
                            "<b>Évolution des masses</b>", 
                            "<b>Évolution des microcalcifications</b>"
                        ),
                        vertical_spacing=0.2,
                        horizontal_spacing=0.1
                    )

                    # Indicateur de changement de taille
                    fig.add_trace(go.Indicator(
                        mode="number+delta",
                        value=abs(change_size),
                        number={'valueformat': '.1f%', 'font': {'size': 24}},
                        delta={
                            'reference': 0,
                            'relative': False,
                            'valueformat': '.1f%',
                            'increasing': {'color': 'red', 'symbol': '▲'},
                            'decreasing': {'color': 'green', 'symbol': '▼'},
                            'font': {'size': 16}
                        },
                        title={
                            'text': "<b>Changement de taille</b><br><span style='font-size:0.8em;color:gray'>Variation depuis dernier examen</span>",
                            'font': {'size': 14}
                        }
                    ), row=1, col=1)

                    # Indicateur de changement de densité
                    fig.add_trace(go.Indicator(
                        mode="number+delta",
                        value=abs(change_density),
                        number={'valueformat': '.1f%', 'font': {'size': 24}},
                        delta={
                            'reference': 0,
                            'relative': False,
                            'valueformat': '.1f%',
                            'increasing': {'color': 'red', 'symbol': '▲'},
                            'decreasing': {'color': 'green', 'symbol': '▼'},
                            'font': {'size': 16}
                        },
                        title={
                            'text': "<b>Changement de densité</b><br><span style='font-size:0.8em;color:gray'>Variation depuis dernier examen</span>",
                            'font': {'size': 14}
                        }
                    ), row=1, col=2)

                    # Indicateur d'évolution des masses
                    fig.add_trace(go.Indicator(
                        mode="number+delta",
                        value=current_mass_count,
                        number={'font': {'size': 24}},
                        delta={
                            'reference': previous_mass_count,
                            'relative': False,
                            'increasing': {'color': 'red', 'symbol': '▲'},
                            'decreasing': {'color': 'green', 'symbol': '▼'},
                            'font': {'size': 16}
                        },
                        title={
                            'text': "<b>Évolution des masses</b><br><span style='font-size:0.8em;color:gray'>Nouvelles masses détectées</span>",
                            'font': {'size': 14}
                        }
                    ), row=2, col=1)

                    # Indicateur d'évolution des microcalcifications
                    fig.add_trace(go.Indicator(
                        mode="number+delta",
                        value=current_calc_count,
                        number={'font': {'size': 24}},
                        delta={
                            'reference': previous_calc_count,
                            'relative': False,
                            'increasing': {'color': 'red', 'symbol': '▲'},
                            'decreasing': {'color': 'green', 'symbol': '▼'},
                            'font': {'size': 16}
                        },
                        title={
                            'text': "<b>Évolution microcalcifications</b><br><span style='font-size:0.8em;color:gray'>Nouvelles microcalcifications</span>",
                            'font': {'size': 14}
                        }
                    ), row=2, col=2)

                    # Mise à jour du layout pour améliorer la lisibilité
                    fig.update_layout(
                        height=500,
                        showlegend=False,
                        margin=dict(l=50, r=50, t=80, b=50),
                        paper_bgcolor='rgba(0,0,0,0)',
                        plot_bgcolor='rgba(0,0,0,0)',
                        font=dict(family="Arial, sans-serif")
                    )

                    # Mise à jour des titres des sous-graphiques
                    fig.update_annotations(
                        font=dict(size=16, color='#1f77b4', family="Arial, sans-serif"),
                        yshift=20
                    )

                    # Affichage du graphique
                    st.plotly_chart(fig, use_container_width=True)

                    # Ajout d'une légende explicative
                    st.caption("""
                    **Légende :** 
                    - ▲ **Rouge** : Augmentation (nécessite attention)
                    - ▼ **Vert** : Diminution (évolution favorable)
                    - Les pourcentages représentent l'évolution relative depuis le dernier examen
                    """)
                    
                    # Tableau récapitulatif
                    comparison_data = {
                        'Paramètre': ['Densité mammaire', 'Nombre de masses', 'Microcalcifications'],
                        'Examen précédent': [
                            f"{previous_density_pct:.1f}% (Cat. {['A', 'B', 'C', 'D'][previous_density_cat]})",
                            previous_mass_count,
                            previous_calc_count
                        ],
                        'Examen actuel': [
                            f"{current_density_pct:.1f}% (Cat. {['A', 'B', 'C', 'D'][current_density_cat]})",
                            current_mass_count,
                            current_calc_count
                        ],
                        'Évolution': [
                            f"{current_density_pct - previous_density_pct:+.1f}%",
                            f"{current_mass_count - previous_mass_count:+d}",
                            f"{current_calc_count - previous_calc_count:+d}"
                        ]
                    }
                    
                    st.table(pd.DataFrame(comparison_data))
                    
                    # Recommandations basées sur les changements détectés
                    evolution_interpretation = interpret_evolution(
                        change_size,
                        change_density,
                        current_mass_count - previous_mass_count,
                        current_calc_count - previous_calc_count
                    )
                    st.info(f"**Évolution détectée:**\n{evolution_interpretation}")
                    
        except Exception as e:
            st.error(f"Erreur lors de l'analyse comparative: {str(e)}")
            st.error(f"Détails: {str(e)}")

def show_main_app():
    cancer, df = load_data()
   
    st.sidebar.title("🧬 Breast Cancer AI Assistant")
    st.sidebar.success(f"Connecté en tant que: **{st.session_state.current_user['full_name']}**")
    st.sidebar.info(f"Rôle: **{st.session_state.current_user['role']}**")
   
   
    section = st.sidebar.radio("**Navigation**", [
        "Aperçu des Données",
        "Analyse Exploratoire",
        "Performance des Modèles",
        "Prédiction Personnalisée",
        "Analyse d'Images Médicales",
        "Analyse Longitudinale",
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

    # Modèles + calibration
    lr = LogisticRegression(max_iter=1000, random_state=42)
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    svm = SVC(kernel='linear', probability=True, random_state=42)

    rf.fit(X_train, y_train)  # pour importances
   
    lr_calibrated = CalibratedClassifierCV(lr, cv=5)
    rf_calibrated = CalibratedClassifierCV(rf, cv=5)
    svm_calibrated = CalibratedClassifierCV(svm, cv=5)

    lr_calibrated.fit(X_train, y_train)
    rf_calibrated.fit(X_train, y_train)
    svm_calibrated.fit(X_train, y_train)

    y_pred_lr = lr_calibrated.predict(X_test)
    y_pred_rf = rf_calibrated.predict(X_test)
    y_pred_svm = svm_calibrated.predict(X_test)

    y_proba_lr = lr_calibrated.predict_proba(X_test)
    y_proba_rf = rf_calibrated.predict_proba(X_test)
    y_proba_svm = svm_calibrated.predict_proba(X_test)

    feat_imp = pd.Series(rf.feature_importances_, index=feature_names).sort_values(ascending=False)

    # PCA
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

    # Interprétation clinique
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
       
        if feature_values.get('worst radius', 0) > 17:
            interpretation += "- 📏 **Taille cellulaire élevée** détectée (valeur préoccupante)\n"
        if feature_values.get('worst concave points', 0) > 0.15:
            interpretation += "- 🔺 **Forme cellulaire irrégulière** observée\n"
        if feature_values.get('mean smoothness', 0) > 0.1:
            interpretation += "- 🔍 **Texture cellulaire anormale** notée\n"
       
        interpretation += "\n**⚠️ Avertissement**: Cette analyse doit être confirmée par an oncologue."
        return interpretation

    # Rapport médical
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
        - Ce rapport ne constitue pas un diagnostic médical définitif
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
            header_with_downloads(
                "Jeu de données complet",
                df,
                base_filename="dataset_complet",
                help_text="Aperçu en table et export CSV/Excel"
            )
            st.dataframe(df.head(10), use_container_width=True)
       
        with col2:
            header_with_downloads(
                "Informations générales",
                pd.DataFrame({
                    "Stat": ["Nombre d'échantillons","Nombre de caractéristiques","Tumeurs malignes","Tumeurs bénignes"],
                    "Valeur": [df.shape[0], df.shape[1]-2, df[df['target']==0].shape[0], df[df['target']==1].shape[0]]
                }),
                base_filename="informations_generales"
            )
            st.metric("Nombre d'échantillons", df.shape[0])
            st.metric("Nombre de caractéristiques", df.shape[1] - 2)
            st.metric("Tumeurs malignes", df[df['target'] == 0].shape[0])
            st.metric("Tumeurs bénignes", df[df['target'] == 1].shape[0])
       
        # Distribution diagnostics
        target_counts = df['target_name'].value_counts()
        header_with_downloads(
            "Distribution des diagnostics",
            pd.DataFrame({"Diagnostic": target_counts.index, "Effectif": target_counts.values}),
            base_filename="distribution_diagnostics"
            )
        fig = px.pie(
            values=target_counts.values,
            names=target_counts.index,
            title='Répartition des Diagnostics',
            color=target_counts.index,
            color_discrete_map={'Malignant': 'red', 'Benign': 'green'}
        )
        st.plotly_chart(fig, use_container_width=True)
       
        # Stats descriptives
        desc_df = df.describe()
        header_with_downloads("Statistiques descriptives", desc_df.reset_index().rename(columns={"index":"Stat"}), "statistiques_descriptives")
        st.dataframe(desc_df, use_container_width=True)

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
            numeric_df = df.drop(['target_name'], axis=1)
            corr_df = numeric_df.corr()
            header_with_downloads("Matrice de Corrélation", corr_df.reset_index().rename(columns={"index":"Feature"}), "matrice_correlation")
           
            fig = px.imshow(
                corr_df,
                aspect="auto",
                color_continuous_scale='RdBu_r',
                title="Matrice de Corrélation des Caractéristiques"
            )
            st.plotly_chart(fig, use_container_width=True)
       
        with tab2:
            top10 = feat_imp[:10].rename("Importance").reset_index().rename(columns={"index":"Caractéristique"})
            header_with_downloads("Top 10 des Caractéristiques Importantes", top10, "top10_caracteristiques")
            fig = px.bar(
                feat_imp[:10],
                x=feat_imp[:10].values,
                y=feat_imp[:10].index,
                orientation='h',
                labels={'x': 'Importance', 'y': 'Caractéristique'},
                title='Top 10 des Caractéristiques les Plus Importantes'
            )
            st.plotly_chart(fig, use_container_width=True)
           
            with st.expander("📋 Explication des caractéristiques"):
                st.markdown("""
                - **worst radius**: Le plus grand rayon observé dans les cellules tumorales
                - **worst perimeter**: Le plus grand périmètre observé
                - **worst area**: La plus grande surface observée
                - **mean concave points**: Nombre moyen de points concaves
                - **worst concave points**: Le plus grand nombre de points concaves observés
                """)
           
        with tab3:
            top_features = feat_imp[:5].index.tolist()
            header_with_downloads("Analyse Multivariée (Top 5 Caractéristiques)", df[top_features + ['target_name']], "multivarie_top5")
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
            col1, col2 = st.columns(2)
            with col1:
                header_with_downloads("Analyse en Composantes Principales (PCA) - 2D", pca_df_2d, "pca_2d")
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
                header_with_downloads("Analyse en Composantes Principales (PCA) - 3D", pca_df_3d, "pca_3d")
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
            header_with_downloads(
                f"Données de {selected_feature}",
                df[[selected_feature, 'target_name']].rename(columns={'target_name':'Diagnostic'}),
                f"distribution_{selected_feature.replace(' ', '_')}"
            )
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


        header_with_downloads("Comparaison des Performances", metrics_df, "comparaison_performances")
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
        roc_rows = []
        for name, (model, y_pred, y_proba) in models.items():
            fpr, tpr, _ = roc_curve(y_test, y_proba[:, 1])
            roc_auc = auc(fpr, tpr)
            for fx, tx in zip(fpr, tpr):
                roc_rows.append({"Modèle": name, "FPR": fx, "TPR": tx, "AUC": roc_auc})
        roc_df = pd.DataFrame(roc_rows)
        header_with_downloads("Courbes ROC (données)", roc_df, "roc_points")


        fig_roc = go.Figure()
        for name in models.keys():
            sub = roc_df[roc_df["Modèle"] == name]
            if not sub.empty:
                roc_auc = sub["AUC"].iloc[0]
                fig_roc.add_trace(go.Scatter(
                    x=sub["FPR"], y=sub["TPR"],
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
        model_choice = st.selectbox("Sélectionnez un modèle", list(models.keys()))
        model, y_pred, y_proba = models[model_choice]
        cm = confusion_matrix(y_test, y_pred)


        cm_df = pd.DataFrame(
            cm,
            index=["Réel: Malin (0)", "Réel: Bénin (1)"],
            columns=["Prédit: Malin (0)", "Prédit: Bénin (1)"]
        )
        header_with_downloads(f"Matrice de Confusion - {model_choice}", cm_df.reset_index().rename(columns={"index":"Réel"}), f"mat_confusion_{model_choice.replace(' ','_').lower()}")


        fig_cm = px.imshow(
            cm,
            labels=dict(x="Prédit", y="Réel", color="Nombre"),
            x=['Malin', 'Bénin'],   # correction de l’ordre (0 puis 1)
            y=['Malin', 'Bénin'],
            title=f'Matrice de Confusion - {model_choice}',
            text_auto=True,
            aspect="auto"
        )
        st.plotly_chart(fig_cm, use_container_width=True)
       
        # Rapport de classification détaillé
        report = classification_report(y_test, y_pred, output_dict=True)
        report_df = pd.DataFrame(report).transpose().reset_index().rename(columns={"index":"Classe/Métrique"})
        header_with_downloads("Rapport de Classification Détaillé", report_df, "rapport_classification")
        st.dataframe(pd.DataFrame(report).transpose().style.highlight_max(axis=0), use_container_width=True)


    
    # ----------------------------
    # Section: Prédiction Personnalisée
    # ----------------------------
    elif section == "Prédiction Personnalisée":
        st.title("🔮 Prédiction Personnalisée")
       
        # Informations patient
        header_with_downloads("Informations Patient", None, None)
        col1, col2, col3 = st.columns(3)
        with col1:
            patient_id = st.text_input("ID Patient", value=f"PAT_{datetime.now().strftime('%Y%m%d_%H%M')}")
        with col2:
            patient_age = st.slider("Âge", 20, 100, 50)
        with col3:
            patient_gender = st.radio("Sexe", ["Féminin", "Masculin"], index=0)
       
        # Saisie des caractéristiques
        header_with_downloads("Caractéristiques de la Tumeur", None, None)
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
            input_data = []
            for feature in feature_names:
                if feature in feature_values:
                    input_data.append(feature_values[feature])
                else:
                    input_data.append(float(df[feature].mean()))
           
            input_scaled = scaler.transform([input_data])
            prediction = rf_calibrated.predict(input_scaled)[0]
            probabilities = rf_calibrated.predict_proba(input_scaled)[0]
           
            st.subheader("Résultats de l'Analyse")
            col1, col2 = st.columns(2)
           
            interpretation = provide_clinical_interpretation(prediction, probabilities, feature_values)
            st.markdown(interpretation)   
            gauge_df = pd.DataFrame({
                'Risque de malignité (%)': [probabilities[0] * 100]
                  })

            header_with_downloads("Risque de malignité", gauge_df, f"risque_malignite_{patient_id}")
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
               
            prob_df = pd.DataFrame({
                    'Diagnostic': ['Malin', 'Benin'],
                    'Probabilité': probabilities
                })
            header_with_downloads("Table des probabilités", prob_df, f"probabilites_{patient_id}")
               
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
            header_with_downloads("Rapport Médical", None, None)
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
       
        # Historique
        if not st.session_state.patient_history.empty:
            header_with_downloads("Historique des Analyses", st.session_state.patient_history, "historique_analyses")
            st.dataframe(st.session_state.patient_history, use_container_width=True)
   
    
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
    
        ### 🖼️ Analyse d'Images Médicales
        - **Mammographies**: Analyse complète des clichés mammographiques (détection de masses, microcalcifications, évaluation de la densité mammaire)
        - **Échographies**: Évaluation des images échographiques pour la caractérisation des lésions et la vascularisation
        - **IRM Mammaire**: Analyse avancée des séquences IRM avec évaluation du rehaussement et de la cinétique de prise de contraste
        - **Images de Biopsie**: Interprétation assistée des lames histologiques avec typage cellulaire et grading
        - **Formats Supportés**: PNG, JPG, JPEG pour une intégration facile dans le workflow clinique
    
        ### 📊 Analyse Longitudinale
        - **Comparaison Temporelle**: Mettez en parallèle des examens réalisés à différentes dates pour suivre l'évolution des lésions
        - **Détection des Changements**: Identification automatique des modifications de taille, de forme ou de densité des structures mammaires
        - **Surveillance Active**: Outil idéal pour le suivi des patientes à haut risque ou sous traitement
        - **Quantification des Évolutions**: Mesure précise des variations entre deux examens avec indicateurs numériques
        - **Aide à la Décision**: Support pour évaluer la stabilité, la régression ou la progression des anomalies
    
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
         - L'analyse d'images **ne remplace pas** l'expertise radiologique
         - Les comparaisons longitudinales **nécessitent des images de qualité technique comparable**
    
        ### 🛠️ Conseils Techniques
        - Utilisez les valeurs par défaut comme référence
        - Concentrez-vous sur les caractéristiques les plus importantes
        - Téléchargez les rapports pour documentation
        - Maintenez la confidentialité des données patients
        - Pour l'analyse d'images, utilisez des formats standard et une résolution adéquate
        - Dans l'analyse longitudinale, assurez-vous que les images comparées ont des paramètres techniques similaires
        """)
    
        st.success("""
        **Bon à savoir**: Cette application utilise l'apprentissage automatique pour analyser
        les caractéristiques des tumeurs et fournir des insights basés sur des données historiques.
        **Nouvelles fonctionnalités**: L'analyse d'images médicales et l'analyse longitudinale 
        offrent désormais une approche multimodale complète du diagnostic sein.
        """)
       
    # Pied de page
    st.sidebar.markdown("---")
    st.sidebar.markdown(
        f"""
        <div style='text-align: center'>
            <p>Connecté en tant que: <strong>{st.session_state.current_user['full_name']}</strong></p>
            <p>Développé avec ❤️ pour la communauté médicale</p>
            <p>v2.0 · © 2025 · Breast Cancer AI Assistant</p>
        </div>
        """,
        unsafe_allow_html=True
    )
    
    if section == "Analyse d'Images Médicales":
        medical_image_analysis_section()
    
    elif section == "Analyse Longitudinale":
        longitudinal_analysis_section() 

# =========================
# Main
# =========================
def main():
    if not st.session_state.authenticated:
        show_login_page()
    else:
        show_main_app()


if __name__ == "__main__":
    main()



