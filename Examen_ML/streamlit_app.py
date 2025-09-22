import streamlit as st
import requests
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import json
from datetime import datetime

# Configuration de la page Streamlit
st.set_page_config(
    page_title="Prédiction de Maladie Cardiaque",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Titre principal
st.title("❤️ Prédiction de Risque de Maladie Cardiaque")
st.markdown("---")

# Sidebar pour la navigation
st.sidebar.title("Navigation")
page = st.sidebar.selectbox(
    "Choisissez une page",
    ["🏠 Prédiction", "📊 Analyse des Données", "ℹ️ À propos"]
)

# Configuration de l'API
API_URL = "http://127.0.0.1:8000"

def check_api_health():
    """Vérifie si l'API FastAPI est accessible"""
    try:
        response = requests.get(f"{API_URL}/health", timeout=5)
        return response.status_code == 200
    except:
        return False

def get_model_info():
    """Récupère les informations sur le modèle depuis l'API"""
    try:
        response = requests.get(f"{API_URL}/model-info", timeout=5)
        if response.status_code == 200:
            return response.json()
        else:
            return None
    except:
        return None

def predict_heart_disease(patient_data):
    """Envoie les données du patient à l'API pour prédiction"""
    try:
        response = requests.post(
            f"{API_URL}/predict",
            json=patient_data,
            timeout=10
        )
        if response.status_code == 200:
            return response.json()
        else:
            st.error(f"Erreur API: {response.status_code}")
            return None
    except requests.exceptions.ConnectionError:
        st.error("❌ Impossible de se connecter à l'API FastAPI. Assurez-vous que l'API est en cours d'exécution.")
        st.info("Pour démarrer l'API, exécutez: uvicorn app.main:app --reload")
        return None
    except Exception as e:
        st.error(f"Erreur lors de la prédiction: {str(e)}")
        return None

def load_sample_data():
    """Charge des données d'exemple depuis le fichier CSV"""
    try:
        df = pd.read_csv('data/heart.csv')
        return df
    except:
        return None

# Page principale - Prédiction
if page == "🏠 Prédiction":
    st.header("🔮 Prédiction de Risque de Maladie Cardiaque")
    
    # Vérification de l'API
    if not check_api_health():
        st.error("❌ L'API FastAPI n'est pas accessible!")
        st.info("Pour démarrer l'API, exécutez dans un terminal:")
        st.code("uvicorn app.main:app --reload")
        st.stop()
    
    # Informations sur le modèle
    model_info = get_model_info()
    if model_info:
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Type de Modèle", model_info.get('model_type', 'N/A'))
        with col2:
            st.metric("Accuracy", f"{model_info.get('accuracy', 0):.3f}")
        with col3:
            st.metric("ROC AUC", f"{model_info.get('roc_auc', 0):.3f}")
    
    st.markdown("---")
    
    # Formulaire de saisie des données
    st.subheader("📋 Données du Patient")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### Informations de base")
        age = st.slider("Âge", 20, 100, 50)
        sex = st.selectbox("Sexe", [("Homme", 1), ("Femme", 0)], format_func=lambda x: x[0])[1]
        
        st.markdown("### Douleur thoracique")
        cp_options = {
            "Typique angine": 0,
            "Angine atypique": 1,
            "Douleur non-angineuse": 2,
            "Asymptomatique": 3
        }
        cp = st.selectbox("Type de douleur thoracique", list(cp_options.keys()))
        cp_value = cp_options[cp]
        
        trestbps = st.slider("Pression artérielle au repos (mm Hg)", 90, 200, 130)
        chol = st.slider("Cholestérol sérique (mg/dl)", 100, 600, 200)
        
    with col2:
        st.markdown("### Tests médicaux")
        fbs = st.selectbox("Glycémie à jeun > 120 mg/dl", [("Non", 0), ("Oui", 1)], format_func=lambda x: x[0])[1]
        
        restecg_options = {
            "Normal": 0,
            "Anomalie onde ST-T": 1,
            "Hypertrophie ventriculaire gauche": 2
        }
        restecg = st.selectbox("Résultats ECG au repos", list(restecg_options.keys()))
        restecg_value = restecg_options[restecg]
        
        thalach = st.slider("Fréquence cardiaque maximale", 70, 200, 150)
        exang = st.selectbox("Angine d'effort", [("Non", 0), ("Oui", 1)], format_func=lambda x: x[0])[1]
        
        oldpeak = st.slider("Dépression ST induite par l'exercice", 0.0, 6.0, 1.0, 0.1)
        
        slope_options = {
            "Montant": 0,
            "Plat": 1,
            "Descendant": 2
        }
        slope = st.selectbox("Pente du segment ST", list(slope_options.keys()))
        slope_value = slope_options[slope]
        
        ca = st.slider("Nombre de vaisseaux principaux colorés", 0, 4, 0)
        
        thal_options = {
            "Normal": 0,
            "Défaut fixe": 1,
            "Défaut réversible": 2,
            "Autre": 3
        }
        thal = st.selectbox("Thalassémie", list(thal_options.keys()))
        thal_value = thal_options[thal]
    
    # Bouton de prédiction
    if st.button("🔮 Prédire le Risque", type="primary", use_container_width=True):
        with st.spinner("Analyse en cours..."):
            # Préparation des données pour l'API
            patient_data = {
                "age": age,
                "sex": sex,
                "cp": cp_value,
                "trestbps": trestbps,
                "chol": chol,
                "fbs": fbs,
                "restecg": restecg_value,
                "thalach": thalach,
                "exang": exang,
                "oldpeak": oldpeak,
                "slope": slope_value,
                "ca": ca,
                "thal": thal_value
            }
            
            # Appel à l'API
            result = predict_heart_disease(patient_data)
            
            if result:
                st.success("✅ Prédiction terminée!")
                
                # Affichage des résultats
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    if result['prediction'] == 1:
                        st.error("🚨 RISQUE ÉLEVÉ")
                        st.markdown("**Le patient présente un risque élevé de maladie cardiaque.**")
                    else:
                        st.success("✅ RISQUE FAIBLE")
                        st.markdown("**Le patient présente un risque faible de maladie cardiaque.**")
                
                with col2:
                    st.metric("Probabilité", f"{result['probability']:.1%}")
                    st.metric("Niveau de risque", result['risk_level'])
                
                with col3:
                    st.metric("Confiance", result['confidence'])
                
                # Graphique de probabilité
                fig = go.Figure()
                fig.add_trace(go.Indicator(
                    mode="gauge+number+delta",
                    value=result['probability'] * 100,
                    domain={'x': [0, 1], 'y': [0, 1]},
                    title={'text': "Probabilité de Maladie Cardiaque (%)"},
                    delta={'reference': 50},
                    gauge={
                        'axis': {'range': [None, 100]},
                        'bar': {'color': "darkblue"},
                        'steps': [
                            {'range': [0, 30], 'color': "lightgreen"},
                            {'range': [30, 70], 'color': "yellow"},
                            {'range': [70, 100], 'color': "red"}
                        ],
                        'threshold': {
                            'line': {'color': "red", 'width': 4},
                            'thickness': 0.75,
                            'value': 70
                        }
                    }
                ))
                fig.update_layout(height=300)
                st.plotly_chart(fig, use_container_width=True)
                
                # Détails des données du patient
                with st.expander("📊 Détails des données du patient"):
                    df_patient = pd.DataFrame([patient_data])
                    st.dataframe(df_patient.T, use_container_width=True)
                
                # Recommandations
                st.markdown("---")
                st.subheader("💡 Recommandations")
                if result['prediction'] == 1:
                    st.warning("""
                    **Actions recommandées :**
                    - Consultation cardiologique urgente
                    - Tests supplémentaires (échographie, coronarographie)
                    - Modification du mode de vie
                    - Surveillance médicale régulière
                    """)
                else:
                    st.info("""
                    **Actions recommandées :**
                    - Maintenir un mode de vie sain
                    - Contrôles médicaux réguliers
                    - Surveillance des facteurs de risque
                    """)

# Page Analyse des Données
elif page == "📊 Analyse des Données":
    st.header("📊 Analyse des Données de Maladie Cardiaque")
    
    # Chargement des données
    df = load_sample_data()
    if df is None:
        st.error("Impossible de charger les données d'exemple.")
        st.stop()
    
    # Statistiques générales
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Nombre de patients", len(df))
    with col2:
        st.metric("Patients avec maladie", df['target'].sum())
    with col3:
        st.metric("Patients sans maladie", len(df) - df['target'].sum())
    with col4:
        st.metric("Taux de maladie", f"{df['target'].mean():.1%}")
    
    # Distribution de la variable cible
    fig_target = px.pie(
        values=df['target'].value_counts().values,
        names=['Sans maladie', 'Avec maladie'],
        title="Distribution de la Variable Cible"
    )
    st.plotly_chart(fig_target, use_container_width=True)
    
    # Analyse des features numériques
    st.subheader("📈 Analyse des Variables Numériques")
    
    numeric_cols = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']
    fig_numeric = make_subplots(
        rows=2, cols=3,
        subplot_titles=numeric_cols,
        specs=[[{"secondary_y": False}, {"secondary_y": False}, {"secondary_y": False}],
               [{"secondary_y": False}, {"secondary_y": False}, {"secondary_y": False}]]
    )
    
    for i, col in enumerate(numeric_cols):
        row = i // 3 + 1
        col_pos = i % 3 + 1
        
        fig_numeric.add_trace(
            go.Histogram(x=df[col], name=col, showlegend=False),
            row=row, col=col_pos
        )
    
    fig_numeric.update_layout(height=600, title_text="Distribution des Variables Numériques")
    st.plotly_chart(fig_numeric, use_container_width=True)
    
    # Corrélation avec la variable cible
    st.subheader("🔗 Corrélation avec la Maladie Cardiaque")
    
    correlations = []
    for col in numeric_cols:
        corr = df[col].corr(df['target'])
        correlations.append({'Variable': col, 'Corrélation': corr})
    
    corr_df = pd.DataFrame(correlations)
    fig_corr = px.bar(
        corr_df, x='Variable', y='Corrélation',
        title="Corrélation avec la Variable Cible",
        color='Corrélation',
        color_continuous_scale='RdBu'
    )
    st.plotly_chart(fig_corr, use_container_width=True)

# Page À propos
elif page == "ℹ️ À propos":
    st.header("ℹ️ À propos de l'Application")
    
    st.markdown("""
    ## 🎯 Objectif
    Cette application permet de prédire le risque de maladie cardiaque chez un patient 
    en se basant sur ses données médicales.
    
    ## 🏗️ Architecture
    - **Backend** : API FastAPI qui traite les données et effectue les prédictions
    - **Frontend** : Interface Streamlit qui permet la saisie des données et l'affichage des résultats
    
    ## 📊 Données
    L'application utilise le dataset "Heart Disease" qui contient des informations médicales 
    de patients avec ou sans maladie cardiaque.
    
    ## 🚀 Utilisation
    1. Assurez-vous que l'API FastAPI est en cours d'exécution
    2. Renseignez les données du patient dans le formulaire
    3. Cliquez sur "Prédire le Risque" pour obtenir la prédiction
    
    ## 🔧 Technologies
    - **FastAPI** : API REST pour le backend
    - **Streamlit** : Interface utilisateur
    - **Scikit-learn** : Modèles de machine learning
    - **Plotly** : Visualisations interactives
    """)
    
    st.markdown("---")
    st.markdown("**Développé pour l'examen de Machine Learning**")

# Footer
st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: gray;'>"
    "Application de Prédiction de Maladie Cardiaque | "
    f"Développé le {datetime.now().strftime('%d/%m/%Y')}"
    "</div>",
    unsafe_allow_html=True
) 