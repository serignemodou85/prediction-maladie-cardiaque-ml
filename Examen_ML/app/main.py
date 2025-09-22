from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib
import numpy as np
import os
from typing import List, Dict, Any

# Création de l'application FastAPI
app = FastAPI(
    title="API de Prédiction de Maladie Cardiaque",
    description="API pour prédire le risque de maladie cardiaque basée sur des données médicales",
    version="1.0.0"
)

# Configuration CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Modèle Pydantic pour les données d'entrée
class HeartDiseaseInput(BaseModel):
    age: int
    sex: int  # 1 = male, 0 = female
    cp: int  # chest pain type (0-3)
    trestbps: int  # resting blood pressure
    chol: int  # serum cholesterol
    fbs: int  # fasting blood sugar > 120 mg/dl (1 = true, 0 = false)
    restecg: int  # resting electrocardiographic results (0-2)
    thalach: int  # maximum heart rate achieved
    exang: int  # exercise induced angina (1 = yes, 0 = no)
    oldpeak: float  # ST depression induced by exercise
    slope: int  # slope of peak exercise ST segment (0-2)
    ca: int  # number of major vessels colored by fluoroscopy (0-4)
    thal: int  # thalassemia (0-3)

# Modèle Pydantic pour la réponse
class HeartDiseasePrediction(BaseModel):
    prediction: int
    probability: float
    risk_level: str
    confidence: str

# Variables globales pour le modèle et le scaler
model = None
scaler = None
feature_info = None

def load_model():
    """Charge le modèle entraîné et le scaler"""
    global model, scaler, feature_info
    
    try:
        # Charger le modèle
        model_files = [f for f in os.listdir('model') if f.endswith('.pkl') and 'feature_info' not in f and 'scaler' not in f]
        if not model_files:
            raise FileNotFoundError("Aucun modèle trouvé dans le dossier 'model'")
        
        model_path = os.path.join('model', model_files[0])
        model = joblib.load(model_path)
        
        # Charger le scaler
        scaler_path = os.path.join('model', 'scaler.pkl')
        scaler = joblib.load(scaler_path)
        
        # Charger les informations sur les features
        feature_info_path = os.path.join('model', 'feature_info.pkl')
        feature_info = joblib.load(feature_info_path)
        
        print(f"Modèle chargé: {model_path}")
        print(f"Scaler chargé: {scaler_path}")
        print(f"Informations sur les features chargées: {feature_info_path}")
        
    except Exception as e:
        print(f"Erreur lors du chargement du modèle: {e}")
        raise

@app.on_event("startup")
async def startup_event():
    """Événement de démarrage de l'application"""
    load_model()

@app.get("/")
async def root():
    """Route racine"""
    return {
        "message": "API de Prédiction de Maladie Cardiaque",
        "version": "1.0.0",
        "status": "active"
    }

@app.get("/health")
async def health_check():
    """Vérification de l'état de l'API"""
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "scaler_loaded": scaler is not None
    }

@app.get("/model-info")
async def get_model_info():
    """Informations sur le modèle"""
    if feature_info is None:
        raise HTTPException(status_code=500, detail="Modèle non chargé")
    
    return {
        "model_type": feature_info.get('model_type', 'Unknown'),
        "accuracy": feature_info.get('accuracy', 0),
        "roc_auc": feature_info.get('roc_auc', 0),
        "features": feature_info.get('feature_names', []),
        "target": feature_info.get('target_name', 'target')
    }

@app.post("/predict", response_model=HeartDiseasePrediction)
async def predict_heart_disease(input_data: HeartDiseaseInput):
    """Prédiction de maladie cardiaque"""
    if model is None or scaler is None:
        raise HTTPException(status_code=500, detail="Modèle non chargé")
    
    try:
        # Conversion des données d'entrée en array numpy
        features = np.array([
            input_data.age, input_data.sex, input_data.cp, input_data.trestbps,
            input_data.chol, input_data.fbs, input_data.restecg, input_data.thalach,
            input_data.exang, input_data.oldpeak, input_data.slope, input_data.ca,
            input_data.thal
        ]).reshape(1, -1)
        
        # Standardisation des features
        features_scaled = scaler.transform(features)
        
        # Prédiction
        prediction = model.predict(features_scaled)[0]
        probability = model.predict_proba(features_scaled)[0][1]
        
        # Détermination du niveau de risque
        if probability < 0.3:
            risk_level = "Faible"
            confidence = "Élevée"
        elif probability < 0.7:
            risk_level = "Modéré"
            confidence = "Moyenne"
        else:
            risk_level = "Élevé"
            confidence = "Élevée"
        
        return HeartDiseasePrediction(
            prediction=int(prediction),
            probability=float(probability),
            risk_level=risk_level,
            confidence=confidence
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur lors de la prédiction: {str(e)}")

@app.post("/predict-batch")
async def predict_batch(input_data: List[HeartDiseaseInput]):
    """Prédiction en lot pour plusieurs patients"""
    if model is None or scaler is None:
        raise HTTPException(status_code=500, detail="Modèle non chargé")
    
    try:
        results = []
        
        for patient_data in input_data:
            # Conversion des données d'entrée en array numpy
            features = np.array([
                patient_data.age, patient_data.sex, patient_data.cp, patient_data.trestbps,
                patient_data.chol, patient_data.fbs, patient_data.restecg, patient_data.thalach,
                patient_data.exang, patient_data.oldpeak, patient_data.slope, patient_data.ca,
                patient_data.thal
            ]).reshape(1, -1)
            
            # Standardisation des features
            features_scaled = scaler.transform(features)
            
            # Prédiction
            prediction = model.predict(features_scaled)[0]
            probability = model.predict_proba(features_scaled)[0][1]
            
            # Détermination du niveau de risque
            if probability < 0.3:
                risk_level = "Faible"
            elif probability < 0.7:
                risk_level = "Modéré"
            else:
                risk_level = "Élevé"
            
            results.append({
                "prediction": int(prediction),
                "probability": float(probability),
                "risk_level": risk_level
            })
        
        return {
            "predictions": results,
            "total_patients": len(results)
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur lors de la prédiction en lot: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000) 