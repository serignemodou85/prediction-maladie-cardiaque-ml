import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
import joblib
import os

#chargement et Nettoyer les Données 
def load_and_clean_data():
    df = pd.read_csv('data/heart.csv')
    
    print(f"Forme des données: {df.shape}")
    print(f"Colonnes: {df.columns.tolist()}")
    print(f"Types de données:\n{df.dtypes}")
    print(f"Valeurs manquantes:\n{df.isnull().sum()}")
    
    # Vérification des valeurs uniques pour chaque colonne
    print("\nValeurs uniques par colonne:")
    for col in df.columns:
        print(f"{col}: {df[col].unique()}")
    
    # Distribution de la variable cible
    print(f"\nDistribution de la variable cible:\n{df['target'].value_counts()}")
    
    return df
#Préparation des Features

def prepare_features(df):
    """Prépare les features pour l'entraînement"""
    # Séparation des features et de la variable cible
    X = df.drop('target', axis=1)
    y = df['target']
    
    # Division en ensembles d'entraînement et de test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Standardisation des features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler

def train_models(X_train, X_test, y_train, y_test):
    models = {
        'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
        'Random Forest': RandomForestClassifier(random_state=42, n_estimators=100)
    }
    
    results = {}
    
    for name, model in models.items():
        print(f"\n=== Entraînement du modèle: {name} ===")
        
        # Entraînement
        model.fit(X_train, y_train)
        
        # Prédictions
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        # Évaluation
        accuracy = accuracy_score(y_test, y_pred)
        roc_auc = roc_auc_score(y_test, y_pred_proba)
        
        # Validation croisée
        cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='accuracy')
        
        results[name] = {
            'model': model,
            'accuracy': accuracy,
            'roc_auc': roc_auc,
            'cv_mean': cv_scores.mean(),
            'cv_std': cv_scores.std(),
            'y_pred': y_pred,
            'y_pred_proba': y_pred_proba
        }
        
        print(f"Accuracy: {accuracy:.4f}")
        print(f"ROC AUC: {roc_auc:.4f}")
        print(f"CV Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
        print(f"Rapport de classification:\n{classification_report(y_test, y_pred)}")
    
    return results

def optimize_best_model(X_train, y_train, best_model_name):
    print(f"\n=== Optimisation du modèle {best_model_name} ===")
    
    if best_model_name == 'Random Forest':
        param_grid = {
            'n_estimators': [50, 100, 200], # Nb d'arbres
            'max_depth': [None, 10, 20, 30], # Complexité
            'min_samples_split': [2, 5, 10], # Contrôle surapprentissage
            'min_samples_leaf': [1, 2, 4]  # Robustesse
        }
        model = RandomForestClassifier(random_state=42)
    else:
        param_grid = {
            'C': [0.1, 1, 10, 100],
            'penalty': ['l1', 'l2'],
            'solver': ['liblinear', 'saga']
        }
        model = LogisticRegression(random_state=42, max_iter=1000)
    
    grid_search = GridSearchCV(
        model, param_grid, cv=5, scoring='accuracy', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    print(f"Meilleurs paramètres: {grid_search.best_params_}")
    print(f"Meilleur score CV: {grid_search.best_score_:.4f}")
    
    return grid_search.best_estimator_

#Sauvegarde le modèle et le scaler
def save_model(model, scaler, model_name):
    # Créer le dossier model s'il n'existe pas
    os.makedirs('model', exist_ok=True)
    
    # Sauvegarder le modèle
    model_path = f'model/{model_name.lower().replace(" ", "_")}.pkl'
    joblib.dump(model, model_path)
    print(f"Modèle sauvegardé: {model_path}")
    
    # Sauvegarder le scaler
    scaler_path = 'model/scaler.pkl'
    joblib.dump(scaler, scaler_path)
    print(f"Scaler sauvegardé: {scaler_path}")

def main():
    print("=== PRÉDICTION DE MALADIE CARDIAQUE ===\n")
    
    # 1. Chargement et nettoyage des données
    df = load_and_clean_data()
    
    # 2. Préparation des features
    X_train, X_test, y_train, y_test, scaler = prepare_features(df)
    
    # 3. Entraînement des modèles
    results = train_models(X_train, X_test, y_train, y_test)
    
    # 4. Sélection du meilleur modèle
    best_model_name = max(results.keys(), key=lambda k: results[k]['roc_auc'])
    print(f"\n=== MEILLEUR MODÈLE: {best_model_name} ===")
    print(f"ROC AUC: {results[best_model_name]['roc_auc']:.4f}")
    
    # 5. Optimisation du meilleur modèle
    optimized_model = optimize_best_model(X_train, y_train, best_model_name)
    
    # 6. Évaluation du modèle optimisé
    y_pred_opt = optimized_model.predict(X_test)
    y_pred_proba_opt = optimized_model.predict_proba(X_test)[:, 1]
    
    accuracy_opt = accuracy_score(y_test, y_pred_opt)
    roc_auc_opt = roc_auc_score(y_test, y_pred_proba_opt)
    
    print(f"\n=== PERFORMANCES DU MODÈLE OPTIMISÉ ===")
    print(f"Accuracy: {accuracy_opt:.4f}")
    print(f"ROC AUC: {roc_auc_opt:.4f}")
    print(f"Rapport de classification:\n{classification_report(y_test, y_pred_opt)}")
    
    # 7. Sauvegarde du modèle
    save_model(optimized_model, scaler, best_model_name)
    
    # 8. Sauvegarde des informations sur les features
    feature_names = df.drop('target', axis=1).columns.tolist()
    feature_info = {
        'feature_names': feature_names,
        'target_name': 'target',
        'model_type': best_model_name,
        'accuracy': accuracy_opt,
        'roc_auc': roc_auc_opt
    }
    
    feature_info_path = 'model/feature_info.pkl'
    joblib.dump(feature_info, feature_info_path)
    print(f"Informations sur les features sauvegardées: {feature_info_path}")
    
    print("\n=== ENTRAÎNEMENT TERMINÉ AVEC SUCCÈS ===")

if __name__ == "__main__":
    main()
