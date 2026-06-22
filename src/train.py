import os
import sys
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.model_selection import cross_validate

# Adjust path to allow direct execution of this script from any directory
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from preprocessing import preprocess_data

# Paths for saving models and results
MODEL_DIR = "models"
BEST_MODEL_PATH = os.path.join(MODEL_DIR, "best_model.pkl")
RESULTS_PATH = os.path.join(MODEL_DIR, "model_results.pkl")

def train_and_compare():
    """
    Loads preprocessed data, trains 4 different models with specified hyperparameters,
    evaluates them using 5-fold cross-validation, identifies the best model by F1-score,
    and saves the best model and model performance comparison dictionary.
    """
    print("[Info] Starting model training pipeline...")
    
    # Load the preprocessed data
    X_train, X_test, y_train, y_test, feature_names = preprocess_data()
    
    # Initialize the 4 models with the exact hyperparameters requested
    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, 
            C=1.0, 
            random_state=42
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=5, 
            random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100, 
            max_depth=10, 
            random_state=42
        ),
        "XGBoost": XGBClassifier(
            n_estimators=100, 
            learning_rate=0.1, 
            max_depth=5, 
            use_label_encoder=False, 
            eval_metric='logloss', 
            random_state=42
        )
    }
    
    # Dict to store CV results
    comparison_results = {}
    best_f1 = -1.0
    best_model_name = None
    best_model_obj = None
    
    print("\n" + "="*50)
    print("RUNNING 5-FOLD CROSS-VALIDATION COMPARISON")
    print("="*50)
    
    for name, model in models.items():
        print(f"\n[Training] Evaluating {name}...")
        
        # We perform 5-fold stratified cross-validation on resampled training set
        cv_results = cross_validate(
            model, X_train, y_train, 
            cv=5, 
            scoring=['accuracy', 'precision', 'recall', 'f1'],
            n_jobs=-1
        )
        
        # Calculate mean scores
        mean_accuracy = np.mean(cv_results['test_accuracy'])
        mean_precision = np.mean(cv_results['test_precision'])
        mean_recall = np.mean(cv_results['test_recall'])
        mean_f1 = np.mean(cv_results['test_f1'])
        
        # Store results
        comparison_results[name] = {
            "Accuracy": mean_accuracy,
            "Precision": mean_precision,
            "Recall": mean_recall,
            "F1-Score": mean_f1
        }
        
        print(f"  Accuracy  : {mean_accuracy:.4f}")
        print(f"  Precision : {mean_precision:.4f}")
        print(f"  Recall    : {mean_recall:.4f}")
        print(f"  F1-Score  : {mean_f1:.4f}")
        
        # Keep track of the best model based on F1-Score
        if mean_f1 > best_f1:
            best_f1 = mean_f1
            best_model_name = name
            best_model_obj = model

    print("\n" + "="*50)
    print(f"BEST MODEL IDENTIFIED: {best_model_name} (CV F1-Score: {best_f1:.4f})")
    print("="*50)
    
    # Fit the best model on the complete training set
    print(f"\n[Info] Fitting best model ({best_model_name}) on full training data...")
    best_model_obj.fit(X_train, y_train)
    
    # Save the best model object along with its name to a dictionary wrapper for metadata
    model_metadata = {
        "model_name": best_model_name,
        "model": best_model_obj,
        "features": feature_names
    }
    
    # Ensure models directory exists
    os.makedirs(MODEL_DIR, exist_ok=True)
    
    # Save the best model
    joblib.dump(model_metadata, BEST_MODEL_PATH)
    print(f"[Success] Best model saved to {BEST_MODEL_PATH}")
    
    # Save the comparison results dictionary
    # We include all models details and test sets for visualization later
    joblib.dump({
        "comparison_results": comparison_results,
        "best_model_name": best_model_name
    }, RESULTS_PATH)
    print(f"[Success] Model comparison results saved to {RESULTS_PATH}")
    
    return best_model_name, best_f1

if __name__ == "__main__":
    train_and_compare()
