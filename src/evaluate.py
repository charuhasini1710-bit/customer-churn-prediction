import os
import sys
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, cohen_kappa_score, classification_report,
    confusion_matrix, roc_curve, precision_recall_curve
)

# Adjust path to allow direct execution of this script from any directory
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from preprocessing import preprocess_data

# Set styling
sns.set_style("whitegrid")
plt.rcParams.update({'font.size': 11, 'axes.labelsize': 12, 'axes.titlesize': 14})

# Color palette definition
PRIMARY_COLOR = "#2b5c8f"    # Deep corporate blue
SECONDARY_COLOR = "#e07a5f"  # Warm coral/orange
PALETTE = [PRIMARY_COLOR, SECONDARY_COLOR]

MODEL_DIR = "models"
BEST_MODEL_PATH = os.path.join(MODEL_DIR, "best_model.pkl")
RESULTS_PATH = os.path.join(MODEL_DIR, "model_results.pkl")
VIS_DIR = "visualizations"
os.makedirs(VIS_DIR, exist_ok=True)

def evaluate_best_model():
    """
    Loads the saved best model, predicts on the test set,
    calculates and prints evaluation metrics, and generates 4 evaluation plots.
    """
    print("[Info] Starting model evaluation pipeline...")
    
    # 1. Load best model and features list
    if not os.path.exists(BEST_MODEL_PATH):
        raise FileNotFoundError(f"Best model not found at {BEST_MODEL_PATH}. Run train.py first.")
    
    model_metadata = joblib.load(BEST_MODEL_PATH)
    best_model_name = model_metadata["model_name"]
    model = model_metadata["model"]
    
    # 2. Get preprocessed test dataset
    # Note: X_train and y_train are SMOTE resampled, X_test and y_test are raw scaled test data
    _, X_test, _, y_test, _ = preprocess_data()
    
    # 3. Generate predictions
    y_pred = model.predict(X_test)
    y_pred_prob = model.predict_proba(X_test)[:, 1]
    
    # 4. Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_pred_prob)
    kappa = cohen_kappa_score(y_test, y_pred)
    
    print("\n" + "="*50)
    print(f"EVALUATION METRICS FOR BEST MODEL: {best_model_name}")
    print("="*50)
    print(f"Accuracy         : {accuracy:.4f}")
    print(f"Precision (Class 1): {precision:.4f}")
    print(f"Recall (Class 1)   : {recall:.4f}")
    print(f"F1-Score (Class 1) : {f1:.4f}")
    print(f"ROC-AUC Score    : {roc_auc:.4f}")
    print(f"Cohen's Kappa    : {kappa:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["Stay (0)", "Churn (1)"]))
    
    # 5. Plot and save Confusion Matrix
    plt.figure(figsize=(7, 6))
    cm = confusion_matrix(y_test, y_pred)
    # Calculate percentages
    cm_percent = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100
    
    # Annotate with both counts and percentages
    labels = np.asarray([f"{val}\n({pct:.1f}%)" for val, pct in zip(cm.flatten(), cm_percent.flatten())]).reshape(2,2)
    
    sns.heatmap(cm, annot=labels, fmt="", cmap="Blues", cbar=True,
                xticklabels=["Stay (0)", "Churn (1)"],
                yticklabels=["Stay (0)", "Churn (1)"],
                annot_kws={"size": 12, "weight": "bold"})
    plt.title(f"Confusion Matrix - {best_model_name}", pad=15)
    plt.xlabel("Predicted Status")
    plt.ylabel("Actual Status")
    plt.tight_layout()
    plt.savefig(os.path.join(VIS_DIR, "confusion_matrix.png"), dpi=300)
    plt.close()
    print("[1/4] Saved Confusion Matrix heatmap.")
    
    # 6. Plot and save ROC Curve
    fpr, tpr, _ = roc_curve(y_test, y_pred_prob)
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color=PRIMARY_COLOR, lw=2, label=f'ROC Curve (AUC = {roc_auc:.3f})')
    plt.plot([0, 1], [0, 1], color='gray', linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate (1 - Specificity)')
    plt.ylabel('True Positive Rate (Sensitivity / Recall)')
    plt.title(f'ROC Curve - {best_model_name}', pad=15)
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(VIS_DIR, "roc_curve.png"), dpi=300)
    plt.close()
    print("[2/4] Saved ROC Curve.")
    
    # 7. Plot and save Precision-Recall Curve
    precisions, recalls, _ = precision_recall_curve(y_test, y_pred_prob)
    plt.figure(figsize=(8, 6))
    plt.plot(recalls, precisions, color=SECONDARY_COLOR, lw=2, label=f'PR Curve')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title(f'Precision-Recall Curve - {best_model_name}', pad=15)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.legend(loc="lower left")
    plt.tight_layout()
    plt.savefig(os.path.join(VIS_DIR, "precision_recall_curve.png"), dpi=300)
    plt.close()
    print("[3/4] Saved Precision-Recall Curve.")
    
    # 8. Plot and save Model comparison bar chart (all 4 models side-by-side)
    if os.path.exists(RESULTS_PATH):
        results_data = joblib.load(RESULTS_PATH)
        comp_dict = results_data["comparison_results"]
        
        # Convert dictionary to DataFrame for easy plotting
        # Structure: Model, Metric, Score
        records = []
        for model_name, metrics in comp_dict.items():
            for metric_name, val in metrics.items():
                records.append({
                    "Model": model_name,
                    "Metric": metric_name,
                    "Score (%)": val * 100
                })
        
        comp_df = pd.DataFrame(records)
        
        plt.figure(figsize=(10, 6))
        ax = sns.barplot(x="Metric", y="Score (%)", hue="Model", data=comp_df, palette="viridis")
        plt.title("Model Cross-Validation Metrics Comparison", pad=15)
        plt.xlabel("Evaluation Metric")
        plt.ylabel("Score (%)")
        plt.ylim(0, 110)
        
        # Add values above bars
        for p in ax.patches:
            height = p.get_height()
            if height > 0:
                ax.annotate(f'{height:.1f}%',
                            (p.get_x() + p.get_width() / 2., height),
                            ha='center', va='bottom', xytext=(0, 3),
                            textcoords='offset points', fontsize=8)
                
        plt.legend(loc="lower right", bbox_to_anchor=(1.0, 0.0))
        plt.tight_layout()
        plt.savefig(os.path.join(VIS_DIR, "model_comparison.png"), dpi=300)
        plt.close()
        print("[4/4] Saved Model comparison bar chart.")
    else:
        print("[Warning] Comparison results not found. Skipping comparison bar chart.")
        
    print("\n[Success] Model evaluation and all visualization outputs completed successfully.")

if __name__ == "__main__":
    evaluate_best_model()
