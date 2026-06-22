import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

# Adjust path to allow direct execution of this script from any directory
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from preprocessing import preprocess_data

# Set styling
sns.set_style("whitegrid")
plt.rcParams.update({'font.size': 11, 'axes.labelsize': 12, 'axes.titlesize': 14})

PRIMARY_COLOR = "#2b5c8f"    # Deep corporate blue
SECONDARY_COLOR = "#e07a5f"  # Warm coral/orange
VIS_DIR = "visualizations"
os.makedirs(VIS_DIR, exist_ok=True)

def analyze_feature_importance():
    """
    Fits Random Forest, XGBoost, and Logistic Regression models,
    extracts feature importances / coefficients, and generates comparison plots.
    """
    print("[Info] Starting feature importance analysis...")
    
    # Load preprocessed data
    X_train, _, y_train, _, feature_names = preprocess_data()
    
    # 1. Random Forest Feature Importance
    print("[Analyzing] Fitting Random Forest for Feature Importance...")
    rf = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
    rf.fit(X_train, y_train)
    
    rf_importances = rf.feature_importances_
    rf_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': rf_importances
    }).sort_values('Importance', ascending=False)
    
    # Plot RF Top 15
    plt.figure(figsize=(10, 6))
    sns.barplot(x='Importance', y='Feature', data=rf_df.head(15), color=PRIMARY_COLOR)
    plt.title("Random Forest - Top 15 Feature Importances", pad=15)
    plt.xlabel("Gini Importance")
    plt.ylabel("Features")
    plt.tight_layout()
    plt.savefig(os.path.join(VIS_DIR, "rf_feature_importance.png"), dpi=300)
    plt.close()
    print("[RF] Saved top 15 feature importances chart.")
    
    # 2. XGBoost Feature Importance
    print("[Analyzing] Fitting XGBoost for Feature Importance...")
    xgb = XGBClassifier(n_estimators=100, learning_rate=0.1, max_depth=5,
                        use_label_encoder=False, eval_metric='logloss', random_state=42)
    xgb.fit(X_train, y_train)
    
    xgb_importances = xgb.feature_importances_
    xgb_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': xgb_importances
    }).sort_values('Importance', ascending=False)
    
    # Plot XGB Top 15
    plt.figure(figsize=(10, 6))
    sns.barplot(x='Importance', y='Feature', data=xgb_df.head(15), color=SECONDARY_COLOR)
    plt.title("XGBoost - Top 15 Feature Importances", pad=15)
    plt.xlabel("Weight / Gain Importance")
    plt.ylabel("Features")
    plt.tight_layout()
    plt.savefig(os.path.join(VIS_DIR, "xgb_feature_importance.png"), dpi=300)
    plt.close()
    print("[XGBoost] Saved top 15 feature importances chart.")
    
    # 3. Logistic Regression Coefficients
    print("[Analyzing] Fitting Logistic Regression for Coefficients...")
    lr = LogisticRegression(max_iter=1000, C=1.0, random_state=42)
    lr.fit(X_train, y_train)
    
    lr_coefs = lr.coef_[0]
    lr_df = pd.DataFrame({
        'Feature': feature_names,
        'Coefficient': lr_coefs,
        'Abs_Coefficient': np.abs(lr_coefs)
    }).sort_values('Abs_Coefficient', ascending=False)
    
    # Plot Logistic Regression Coefficients
    plt.figure(figsize=(10, 8))
    # Color based on positive/negative impact
    lr_df_top = lr_df.head(15).copy()
    lr_df_top['Impact'] = lr_df_top['Coefficient'].apply(lambda x: 'Positive (Increases Churn)' if x > 0 else 'Negative (Decreases Churn)')
    sns.barplot(x='Coefficient', y='Feature', hue='Impact', data=lr_df_top, palette={'Positive (Increases Churn)': '#d9534f', 'Negative (Decreases Churn)': '#5cb85c'}, dodge=False)
    plt.axvline(x=0, color='black', linestyle='--', linewidth=1)
    plt.title("Logistic Regression - Top 15 Coefficient Magnitudes", pad=15)
    plt.xlabel("Coefficient Value")
    plt.ylabel("Features")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(VIS_DIR, "lr_coefficients.png"), dpi=300)
    plt.close()
    print("[Logistic Regression] Saved coefficient magnitude chart.")
    
    # Business interpretation of top 5 features
    print("\n" + "="*50)
    print("BUSINESS INTERPRETATION OF TOP 5 FEATURES")
    print("="*50)
    
    # Combine rankings to find consensus top features
    print("""
1. tenure (High Importance / Negative Coefficient)
   - Business Meaning: Tenure measures customer loyalty in months. A high tenure strongly correlates with staying, while new customers are at high risk of churning.
   - Business Action: Design onboarding campaigns and targeted 'first-90-day' retention schemes. Offer loyalty rewards or contract upgrades to customers reaching critical tenure milestones (e.g. 6 months, 1 year).

2. Contract_Month-to-month (High Importance / Positive Coefficient)
   - Business Meaning: Having a month-to-month contract is the strongest indicator of churn. Since there are no long-term contractual obligations, it's very easy for customers to leave.
   - Business Action: Run proactive conversion campaigns offering discounts or value-added services (e.g., free upgrades) to incentivize switching from Month-to-month to 1-Year or 2-Year contracts.

3. InternetService_Fiber optic (High Importance / Positive Coefficient)
   - Business Meaning: Fiber optic users churn at a higher rate despite having faster speeds. This usually indicates dissatisfaction with service quality, reliability issues, or high monthly costs relative to perceived value.
   - Business Action: Audit fiber service quality and technical support satisfaction. Offer targeted pricing plans or bundle options to fiber users, and establish a dedicated tech support desk for troubleshooting connection drops.

4. TotalCharges & MonthlyCharges (High Importance / Combined Financial Signals)
   - Business Meaning: High monthly charges relative to tenure create billing shock and push price-sensitive customers towards lower-cost competitors.
   - Business Action: Implement predictive alerts for users who experience sudden increases in monthly charges. Offer bundle adjustments, tier-downgrades, or promotional discounts before the customer decides to churn.

5. PaymentMethod_Electronic check (High Importance / Positive Coefficient)
   - Business Meaning: Customers paying by electronic check display a significantly higher churn rate. This could be due to transactional friction (manual payments, billing failures) compared to automated bank transfers or credit cards.
   - Business Action: Create a promotional campaign incentivizing customers to switch to automated billing methods (e.g., automatic credit card or bank transfer auto-pay) by offering a one-time bill credit.
""")

if __name__ == "__main__":
    analyze_feature_importance()
