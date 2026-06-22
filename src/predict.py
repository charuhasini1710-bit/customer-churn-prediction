import os
import sys
import joblib
import pandas as pd
import numpy as np

# Adjust path to allow direct execution of this script from any directory
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Paths
MODEL_DIR = "models"
BEST_MODEL_PATH = os.path.join(MODEL_DIR, "best_model.pkl")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler.pkl")

# Mapping from raw feature columns to business-friendly labels
FEATURE_DISPLAY_NAMES = {
    'Contract_Month-to-month': 'Month-to-Month Contract (No Long-Term Commitment)',
    'tenure': 'Low Customer Tenure (Newer Customer)',
    'MonthlyCharges': 'High Monthly Charges',
    'InternetService_Fiber optic': 'Fiber Optic Internet Service (Premium but High-Churn Segment)',
    'PaymentMethod_Electronic check': 'Payment via Electronic Check (Manual/High friction)',
    'OnlineSecurity': 'No Online Security Service Add-on',
    'TechSupport': 'No Tech Support Service Add-on',
    'PaperlessBilling': 'Paperless Billing Enrolled',
    'SeniorCitizen': 'Senior Citizen Customer Category',
    'MultipleLines': 'Multiple Phone Lines Enrolled',
    'OnlineBackup': 'No Online Backup Service Add-on',
    'DeviceProtection': 'No Device Protection Service Add-on',
    'StreamingTV': 'Streaming TV Service Enrolled',
    'StreamingMovies': 'Streaming Movies Service Enrolled',
    'TotalCharges': 'High Total Financial Commitment',
    'gender': 'Male Customer Category',
    'Partner': 'Single Status (No Partner)',
    'Dependents': 'No Dependents Status',
    'PhoneService': 'Phone Service Subscribed',
    'Contract_One year': 'One-Year Contract Status',
    'Contract_Two year': 'Two-Year Contract Status',
    'PaymentMethod_Bank transfer (automatic)': 'Bank Transfer Auto-Pay Enrolled',
    'PaymentMethod_Credit card (automatic)': 'Credit Card Auto-Pay Enrolled',
    'PaymentMethod_Mailed check': 'Mailed Check Payment Status',
    'InternetService_DSL': 'DSL Internet Service Subscribed',
    'InternetService_No': 'No Internet Service Plan'
}

def load_model():
    """Loads and returns the best model metadata and standard scaler from disk."""
    if not os.path.exists(BEST_MODEL_PATH) or not os.path.exists(SCALER_PATH):
        raise FileNotFoundError(
            "Required model files missing. Run train.py and preprocessing.py first."
        )
    
    # Load model wrapper (contains name, model object, and train features order)
    model_metadata = joblib.load(BEST_MODEL_PATH)
    # Load scaler
    scaler = joblib.load(SCALER_PATH)
    
    return model_metadata["model"], scaler, model_metadata["features"], model_metadata["model_name"]

def preprocess_input(customer_dict, scaler, expected_features):
    """
    Preprocesses a single raw customer dictionary into a scaled feature DataFrame
    aligned perfectly with the columns list expected by the model.
    """
    # Create a base dictionary with all columns initialized to 0.0 (floats) to avoid pandas casting warnings
    feature_dict = {col: 0.0 for col in expected_features}
    
    # Extract values from input dict, providing safe defaults
    gender = customer_dict.get('gender', 'Female')
    senior = int(customer_dict.get('SeniorCitizen', 0))
    partner = customer_dict.get('Partner', 'No')
    dependents = customer_dict.get('Dependents', 'No')
    tenure = float(customer_dict.get('tenure', 0))
    phone = customer_dict.get('PhoneService', 'No')
    lines = customer_dict.get('MultipleLines', 'No')
    internet = customer_dict.get('InternetService', 'No')
    security = customer_dict.get('OnlineSecurity', 'No')
    backup = customer_dict.get('OnlineBackup', 'No')
    protection = customer_dict.get('DeviceProtection', 'No')
    support = customer_dict.get('TechSupport', 'No')
    tv = customer_dict.get('StreamingTV', 'No')
    movies = customer_dict.get('StreamingMovies', 'No')
    contract = customer_dict.get('Contract', 'Month-to-month')
    paperless = customer_dict.get('PaperlessBilling', 'No')
    payment = customer_dict.get('PaymentMethod', 'Electronic check')
    monthly_charges = float(customer_dict.get('MonthlyCharges', 0.0))
    total_charges = customer_dict.get('TotalCharges', None)
    
    # If TotalCharges is not provided, estimate it as tenure * monthly_charges
    if total_charges is None or total_charges == "" or pd.isna(total_charges):
        total_charges = tenure * monthly_charges
    else:
        total_charges = float(total_charges)
        
    # Map simple binary categoricals
    feature_dict['gender'] = 1.0 if gender == 'Male' else 0.0
    feature_dict['SeniorCitizen'] = float(senior)
    feature_dict['Partner'] = 1.0 if partner == 'Yes' else 0.0
    feature_dict['Dependents'] = 1.0 if dependents == 'Yes' else 0.0
    feature_dict['PhoneService'] = 1.0 if phone == 'Yes' else 0.0
    feature_dict['PaperlessBilling'] = 1.0 if paperless == 'Yes' else 0.0
    
    # Map binary-collapsed service toggles (Yes -> 1.0, anything else -> 0.0)
    feature_dict['MultipleLines'] = 1.0 if lines == 'Yes' else 0.0
    feature_dict['OnlineSecurity'] = 1.0 if security == 'Yes' else 0.0
    feature_dict['OnlineBackup'] = 1.0 if backup == 'Yes' else 0.0
    feature_dict['DeviceProtection'] = 1.0 if protection == 'Yes' else 0.0
    feature_dict['TechSupport'] = 1.0 if support == 'Yes' else 0.0
    feature_dict['StreamingTV'] = 1.0 if tv == 'Yes' else 0.0
    feature_dict['StreamingMovies'] = 1.0 if movies == 'Yes' else 0.0
    
    # Store raw numerical values
    feature_dict['tenure'] = tenure
    feature_dict['MonthlyCharges'] = monthly_charges
    feature_dict['TotalCharges'] = total_charges
    
    # Set one-hot encoded categories
    contract_col = f"Contract_{contract}"
    if contract_col in feature_dict:
        feature_dict[contract_col] = 1.0
        
    payment_col = f"PaymentMethod_{payment}"
    if payment_col in feature_dict:
        feature_dict[payment_col] = 1.0
        
    internet_col = f"InternetService_{internet}"
    if internet_col in feature_dict:
        feature_dict[internet_col] = 1.0
        
    # Convert to DataFrame
    df_features = pd.DataFrame([feature_dict])
    
    # Apply Standard Scaler to numerical fields
    num_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']
    scaled_nums = scaler.transform(df_features[num_cols])
    
    df_features_scaled = df_features.copy()
    df_features_scaled[num_cols] = scaled_nums
    
    return df_features, df_features_scaled

def identify_risk_factors(raw_row, scaled_row, model_obj, feature_names):
    """
    Identifies the top 3 contributing risk factors for a specific customer
    by multiplying their feature states with global feature importance weights
    or direction coefficients.
    """
    # Define directional risk mapping for features:
    # 1 indicates that feature presence (or high values) increase risk
    # -1 indicates that feature presence (or high values) decrease risk (i.e. absence is risky)
    feature_directions = {
        'Contract_Month-to-month': 1,
        'InternetService_Fiber optic': 1,
        'PaymentMethod_Electronic check': 1,
        'MonthlyCharges': 1,
        'PaperlessBilling': 1,
        'SeniorCitizen': 1,
        'MultipleLines': 0.2, # slight positive weight
        'gender': 0, # neutral
        'tenure': -1, # Low tenure is risky
        'TotalCharges': -1, # Low total charges is risky
        'TechSupport': -1, # Absence is risky
        'OnlineSecurity': -1, # Absence is risky
        'OnlineBackup': -1,
        'DeviceProtection': -1,
        'Partner': -1,
        'Dependents': -1,
        'Contract_Two year': -1,
        'Contract_One year': -1,
        'InternetService_No': -1,
        'InternetService_DSL': -0.5,
        'PaymentMethod_Credit card (automatic)': -1,
        'PaymentMethod_Bank transfer (automatic)': -1,
        'PaymentMethod_Mailed check': -0.2,
        'PhoneService': 0.1,
        'StreamingTV': 0.2,
        'StreamingMovies': 0.2
    }
    
    # Retrieve feature importance weights from best model (Random Forest / XGBoost)
    if hasattr(model_obj, 'feature_importances_'):
        importances = model_obj.feature_importances_
    else:
        # Fallback to absolute coefficient values for Logistic Regression
        importances = np.abs(model_obj.coef_[0])
        
    importance_dict = dict(zip(feature_names, importances))
    
    risk_scores = {}
    
    for col in feature_names:
        val = raw_row.loc[0, col]
        direction = feature_directions.get(col, 0)
        importance = importance_dict.get(col, 0.01)
        
        # Calculate risk score contribution
        if col == 'tenure':
            # Bounded tenure: maximum tenure is 72, risk increases as tenure approaches 0
            tenure_val = float(val)
            normalized_risk = (72.0 - tenure_val) / 72.0
            risk_scores[col] = normalized_risk * importance
        elif col == 'MonthlyCharges':
            # Bounded charges: range 20 to 120, risk increases as monthly charges go up
            charges_val = float(val)
            normalized_risk = max(0.0, (charges_val - 20.0) / 100.0)
            risk_scores[col] = normalized_risk * importance
        elif col == 'TotalCharges':
            # Total charges risk is linked to low charges (new customers)
            tc_val = float(val)
            normalized_risk = max(0.0, (2000.0 - tc_val) / 2000.0) if tc_val < 2000.0 else 0.0
            risk_scores[col] = normalized_risk * importance
        elif direction == 1:
            # Positive risk feature: presence (1) is risky, absence (0) is safe
            risk_scores[col] = float(val) * importance
        elif direction == -1:
            # Negative risk feature: absence (0) is risky, presence (1) is safe
            risk_scores[col] = (1.0 - float(val)) * importance
        else:
            risk_scores[col] = 0.0
            
    # Sort features by risk score in descending order
    sorted_risks = sorted(risk_scores.items(), key=lambda x: x[1], reverse=True)
    
    # Filter to ensure we return features that actually exist in DISPLAY NAMES and have score > 0
    top_risks = []
    for feat, score in sorted_risks:
        display_name = FEATURE_DISPLAY_NAMES.get(feat, feat)
        if display_name not in top_risks and score > 0.001:
            top_risks.append(display_name)
            if len(top_risks) == 3:
                break
                
    # Fallback default risk factors if list is short
    while len(top_risks) < 3:
        top_risks.append("Generic Contract Term Constraints")
        
    return top_risks

def predict_churn(customer_dict):
    """
    Predicts if a customer will churn based on input characteristics.
    Returns:
    - prediction: int (0 or 1)
    - probability: float (churn probability in %)
    - risk_level: str ("Low", "Medium", or "High")
    - top_risk_factors: list of top 3 contributing risk factors
    """
    # Load model and artifacts
    model, scaler, expected_features, model_name = load_model()
    
    # Preprocess inputs (raw row used for explanation, scaled row used for model input)
    df_raw, df_scaled = preprocess_input(customer_dict, scaler, expected_features)
    
    # Run prediction
    prediction = int(model.predict(df_scaled)[0])
    probability = float(model.predict_proba(df_scaled)[0][1]) * 100
    
    # Define risk levels
    if probability >= 70.0:
        risk_level = "High"
    elif probability >= 30.0:
        risk_level = "Medium"
    else:
        risk_level = "Low"
        
    # Get top 3 risk factors
    top_risk_factors = identify_risk_factors(df_raw, df_scaled, model, expected_features)
    
    return {
        "prediction": prediction,
        "probability": probability,
        "risk_level": risk_level,
        "top_risk_factors": top_risk_factors,
        "model_used": model_name
    }

if __name__ == "__main__":
    # Sample customer matching high churn characteristics:
    # Month-to-month contract, Fiber optic internet, High charges, Low tenure, Electronic check
    sample_customer_high_risk = {
        'gender': 'Female',
        'SeniorCitizen': 1,
        'Partner': 'No',
        'Dependents': 'No',
        'tenure': 2.0,
        'PhoneService': 'Yes',
        'MultipleLines': 'No',
        'InternetService': 'Fiber optic',
        'OnlineSecurity': 'No',
        'OnlineBackup': 'No',
        'DeviceProtection': 'No',
        'TechSupport': 'No',
        'StreamingTV': 'Yes',
        'StreamingMovies': 'No',
        'Contract': 'Month-to-month',
        'PaperlessBilling': 'Yes',
        'PaymentMethod': 'Electronic check',
        'MonthlyCharges': 89.50,
        'TotalCharges': 179.00
    }
    
    print("\n" + "="*50)
    print("RUNNING SINGLE INFERENCE SAMPLE TEST")
    print("="*50)
    
    try:
        result = predict_churn(sample_customer_high_risk)
        print(f"Prediction       : {'Will Churn (1)' if result['prediction'] == 1 else 'Will Stay (0)'}")
        print(f"Probability      : {result['probability']:.2f}%")
        print(f"Risk Level       : {result['risk_level']}")
        print(f"Top Risk Factors :")
        for i, factor in enumerate(result['top_risk_factors'], 1):
            print(f"  {i}. {factor}")
        print(f"Model Used       : {result['model_used']}")
    except Exception as e:
        print(f"Error occurred during inference: {e}")
