import os
import urllib.request
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
import joblib

# Constants for file paths
DATA_DIR = "data"
DATA_PATH = os.path.join(DATA_DIR, "WA_Fn-UseC_-Telco-Customer-Churn.csv")
DATA_URL = "https://raw.githubusercontent.com/alexeygrigorev/mlbookcamp-code/master/chapter-03-churn-prediction/WA_Fn-UseC_-Telco-Customer-Churn.csv"
SCALER_PATH = os.path.join("models", "scaler.pkl")

def download_dataset_if_missing():
    """Downloads the Telco Customer Churn dataset if it does not exist locally."""
    if not os.path.exists(DATA_PATH):
        print(f"[Info] Dataset not found at {DATA_PATH}. Downloading from public mirror...")
        os.makedirs(DATA_DIR, exist_ok=True)
        try:
            urllib.request.urlretrieve(DATA_URL, DATA_PATH)
            print("[Success] Dataset downloaded successfully.")
        except Exception as e:
            raise RuntimeError(f"Failed to download dataset: {e}")
    else:
        print(f"[Info] Dataset already exists at {DATA_PATH}.")

def preprocess_data(data_path=DATA_PATH):
    """
    Loads, cleans, and preprocesses the dataset.
    - Converts TotalCharges to numeric, handles spaces by filling with median
    - Drops customerID
    - Map binary columns to 1/0
    - One-hot encodes multi-class categoricals
    - Scales numerical features
    - Performs stratified train-test split (80/20)
    - Applies SMOTE on training data
    - Saves scaler to models/scaler.pkl
    """
    # Ensure dataset is downloaded
    download_dataset_if_missing()
    
    # Load dataset
    print(f"[Info] Loading dataset from {data_path}...")
    df = pd.read_csv(data_path)
    
    # Handle missing values: TotalCharges has spaces, convert to NaN and fill with median
    # We use errors='coerce' to turn blank spaces or non-numeric entries into NaN
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    
    # Calculate median on the entire set before split for consistency, or we can handle it inside
    total_charges_median = df['TotalCharges'].median()
    df['TotalCharges'].fillna(total_charges_median, inplace=True)
    
    # Drop customerID (not a useful predictive feature)
    if 'customerID' in df.columns:
        df = df.drop(columns=['customerID'])
        
    # Map binary categoricals to 1/0
    # Yes/No features mapping
    binary_cols = ['Partner', 'Dependents', 'PhoneService', 'PaperlessBilling', 'Churn']
    for col in binary_cols:
        if col in df.columns:
            df[col] = df[col].map({'Yes': 1, 'No': 0})
            
    # gender mapping: Male -> 1, Female -> 0
    if 'gender' in df.columns:
        df['gender'] = df['gender'].map({'Male': 1, 'Female': 0})
        
    # Treat 3-class service columns (which have "No internet service" or "No phone service") as binary Yes/No
    # This aligns with Streamlit's toggles and simplifies modeling
    toggle_cols = ['MultipleLines', 'OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 
                   'TechSupport', 'StreamingTV', 'StreamingMovies']
    for col in toggle_cols:
        if col in df.columns:
            # Map 'Yes' to 1, any other value ('No', 'No internet service', 'No phone service') to 0
            df[col] = df[col].apply(lambda x: 1 if x == 'Yes' else 0)
            
    # Multi-class columns to one-hot encode
    # Contract, PaymentMethod, InternetService
    multiclass_cols = ['Contract', 'PaymentMethod', 'InternetService']
    
    # Perform one-hot encoding
    # We use drop_first=False to keep all categories explicitly for easier mapping, or True for linear models.
    # To keep features clear, we'll do standard get_dummies and save the list of expected columns.
    df = pd.get_dummies(df, columns=multiclass_cols, prefix=multiclass_cols, dtype=int)
    
    # Identify feature and target sets
    X = df.drop(columns=['Churn'])
    y = df['Churn']
    
    # Stratified split: 80% train, 20% test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Numerical features to scale
    num_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']
    
    # Initialize and fit scaler on the training set only to prevent leakage
    scaler = StandardScaler()
    X_train_scaled = X_train.copy()
    X_test_scaled = X_test.copy()
    
    X_train_scaled[num_cols] = scaler.fit_transform(X_train[num_cols])
    X_test_scaled[num_cols] = scaler.transform(X_test[num_cols])
    
    # Save the scaler
    os.makedirs(os.path.dirname(SCALER_PATH), exist_ok=True)
    joblib.dump(scaler, SCALER_PATH)
    print(f"[Success] Scaler saved to {SCALER_PATH}.")
    
    # Save feature names list to ensure exact ordering during Streamlit prediction
    feature_names = X_train.columns.tolist()
    
    # Handle class imbalance using SMOTE on the training set
    print("[Info] Applying SMOTE to training data...")
    smote = SMOTE(random_state=42)
    X_train_resampled, y_train_resampled = smote.fit_resample(X_train_scaled, y_train)
    
    print(f"[Info] Shape before SMOTE: {X_train_scaled.shape}")
    print(f"[Info] Shape after SMOTE: {X_train_resampled.shape}")
    
    return X_train_resampled, X_test_scaled, y_train_resampled, y_test, feature_names

if __name__ == "__main__":
    X_train, X_test, y_train, y_test, features = preprocess_data()
    print("Preprocessing completed successfully!")
    print(f"Features: {features}")
