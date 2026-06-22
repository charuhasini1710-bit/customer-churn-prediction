import streamlit as pd_st # importing streamlit
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import os
import joblib
from src.predict import predict_churn

# Set up page configurations
st.set_page_config(
    page_title="Customer Churn Prediction Dashboard",
    page_icon="🔮",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for modern design and dark/light accents
st.markdown("""
<style>
    .main-header {
        font-family: 'Outfit', 'Inter', sans-serif;
        color: #2b5c8f;
        font-weight: 700;
    }
    .metric-card {
        background-color: #f8f9fa;
        padding: 20px;
        border-radius: 10px;
        border-left: 5px solid #2b5c8f;
        box-shadow: 0 4px 6px rgba(0,0,0,0.05);
        margin-bottom: 20px;
    }
    .result-badge {
        font-size: 1.5rem;
        font-weight: bold;
        padding: 10px 20px;
        border-radius: 30px;
        text-align: center;
        display: inline-block;
        margin-bottom: 15px;
    }
    .badge-churn {
        background-color: #f8d7da;
        color: #721c24;
        border: 1px solid #f5c6cb;
    }
    .badge-stay {
        background-color: #d4edda;
        color: #155724;
        border: 1px solid #c3e6cb;
    }
</style>
""", unsafe_allow_html=True)

# Path to artifacts
MODEL_DIR = "models"
RESULTS_PATH = os.path.join(MODEL_DIR, "model_results.pkl")
VIS_DIR = "visualizations"

# Sidebar Setup
st.sidebar.markdown("<h2 class='main-header'>🔮 ChurnPredict Pro</h2>", unsafe_allow_html=True)
st.sidebar.write("An end-to-end Machine Learning solution for predicting customer churn and identifying churn risk factors.")

st.sidebar.markdown("---")
st.sidebar.markdown("### 🛠️ Tech Stack")
st.sidebar.markdown("""
- **Backend**: Python 3.10+
- **ML Framework**: Scikit-Learn, XGBoost
- **Data Prep**: Pandas, NumPy, SMOTE
- **Visualization**: Plotly, Seaborn, Matplotlib
- **Deployment**: Streamlit Web App
""")

st.sidebar.markdown("---")
st.sidebar.markdown("### 📊 Dataset Details")
st.sidebar.markdown("""
- **Name**: IBM Telco Customer Churn
- **Size**: 7,043 Customers
- **Features**: 21 variables (Demographics, Services, Account details)
- **Target**: Churn (Yes/No)
""")
st.sidebar.markdown("<div style='text-align: center; color: gray; font-size: 0.8rem; margin-top: 50px;'>Developed for Internship Submission</div>", unsafe_allow_html=True)

# Main Page Layout
st.markdown("<h1 class='main-header'>Customer Churn Analytics & Prediction System</h1>", unsafe_allow_html=True)
st.write("Leverage predictive machine learning to retain customers before they switch to competitors.")

# Create tab panels
tab1, tab2, tab3 = st.tabs(["🔮 Churn Predictor", "📊 Model Performance", "📈 Historical Analysis (EDA)"])

# ----------------- TAB 1: CHURN PREDICTOR -----------------
with tab1:
    st.header("Predict Single Customer Churn Risk")
    st.write("Input customer demographics, account details, and services to compute their real-time churn probability.")
    
    # Form layout with columns
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("### 👤 Demographics")
        gender = st.selectbox("Gender", ["Female", "Male"])
        senior_citizen = st.toggle("Senior Citizen (Age >= 65)", value=False)
        partner = st.toggle("Has Partner", value=False)
        dependents = st.toggle("Has Dependents", value=False)
        
        st.markdown("### 📄 Billing & Account")
        contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
        paperless = st.toggle("Paperless Billing Enrolled", value=True)
        payment_method = st.selectbox("Payment Method", [
            "Electronic check", 
            "Mailed check", 
            "Bank transfer (automatic)", 
            "Credit card (automatic)"
        ])
        
    with col2:
        st.markdown("### 📶 Core Services")
        phone_service = st.toggle("Phone Service Active", value=True)
        multiple_lines = st.toggle("Multiple Phone Lines", value=False)
        internet_service = st.selectbox("Internet Service Type", ["Fiber optic", "DSL", "No"])
        
        st.markdown("### 🔒 Security & Backup")
        online_security = st.toggle("Online Security Add-on", value=False)
        online_backup = st.toggle("Online Backup Add-on", value=False)
        device_protection = st.toggle("Device Protection Add-on", value=False)
        tech_support = st.toggle("Premium Tech Support Add-on", value=False)
        
    with col3:
        st.markdown("### 🎬 Entertainment Add-ons")
        streaming_tv = st.toggle("Streaming TV Package", value=False)
        streaming_movies = st.toggle("Streaming Movies Package", value=False)
        
        st.markdown("### 💳 Usage & Charges")
        tenure = st.slider("Tenure (Months with Company)", min_value=0, max_value=72, value=12, step=1)
        monthly_charges = st.slider("Monthly Charges ($)", min_value=20.0, max_value=120.0, value=70.0, step=0.5)
        # Automatically calculate TotalCharges as tenure * monthly_charges by default, or let user modify
        est_total = float(tenure * monthly_charges)
        total_charges = st.number_input("Total Charges ($)", min_value=0.0, max_value=8500.0, value=est_total, step=50.0)

    st.markdown("---")
    
    # Prediction trigger
    if st.button("🔮 Calculate Churn Risk Score", use_container_width=True):
        # Format input dictionary
        input_data = {
            'gender': gender,
            'SeniorCitizen': 1 if senior_citizen else 0,
            'Partner': 'Yes' if partner else 'No',
            'Dependents': 'Yes' if dependents else 'No',
            'tenure': float(tenure),
            'PhoneService': 'Yes' if phone_service else 'No',
            'MultipleLines': 'Yes' if multiple_lines else 'No',
            'InternetService': internet_service,
            'OnlineSecurity': 'Yes' if online_security else 'No',
            'OnlineBackup': 'Yes' if online_backup else 'No',
            'DeviceProtection': 'Yes' if device_protection else 'No',
            'TechSupport': 'Yes' if tech_support else 'No',
            'StreamingTV': 'Yes' if streaming_tv else 'No',
            'StreamingMovies': 'Yes' if streaming_movies else 'No',
            'Contract': contract,
            'PaperlessBilling': 'Yes' if paperless else 'No',
            'PaymentMethod': payment_method,
            'MonthlyCharges': float(monthly_charges),
            'TotalCharges': float(total_charges)
        }
        
        with st.spinner("Analyzing customer profile and evaluating ML model..."):
            try:
                # Call prediction function
                results = predict_churn(input_data)
                
                # Retrieve results
                pred = results['prediction']
                prob = results['probability']
                risk_lvl = results['risk_level']
                risks = results['top_risk_factors']
                
                # Display output panel
                st.markdown("## 🔍 Prediction Results")
                
                res_col1, res_col2 = st.columns([1, 1.2])
                
                with res_col1:
                    # Churn prediction badge
                    if pred == 1:
                        st.markdown("<div class='result-badge badge-churn'>🔴 Will Churn (High Risk)</div>", unsafe_allow_html=True)
                    else:
                        st.markdown("<div class='result-badge badge-stay'>🟢 Will Stay (Low Risk)</div>", unsafe_allow_html=True)
                        
                    # Custom progress/gauge metrics
                    st.write(f"**Inference Model**: {results['model_used']}")
                    st.write(f"**Risk Level Classification**: **{risk_lvl} Risk**")
                    
                    # Risk color formatting
                    risk_color = "#28a745" if risk_lvl == "Low" else "#ffc107" if risk_lvl == "Medium" else "#dc3545"
                    st.markdown(f"""
                    <div style='background-color: #f1f3f5; padding: 15px; border-radius: 8px; border-top: 4px solid {risk_color};'>
                        <h4 style='margin-top: 0;'>📝 Actionable Business Recommendation:</h4>
                        <p style='font-size: 1.05rem;'>
                    """, unsafe_allow_html=True)
                    
                    # Custom recommendations based on risk
                    if risk_lvl == "Low":
                        st.write("Customer loyalty is stable. Continue providing standard services. Offer referral codes or high-tier upgrades occasionally to maximize Life Time Value (LTV).")
                    elif risk_lvl == "Medium":
                        st.write("Customer is exhibiting minor warning signs. Proactively offer a contract upgrade (e.g. Month-to-month to 1-Year) with a small loyalty discount. Recommend value-adding safety add-ons (Online Security or Tech Support).")
                    else:
                        st.write("**CRITICAL**: Deploy immediate retention protocols. Offer direct service agent calls, bundle adjustment pricing, or a significant discount to lock in a 1-year/2-year contract terms.")
                    st.markdown("</p></div>", unsafe_allow_html=True)
                    
                with res_col2:
                    # Plotly gauge chart
                    fig = go.Figure(go.Indicator(
                        mode="gauge+number",
                        value=prob,
                        domain={'x': [0, 1], 'y': [0, 1]},
                        title={'text': "Churn Probability Score", 'font': {'size': 18, 'color': '#2b5c8f'}},
                        gauge={
                            'axis': {'range': [0, 100], 'ticksuffix': "%"},
                            'bar': {'color': "#2b5c8f"},
                            'bgcolor': "white",
                            'borderwidth': 1.5,
                            'bordercolor': "#dee2e6",
                            'steps': [
                                {'range': [0, 30], 'color': '#d4edda'},
                                {'range': [30, 70], 'color': '#fff3cd'},
                                {'range': [70, 100], 'color': '#f8d7da'}
                            ],
                            'threshold': {
                                'line': {'color': "red", 'width': 3},
                                'thickness': 0.75,
                                'value': prob
                            }
                        }
                    ))
                    fig.update_layout(height=280, margin=dict(t=30, b=0, l=30, r=30))
                    st.plotly_chart(fig, use_container_width=True)
                    
                # Top Risk Factors
                st.markdown("### ⚠️ Top 3 Contributing Risk Factors")
                r_col1, r_col2, r_col3 = st.columns(3)
                cols_list = [r_col1, r_col2, r_col3]
                
                for i, r_factor in enumerate(risks[:3]):
                    with cols_list[i]:
                        st.markdown(f"""
                        <div style='background-color: #fff3cd; color: #856404; padding: 15px; border-radius: 8px; border-left: 5px solid #ffc107; min-height: 80px; font-weight: bold;'>
                            ⚠️ {r_factor}
                        </div>
                        """, unsafe_allow_html=True)
                        
            except Exception as e:
                st.error(f"Inference Failure: {e}. Please ensure the models are trained first.")

# ----------------- TAB 2: MODEL PERFORMANCE -----------------
with tab2:
    st.header("Model Performance & Evaluation Metrics")
    st.write("Compare the 5-fold cross-validation scores of our four candidate models, and view the final test dataset evaluation.")
    
    # Load model results dictionary
    if os.path.exists(RESULTS_PATH):
        results_data = joblib.load(RESULTS_PATH)
        comp_dict = results_data["comparison_results"]
        best_name = results_data["best_model_name"]
        
        # Display Best Model card
        st.success(f"🏆 **Selected Best Model: {best_name}** (based on cross-validation F1-Score)")
        
        # Display side-by-side metrics table
        df_comp = pd.DataFrame(comp_dict).T.mul(100).round(2)
        st.dataframe(df_comp.style.format("{:.2f}%").highlight_max(axis=0, color='#d4edda'), use_container_width=True)
        
        # Interactive plot comparing metrics
        records = []
        for model_name, metrics in comp_dict.items():
            for m_name, val in metrics.items():
                records.append({
                    "Model": model_name,
                    "Metric": m_name,
                    "Score (%)": round(val * 100, 2)
                })
        df_plot = pd.DataFrame(records)
        
        fig_bar = px.bar(
            df_plot, 
            x="Metric", 
            y="Score (%)", 
            color="Model", 
            barmode="group",
            text="Score (%)",
            color_discrete_sequence=px.colors.qualitative.Prism,
            title="Cross-Validation Metrics Comparison Across Models"
        )
        fig_bar.update_traces(textposition='outside')
        fig_bar.update_layout(yaxis_range=[0, 110])
        st.plotly_chart(fig_bar, use_container_width=True)
        
    else:
        st.info("No saved model performance results. Please run train.py first.")
        
    st.markdown("---")
    st.markdown("### 📈 Evaluation Curve Visualizations")
    
    # Layout evaluation plots in 2x2 grid from visualizations folder
    ev_col1, ev_col2 = st.columns(2)
    
    with ev_col1:
        st.write("#### Confusion Matrix Heatmap")
        cm_path = os.path.join(VIS_DIR, "confusion_matrix.png")
        if os.path.exists(cm_path):
            st.image(cm_path, use_container_width=True)
        else:
            st.warning("Confusion Matrix image not found. Run evaluate.py first.")
            
        st.write("#### Precision-Recall Curve")
        pr_path = os.path.join(VIS_DIR, "precision_recall_curve.png")
        if os.path.exists(pr_path):
            st.image(pr_path, use_container_width=True)
        else:
            st.warning("PR Curve image not found. Run evaluate.py first.")
            
    with ev_col2:
        st.write("#### Receiver Operating Characteristic (ROC) Curve")
        roc_path = os.path.join(VIS_DIR, "roc_curve.png")
        if os.path.exists(roc_path):
            st.image(roc_path, use_container_width=True)
        else:
            st.warning("ROC Curve image not found. Run evaluate.py first.")
            
        st.write("#### Top 15 Global Feature Importances")
        fi_path = os.path.join(VIS_DIR, "rf_feature_importance.png")
        if os.path.exists(fi_path):
            st.image(fi_path, use_container_width=True)
        else:
            st.warning("Feature importance image not found. Run feature_importance.py first.")

# ----------------- TAB 3: EXPLORATORY DATA ANALYSIS -----------------
with tab3:
    st.header("Exploratory Data Analysis (EDA) Insights")
    st.write("Visualizations generated from the historical customer dataset to discover patterns linking services and accounts to customer churn.")
    
    # 2x2 grid for key EDA plots
    eda_col1, eda_col2 = st.columns(2)
    
    with eda_col1:
        st.write("#### 1. Churn Status Distribution")
        dist_path = os.path.join(VIS_DIR, "churn_distribution.png")
        if os.path.exists(dist_path):
            st.image(dist_path, use_container_width=True)
            st.info("💡 **Insight**: The dataset exhibits a substantial class imbalance. Approximately 26.5% of customers churned (1,869 customers) compared to 73.5% who stayed (5,174 customers). SMOTE is utilized during preprocessing to balance this ratio and prevent biased predictions.")
        else:
            st.warning("Churn distribution plot missing. Run generate_eda.py first.")
            
        st.write("#### 2. Tenure vs Churn Boxplot")
        tenure_path = os.path.join(VIS_DIR, "churn_vs_tenure_boxplot.png")
        if os.path.exists(tenure_path):
            st.image(tenure_path, use_container_width=True)
            st.info("💡 **Insight**: Customer tenure shows a strong negative correlation with churn. Customers who churned had a median tenure of ~10 months, whereas those who remained had a median tenure of ~38 months. Loyalty campaigns should target newer subscribers.")
        else:
            st.warning("Tenure boxplot missing. Run generate_eda.py first.")
            
        st.write("#### 3. Churn Rate by Contract Type")
        contract_path = os.path.join(VIS_DIR, "churn_by_contract.png")
        if os.path.exists(contract_path):
            st.image(contract_path, use_container_width=True)
            st.info("💡 **Insight**: Month-to-month contract holders have an alarmingly high churn rate (over 42%), while 1-year and 2-year contract holders have churn rates of only ~11% and ~2% respectively. Month-to-month contracts are highly flexible but represent the highest churn segments.")
        else:
            st.warning("Contract churn plot missing. Run generate_eda.py first.")
            
    with eda_col2:
        st.write("#### 4. Monthly Charges Density Distribution (KDE)")
        kde_path = os.path.join(VIS_DIR, "churn_vs_monthly_charges_kde.png")
        if os.path.exists(kde_path):
            st.image(kde_path, use_container_width=True)
            st.info("💡 **Insight**: The density curve reveals a significant concentration of churning customers around higher monthly billing charges ($70 to $100 range). Price-sensitive customers are likely experiencing 'bill shock' and switching to competitors.")
        else:
            st.warning("Monthly charges KDE plot missing. Run generate_eda.py first.")
            
        st.write("#### 5. Numerical Feature Correlations")
        heat_path = os.path.join(VIS_DIR, "numerical_correlation_heatmap.png")
        if os.path.exists(heat_path):
            st.image(heat_path, use_container_width=True)
            st.info("💡 **Insight**: Tenure and TotalCharges have a high positive correlation (0.825), as expected (the longer you stay, the more you spend in total). MonthlyCharges and TotalCharges also show moderate positive correlation (0.651). Only tenure and monthly charges are independent predictor components.")
        else:
            st.warning("Correlation heatmap missing. Run generate_eda.py first.")
            
        st.write("#### 6. Churn Rate by Payment Method")
        payment_path = os.path.join(VIS_DIR, "churn_by_payment_method.png")
        if os.path.exists(payment_path):
            st.image(payment_path, use_container_width=True)
            st.info("💡 **Insight**: Customers paying via Electronic Check display a disproportionately high churn rate (over 45%), whereas automatic payment options (Credit Card or Bank Transfer) have churn rates below 16%. Transitioning users to auto-pay can significantly drop friction churn.")
        else:
            st.warning("Payment method churn plot missing. Run generate_eda.py first.")
            
    # Pairplot display (since it's a grid, we center it or display full width at bottom)
    st.markdown("---")
    st.write("#### 7. Pairplot of Key Numerical Features (tenure, MonthlyCharges, TotalCharges) colored by Churn")
    pair_path = os.path.join(VIS_DIR, "numerical_pairplot.png")
    if os.path.exists(pair_path):
        st.image(pair_path, use_container_width=True)
        st.info("💡 **Insight**: The diagonal KDEs show that churners cluster at low tenure and high monthly charges. The scatter plots confirm a boundary separating long-tenured, lower-monthly charges customers (extremely low churn) from short-tenured, high-paying customers (extremely high churn).")
    else:
        st.warning("Pairplot image missing. Run generate_eda.py first.")
