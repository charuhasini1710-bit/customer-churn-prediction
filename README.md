# 🔮 ChurnPredict Pro: Customer Churn Prediction System

```
  _____ _                      _____              _ _      _   
 / ____| |                    |  __ \            | (_)    | |  
| |    | |__  _   _ _ __ _ __ | |__) |___  ___ __| |_  ___| |_ 
| |    | '_ \| | | | '__| '_ \|  ___// _ \/ _ \__` | |/ __| __|
| |____| | | | |_| | |  | | | | |   |  __/  __/ (_| | | (__| |_ 
 \_____|_| |_|\__,_|_|  |_| |_|_|    \___|\___|\__,_|_|\___|\__|
                                                               
```

[![Python Version](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://python.org)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B.svg)](https://streamlit.io)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)

An end-to-end, production-ready Machine Learning system that predicts customer attrition (churn) using the **IBM Telco Customer Churn** dataset. This project includes data preprocessing, class-balancing (SMOTE), multi-model training/cross-validation, comprehensive evaluation, feature importance analysis, and a web dashboard deployed via Streamlit.

---

## 📖 Table of Contents
1. [Business Objective](#-business-objective)
2. [Dataset Feature Breakdown](#-dataset-feature-breakdown)
3. [Project Directory Structure](#-project-directory-structure)
4. [Installation & Setup](#-installation--setup)
5. [Workflow Execution](#-workflow-execution)
6. [Model Evaluation & Performance Comparison](#-model-evaluation--performance-comparison)
7. [Streamlit App Features](#-streamlit-app-features)
8. [Career & Interview Resources](#-career--interview-resources)
9. [License](#-license)

---

## 🎯 Business Objective
Customer churn represents one of the largest revenue leaks in subscription services (Telecom, SaaS, Banking). Acquiring a new customer is **5x to 25x more expensive** than retaining an existing one. 

**This machine learning system solves retention challenges by:**
* Replacing static rule-based flags with a real-time **continuous churn probability score**.
* Discovering complex, non-linear correlations (e.g. Month-to-month contracts + Fiber optic line + Electronic check payment method).
* Identifying a customer's **top 3 personalized risk factors** to enable tailored retention outreach (e.g. coupon credits, automated auto-pay prompts).
* Driving business success metrics: reducing annual attrition rate, maximizing Customer Lifetime Value (LTV), and improving campaign ROI.

---

## 📊 Dataset Feature Breakdown
The Telco Customer Churn dataset represents **7,043 customer records** with **21 variables** (20 predictors and 1 target):

| Feature Name | Category | Business Meaning | Data Type |
|:---|:---|:---|:---|
| `customerID` | Metadata | Unique alphanumeric subscriber identifier (Dropped during prep) | Nominal Object |
| `gender` | Demographic | Customer gender (Male / Female) | Nominal Object |
| `SeniorCitizen` | Demographic | Flag indicating if customer is age 65 or older (1 / 0) | Binary Integer |
| `Partner` | Demographic | Indicator if customer is married/cohabiting (Yes / No) | Nominal Object |
| `Dependents` | Demographic | Indicator if customer lives with financial dependents (Yes / No) | Nominal Object |
| `tenure` | Account | Number of months the customer has stayed with the company | Continuous Integer |
| `PhoneService` | Service | Flag indicating active phone connection (Yes / No) | Nominal Object |
| `MultipleLines` | Service | Indicator of multiple phone connections (Yes / No / No phone service) | Nominal Object |
| `InternetService` | Service | Type of internet line (DSL / Fiber optic / No) | Nominal Object |
| `OnlineSecurity` | Service | Active cybersecurity firewall addon (Yes / No / No internet service) | Nominal Object |
| `OnlineBackup` | Service | Active cloud storage backup addon (Yes / No / No internet service) | Nominal Object |
| `DeviceProtection` | Service | Device extended warranty/protection active (Yes / No / No internet service) | Nominal Object |
| `TechSupport` | Service | Dedicated priority tech support addon active (Yes / No / No internet service) | Nominal Object |
| `StreamingTV` | Service | Cable/HD streaming subscription active (Yes / No / No internet service) | Nominal Object |
| `StreamingMovies` | Service | Movie streaming subscription active (Yes / No / No internet service) | Nominal Object |
| `Contract` | Account | Billing agreement frequency (Month-to-month / One year / Two year) | Nominal Object |
| `PaperlessBilling` | Account | Digital paperless invoicing chosen (Yes / No) | Nominal Object |
| `PaymentMethod` | Account | Billing channel (Electronic check / Mailed check / Bank auto-pay / Credit card auto-pay) | Nominal Object |
| `MonthlyCharges` | Account | Amount billed monthly to the customer | Continuous Float |
| `TotalCharges` | Account | Cumulative amount billed over customer lifetime | Continuous Float (Parsed) |
| `Churn` | Target | **Did the customer leave within the last month? (Yes -> 1 / No -> 0)** | Binary Object (Target) |

---

## 🗂️ Project Directory Structure
```
customer-churn-prediction/
├── data/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv  <- Dataset (fetched automatically if missing)
├── notebooks/
│   └── EDA_and_Modeling.ipynb                <- Step-by-step EDA & modeling Jupyter notebook
├── src/
│   ├── preprocessing.py                      <- Cleans, maps binary features, one-hot encodes, scales, splits, balances class with SMOTE, saves scaler
│   ├── train.py                              <- Trains LR, DT, RF, XGB; compares via 5-fold CV; fits and saves the best model
│   ├── evaluate.py                           <- Generates evaluation reports, saves confusion matrix, ROC, PR, comparison plots
│   ├── feature_importance.py                 <- Computes feature importance (RF/XGB) and coefficient values (LR) and exports plots
│   ├── predict.py                            <- Binds model + scaler into an inference pipeline and computes top 3 personalized risk factors
│   └── create_notebook.py                    <- Helper script to programmatically output notebooks/EDA_and_Modeling.ipynb
├── models/
│   ├── best_model.pkl                        <- Saved serialized best model (Random Forest metadata dictionary wrapper)
│   ├── scaler.pkl                            <- Saved StandardScaler instance for numerical normalization
│   └── model_results.pkl                     <- Saved performance dictionary of cross-validation metrics
├── visualizations/                           <- Destination folder for all generated static graphs (8 EDA, 4 Evaluation)
├── app.py                                    <- Main Streamlit Dashboard containing single predictors, interactive gauge plots, and metrics tabs
├── requirements.txt                          <- Package dependencies list pinned for Python 3.10+
└── README.md                                 <- Detailed project guide, reports, and career resources (This file)
```

---

## ⚙️ Installation & Setup
Follow these steps to set up a virtual environment and install all dependencies:

### 1. Clone the project and navigate to the directory
```bash
git clone https://github.com/your-username/customer-churn-prediction.git
cd customer-churn-prediction
```

### 2. Set up a Python Virtual Environment (Python 3.10+)
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

---

## 🚀 Workflow Execution
Run the modular pipeline components sequentially to download data, train the models, run evaluations, and launch the web app:

### Step 1: Run Preprocessing & SMOTE balancing
```bash
python src/preprocessing.py
```
*Creates the standard scaler in `models/scaler.pkl` and validates data shapes.*

### Step 2: Run Exploratory Data Analysis (EDA)
```bash
python src/generate_eda.py
```
*Generates and saves the 8 EDA visualizations into the `visualizations/` folder.*

### Step 3: Run Model Training & Cross-Validation
```bash
python src/train.py
```
*Evaluates Logistic Regression, Decision Tree, Random Forest, and XGBoost using 5-fold CV. Fits the best model on full training data, saving it as `models/best_model.pkl`.*

### Step 4: Run Evaluation & Curve Generation
```bash
python src/evaluate.py
```
*Loads the test set and saved model, calculates final metrics, and exports ROC, PR, Confusion Matrix, and model comparison bar charts to `visualizations/`.*

### Step 5: Run Feature Importance Analysis
```bash
python src/feature_importance.py
```
*Fits Random Forest, XGBoost, and Logistic Regression, exports top features and coefficient plots, and outputs the detailed business interpretations.*

### Step 6: Launch the Streamlit Web Application
```bash
streamlit run app.py
```
*Launches the browser interface at `http://localhost:8501`.*

---

## 📊 Model Evaluation & Performance Comparison

### 1. 5-Fold Stratified Cross-Validation Results (Training Set)
During training, we evaluated models using **F1-Score** as the primary selection metric, as accuracy can be misleading on imbalanced datasets.

| Candidate Model | Mean CV Accuracy | Mean CV Precision | Mean CV Recall | Mean CV F1-Score |
|:---|:---:|:---:|:---:|:---:|
| Logistic Regression | 80.39% | 79.15% | 82.53% | 80.54% |
| Decision Tree (depth=5) | 77.70% | 75.95% | 81.28% | 78.45% |
| **Random Forest (Selected best)** | **82.11%** | **79.31%** | **86.95%** | **82.88%** |
| XGBoost | 82.12% | 80.01% | 85.70% | 82.57% |

### 2. Best Model Final Performance Report (Test Set)
The fitted **Random Forest** model was evaluated on the unseen, imbalanced test set (20% split). 

* **Test Accuracy**: 76.01%
* **Precision (Class 1 - Churn)**: 53.49%
* **Recall (Class 1 - Churn)**: 73.80% *(Crucial: identifies ~74% of actual churners before they leave!)*
* **F1-Score (Class 1)**: 62.02%
* **ROC-AUC Score**: 84.10% *(Excellent discriminative capability)*
* **Cohen's Kappa**: 45.14% *(Moderate to strong agreement)*

### 3. Classification Report Summary
```
              precision    recall  f1-score   support

    Stay (0)       0.89      0.77      0.82      1035
   Churn (1)       0.53      0.74      0.62       374

    accuracy                           0.76      1409
   macro avg       0.71      0.75      0.72      1409
weighted avg       0.80      0.76      0.77      1409
```

---

## 🖥️ Streamlit App Features
The web application is structured with 3 interactive navigation tabs:
1. **🔮 Churn Predictor**: A user form containing toggles, sliders, and drop-downs. On submission, a loading spinner activates, followed by a colored prediction badge (🟢 Stay / 🔴 Churn), an interactive **Plotly gauge chart** representing churn probability, risk level classifications, custom **top 3 risk factors**, and strategic recommendations.
2. **📊 Model Performance**: An interactive metrics comparison dashboard using Plotly. Displays the CV scores, confusion matrix, ROC curves, and global feature importance.
3. **📈 Historical Analysis (EDA)**: Displays all 8 pre-saved EDA visualizations along with data-driven insights.

---

## 💼 Career & Interview Resources

### A) RESUME BULLET POINTS (Action-Verb Style)
* **Developed an end-to-end Customer Churn Prediction pipeline** in Python using Scikit-Learn and XGBoost, achieving a **76% test accuracy** and a **73.8% recall** on churners by managing class imbalance (26% minority class) with **SMOTE** over-sampling on the training set.
* **Engineered a multi-model cross-validation pipeline** to compare Logistic Regression, Decision Tree, Random Forest, and XGBoost; serialized the best-performing model (`best_model.pkl`) using **Joblib** and fitted custom feature scaling (`StandardScaler`) to prevent training data leakage.
* **Built and deployed an interactive customer retention dashboard** using **Streamlit** and **Plotly** that calculates real-time churn probability, visualizes risk levels with dynamic gauges, identifies the **top 3 personalized risk factors** per subscriber, and recommends targeted retention strategies.

### B) GITHUB REPOSITORY DESCRIPTION
**ChurnPredict Pro** is a production-quality, end-to-end Machine Learning project designed to predict subscriber attrition using the Telco Customer Churn dataset. Built with Python 3.10+, Scikit-Learn, XGBoost, and Imbalanced-Learn, the system addresses real-world class imbalances through SMOTE and extracts high-impact feature signals (e.g. tenure, contract types) via Random Forest gini importance. It features a complete ML pipeline (data cleaning, encoding, scaling, training, cross-validation, and metric curves generation) alongside a modular inference system. The project culminates in an interactive Streamlit web application that computes a real-time risk score, provides an intuitive Plotly gauge display, highlights the top 3 customized churn risk factors, and outputs actionable retention suggestions. Highly suitable for telecom or SaaS business retention strategies, this codebase represents a standard framework for portfolios, university submissions, or entry-level technical interviews.

### C) GITHUB TOPICS/TAGS
`machine-learning` `churn-prediction` `customer-retention` `python` `streamlit-app` `random-forest` `xgboost` `scikit-learn` `smote` `data-science`

### D) LINKEDIN POST
```
🚀 I am excited to share my latest portfolio project: ChurnPredict Pro — an end-to-end Customer Churn Prediction and Retention system!

Customer retention is one of the most critical challenges in subscription business models (SaaS, Telecom, Banking). Realizing that retaining an existing customer is up to 25x cheaper than acquiring a new one, I set out to build a machine learning system that not only predicts *who* is likely to leave, but *why*.

Using the IBM Telco Churn dataset, I built a modular Python pipeline that:
🔹 Cleans and preprocesses complex nominal data.
🔹 Solves class imbalance using SMOTE.
🔹 Fits and evaluates four candidate models (Logistic Regression, Decision Trees, Random Forest, and XGBoost) using 5-fold stratified cross-validation.
🔹 Selected Random Forest as the optimal model, achieving a 73.8% recall on churners and a 0.84 ROC-AUC.
🔹 Visualized detailed evaluation curves (Confusion Matrix, ROC, PR Curves) and global feature importance.

I then deployed this model as an interactive Streamlit web dashboard. Business users can input client profiles, see real-time risk gauges, identify the top 3 personalized risk factors, and receive automated retention suggestions!

💡 Main Takeaway: Newer customers on month-to-month contracts paying via electronic checks represent the highest risk category. Switching them to auto-pay and long-term contracts can reduce churn risk by up to 30%.

Check out the project structure and complete codebase in my GitHub! Feedback is always welcome.

#MachineLearning #DataScience #Python #Streamlit #CustomerRetention #XGBoost #PredictiveModeling
```

---

### E) 20 INTERVIEW QUESTIONS WITH DETAILED ANSWERS

#### Category 1: Machine Learning Concepts (Q1-Q5)

**Q1: What is customer churn, and why is predicting it formulated as a binary classification problem?**  
**Answer:** Customer churn is the rate at which customers stop doing business with an entity, such as cancelling a subscription. Formulating this as a binary classification problem is natural because the target variable is categorical with two mutually exclusive outcomes: the customer either churns (Class 1) or stays (Class 0) within a specified observation window. Machine learning classifiers learn patterns from historical records to map customer features to these binary labels. By framing it this way, we can calculate a continuous probability output between 0 and 1, which represents the risk score of a customer churning, allowing businesses to rank and prioritize customers for retention campaigns.

**Q2: Why is class imbalance a common problem in churn datasets, and what are its implications for model training?**  
**Answer:** Class imbalance occurs because, in a healthy business, the majority of customers do not churn, meaning the "Stay" class (majority class) significantly outnumbers the "Churn" class (minority class). If we train a model on this imbalanced data directly, the algorithm tends to maximize overall accuracy by predicting the majority class, resulting in high accuracy but an extremely low recall on the churn class. In our project, the minority class represents approximately 26.5% of the dataset, which would cause an unadjusted model to bias its decision boundary. Consequently, the model would fail to identify the very customers we want to save, rendering the predictor useless for business retention efforts.

**Q3: Explain the concept of SMOTE and why it should only be applied to the training set rather than the entire dataset.**  
**Answer:** Synthetic Minority Over-sampling Technique (SMOTE) is an oversampling method that balances class distributions by generating synthetic examples of the minority class. Instead of duplicating records, SMOTE selects minority class data points that lie close in feature space and draws line segments between them, creating new synthetic instances along these lines. We apply SMOTE *only* to the training set because applying it to the entire dataset prior to splitting leads to severe data leakage. If SMOTE is applied beforehand, synthetic points in the test set will be mathematically derived from neighboring training points, artificially inflating the test evaluation metrics and giving a false sense of model generalization.

**Q4: What is ROC-AUC, and why is it preferred over raw accuracy for evaluating churn models?**  
**Answer:** ROC-AUC stands for Receiver Operating Characteristic - Area Under the Curve. The ROC curve plots the True Positive Rate (Sensitivity) against the False Positive Rate (1 - Specificity) across all possible probability classification thresholds. The AUC measures the overall area under this curve, ranging from 0.5 (random guessing) to 1.0 (perfect classification), representing the probability that the model will rank a randomly chosen positive instance higher than a randomly chosen negative instance. It is preferred over accuracy because accuracy varies heavily depending on the classification threshold and the class distribution, whereas ROC-AUC evaluates the model's overall ranking ability across all thresholds, making it highly robust against class imbalances.

**Q5: How does K-Fold Cross-Validation help in model selection, and what is the difference between standard K-Fold and Stratified K-Fold?**  
**Answer:** K-Fold Cross-Validation splits the training dataset into K equal folds, iteratively training the model on K-1 folds and validating it on the remaining fold, repeating this process K times. This provides a robust estimate of model generalization and variance, reducing the risk of overfitting to a single train-test split. Stratified K-Fold differs from standard K-Fold because it ensures that each fold contains approximately the same percentage of samples for each target class as the complete dataset. For imbalanced datasets like Telco Churn (26.5% churn), Stratified K-Fold is essential to prevent a fold from having too few minority class samples, which would cause unstable metric calculations and highly volatile evaluation scores.

---

#### Category 2: Model-Specific Questions (Q6-Q10)

**Q6: Why is Random Forest a good choice for tabular datasets like Telco Churn, and how does it prevent overfitting compared to a single Decision Tree?**  
**Answer:** Random Forest is an ensemble method that trains a collection of independent Decision Trees and aggregates their predictions through voting or averaging. Tabular datasets often contain complex interactions, non-linear boundaries, and mixed data types, which tree architectures handle natively without requiring extensive feature transformation. A single Decision Tree is highly prone to overfitting because it can grow infinitely deep, memorizing noise and outlier points in the training set. Random Forest prevents this by introducing double randomness: bag-sampling (training each tree on a random bootstrap sample of the data) and feature-sampling (splitting nodes using a random subset of features), which decorrelates the individual trees and drastically reduces model variance.

**Q7: Explain the difference between XGBoost and Random Forest. How does gradient boosting work?**  
**Answer:** The core difference lies in how they construct their ensemble: Random Forest builds trees in parallel, averaging their outputs to reduce variance (Bagging), while XGBoost builds trees sequentially to reduce bias (Boosting). Gradient boosting works by training an initial baseline model and then consecutively training new weak learners (typically shallow trees) to predict the residual errors (gradients) of the previous ensemble. XGBoost optimizes a structured loss function that incorporates a regularization term to penalize model complexity, preventing overfitting. While Random Forest reduces variance by averaging independent models, XGBoost reduces bias and error step-by-step by focusing on the patterns the previous trees failed to capture.

**Q8: What is overfitting in a Decision Tree, and how do hyperparameters like max_depth control model complexity?**  
**Answer:** Overfitting in a Decision Tree occurs when the tree grows too deep, creating highly specific leaf nodes that capture random noise and fluctuations unique to the training set rather than the true underlying distribution. This results in perfect training performance but poor generalization on unseen test data. The `max_depth` hyperparameter limits the maximum number of split levels from the root to the leaf node, restricting the model's capacity to fit complex noise. By setting `max_depth=5` (as we did in our project), we force the decision tree to make broad, generalized splits, reducing variance and improving model interpretability while sacrificing a tiny amount of training accuracy.

**Q9: What are the assumptions of Logistic Regression, and how does it convert a linear combination of features into a probability?**  
**Answer:** Logistic Regression assumes a linear relationship between the input features and the log-odds of the target variable, independence of observations, absence of multicollinearity among predictors, and a binary target. It converts a linear combination of features—$z = \beta_0 + \beta_1 x_1 + \dots + \beta_n x_n$—into a probability score using the Sigmoid (logistic) function, defined as $\sigma(z) = 1 / (1 + e^{-z})$. The output of the Sigmoid function is mathematically bounded between 0 and 1. If the calculated probability is greater than or equal to a decision threshold (typically 0.5), the instance is classified as Class 1 (Churn), otherwise it is classified as Class 0 (Stay).

**Q10: What are ensemble methods, and why do they generally outperform individual base classifiers?**  
**Answer:** Ensemble methods combine predictions from multiple individual base models to form a single, stronger predictive model. The primary justification is that different models make different errors on the dataset; by aggregating their predictions, the individual errors tend to cancel out. Bagging ensembles (like Random Forest) reduce variance by averaging predictions of deep trees trained on bootstrap samples, whereas Boosting ensembles (like XGBoost) reduce bias by sequentially training models to correct residual errors. By combining the strengths of multiple classifiers, ensembles achieve a better bias-variance trade-off, leading to superior accuracy, robustness, and stability compared to any single base classifier.

---

#### Category 3: Project-Specific Questions (Q11-Q15)

**Q11: Walk me through the preprocessing steps you implemented in `src/preprocessing.py`.**  
**Answer:** The preprocessing pipeline starts by checking for the local dataset and downloading it from a backup URL if missing. First, we clean the `TotalCharges` column by converting spaces to `NaN` using pandas `to_numeric(errors='coerce')` and filling them with the median. Next, we drop the non-predictive `customerID` column. We map binary text features (`Partner`, `Dependents`, `PhoneService`, `PaperlessBilling`, `Churn`, and `gender`) directly to 1/0. Service columns with three classes (e.g. `MultipleLines`, `OnlineSecurity`) are mapped to binary 1/0 by grouping "No service" options into "No" (0) to align with Streamlit toggles. We then one-hot encode the remaining multi-class categoricals (`Contract`, `PaymentMethod`, `InternetService`). Lastly, we split the data 80/20, apply `StandardScaler` on numerical columns, fit SMOTE on the training set to resolve imbalance, and save the scaler to disk.

**Q12: What were the most important features driving customer churn in your Random Forest model, and what do they mean for the business?**  
**Answer:** The most important features identified were `tenure`, `Contract_Month-to-month`, `MonthlyCharges`, `InternetService_Fiber optic`, and `PaymentMethod_Electronic check`. For the business, a high importance on Month-to-month contracts and Electronic check payment methods represents structural retention problems—these customers have high flexibility to leave and face billing friction. The high importance of tenure indicates that the risk of churning is concentrated heavily within the first few months of subscription. Fiber optic's high importance, despite being a premium high-speed service, reveals potential pricing dissatisfaction or service quality issues. Businesses can use these findings to design targeted loyalty promotions, transition month-to-month users to automated annual plans, and audit fiber service reliability.

**Q13: Why did you prioritize F1-Score over Accuracy during model selection? Explain this from a business perspective.**  
**Answer:** Accuracy measures the percentage of correct predictions over the total predictions. In our dataset, if we had 90% non-churners and 10% churners, a naive model that predicts "No Churn" for every customer would achieve 90% accuracy but capture 0% of actual churners, rendering it useless. F1-Score is the harmonic mean of Precision and Recall. Precision measures the percentage of predicted churners who actually churned (preventing wasting retention budgets on loyal customers), while Recall measures the percentage of actual churners successfully identified (preventing losing customers due to missed flags). Prioritizing F1-Score ensures we balance these two business costs: the cost of wasting promotional incentives versus the cost of losing a customer to a competitor.

**Q14: Explain the architecture of the Streamlit application you built in `app.py`. How does it handle inference?**  
**Answer:** The Streamlit app is structured with a wide layout, custom CSS styling, and an interactive sidebar containing project information. It uses three tabs: "Churn Predictor" for user input, "Model Performance" for validation reports, and "Historical Analysis" for static EDA charts. When a user inputs customer features and clicks "Calculate Churn Risk", the app passes the raw inputs as a dictionary to `predict_churn` in `src/predict.py`. The backend loads the pre-trained `best_model.pkl` and `scaler.pkl` from the `models/` directory, maps the inputs into a dictionary of 26 features, scales the numerical values, and runs inference. The app then displays a colored risk badge, a custom Plotly gauge chart for the probability score, the top 3 risk factors, and custom retention suggestions.

**Q15: How does your inference pipeline in `src/predict.py` ensure that incoming raw data is preprocessed exactly like the training data?**  
**Answer:** The inference pipeline solves feature alignment by retrieving the exact training feature names list from the saved `best_model.pkl` metadata. Inside `preprocess_input`, we initialize a python dictionary with all expected features mapped to `0.0` float. We then extract raw inputs and selectively toggle the values (e.g., mapping `gender` and service flags, setting one-hot encoded variables like `Contract_Month-to-month` to `1.0`). We then convert this dictionary into a 1-row DataFrame. Because the DataFrame is constructed directly from the expected features list, the column ordering is guaranteed to align with the model's expectations. Lastly, we load `scaler.pkl` and transform the numerical columns (`tenure`, `MonthlyCharges`, `TotalCharges`) using the exact mean and variance computed during model training.

---

#### Category 4: Advanced & Behavioral Questions (Q16-Q20)

**Q16: If this model were deployed in production, how would you address model drift and concept drift over time?**  
**Answer:** Model drift and concept drift occur when the relationship between predictors and the target variable changes over time (e.g. if competitors launch new pricing plans, changing customer churn behavior). To address this, I would implement a continuous model monitoring system that tracks input feature distributions (checking for covariate shift using statistical tests like Kolmogorov-Smirnov) and monitors the model's predictive performance against actual customer outcomes over time. I would set up a scheduled retraining pipeline (e.g., monthly or quarterly) using the latest customer transaction data. Additionally, I would keep a versioned registry of models (using tools like MLflow) to allow fast rollbacks if a newly retrained model performs poorly in production.

**Q17: What are the primary engineering challenges of moving a prototype Streamlit app to a high-scale production environment?**  
**Answer:** Streamlit is designed for rapid prototyping and dashboarding, but running it in high-scale production environments presents several challenges. First, Streamlit executes the entire script from top to bottom upon every user interaction, which can lead to CPU spikes under high concurrent user loads. Second, loading heavy model files (`.pkl`) into memory repeatedly is inefficient, requiring caching mechanisms like `st.cache_resource` to keep models in memory. To scale this system to thousands of concurrent users, I would decouple the Streamlit UI from the inference logic by wrapping the predictive model in a lightweight REST API using FastAPI or Flask, running it in Docker containers on a container orchestrator like Kubernetes, and using the Streamlit app solely as a client frontend.

**Q18: How would you design an A/B test to validate that your machine learning churn predictions actually improve business retention?**  
**Answer:** To design an A/B test, I would randomly divide our target at-risk customer base into two groups: a treatment group (Group A) and a control group (Group B). For both groups, we run our machine learning model to calculate churn risk scores. For the treatment group (Group A), we deploy targeted retention offers (e.g., promotional discounts or automated loyalty calls) to those flagged as high-risk by the model. For the control group (Group B), we identify high-risk customers but do *not* send any proactive interventions (or we send standard generic marketing). After a set observation window (e.g., 3 months), we compare the actual churn rates between the two flagged high-risk segments. A statistically significant lower churn rate in Group A validates the model's business efficacy.

**Q19: How would you set up model monitoring? What key metrics would you track in production?**  
**Answer:** I would set up model monitoring by capturing all incoming API inference requests and corresponding predictions, saving them to a secure logging database. I would track two categories of metrics: operational and statistical. Operational metrics include API latency, error rates, server CPU/memory usage, and throughput (requests per second). Statistical metrics focus on data stability: I would monitor the distribution of predicted probabilities (prediction drift) and input features (feature drift) using Population Stability Index (PSI). Once actual churn outcomes become available (typically 30-60 days post-prediction), I would calculate and track production performance metrics like F1-Score, Precision, Recall, and ROC-AUC, setting up automated alerts if these metrics drop below predefined baseline thresholds.

**Q20: Imagine you are presenting this project to non-technical business executives. How would you explain the value of the model's predictions and feature importances?**  
**Answer:** When presenting to executives, I would focus on business metrics, financial returns, and strategic insights rather than technical terms like cross-validation or SMOTE. I would explain that our model successfully identifies 74% of churning customers before they leave, allowing the company to proactively save revenue that would otherwise be lost. I would show how the model identifies the top drivers of churn—namely, month-to-month contracts and electronic check payments. I would translate these insights into concrete business strategies, such as offering an incentive to transition customers from flexible month-to-month terms to 1-year automated contracts. Ultimately, I would frame the model as a revenue-saving tool that optimizes retention budgets by focusing resources on the customers most likely to leave.

---

## 📄 License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
