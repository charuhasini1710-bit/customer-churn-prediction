import os
import json

notebook_path = os.path.join("notebooks", "EDA_and_Modeling.ipynb")
os.makedirs(os.path.dirname(notebook_path), exist_ok=True)

notebook_content = {
 "cells": [
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "# 🔮 Telco Customer Churn Prediction & Retention System\n",
    "**Internship / University Submission Project**  \n",
    "**Author**: Expert ML Engineer & Python Developer  \n",
    "**Language/Stack**: Python 3.10+, Pandas, NumPy, Scikit-Learn, XGBoost, Matplotlib, Seaborn, Plotly"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## ═══════════════════════════════════════════════════\n",
    "### SECTION 1 — PROBLEM STATEMENT\n",
    "## ═══════════════════════════════════════════════════\n",
    "\n",
    "### 1. Business Objective: Why Customer Churn Prediction Matters\n",
    "Customer churn (also known as attrition) refers to the phenomenon where customers terminate their relationship with a service provider or brand. Across highly competitive subscription-based markets, acquiring a new customer is significantly more expensive (estimated to be **5 to 25 times more costly**) than retaining an existing one. \n",
    "\n",
    "Predicting churn provides major revenue protection:\n",
    "- **Revenue Impact**: Losing high-value subscribers directly decreases Monthly Recurring Revenue (MRR) and decreases Customer Lifetime Value (LTV).\n",
    "- **Retention Costs**: By identifying at-risk customers early, businesses can deploy focused retention campaigns (e.g. customized discounts, targeted loyalty add-ons) rather than expensive general campaigns.\n",
    "- **Operational Resource Allocation**: Teams can direct outreach calls and support services to the exact segments showing high churn probability.\n",
    "\n",
    "### 2. Real-World Applications\n",
    "- **Telecom**: Predicting subscribers likely to switch network carriers due to billing shocks, signal failures, or competitive contract terms.\n",
    "- **SaaS (Software as a Service)**: Identifying corporate accounts showing declining log-in frequency or feature utilization.\n",
    "- **Banking & Finance**: Predicting credit card closure requests based on transactional velocity dips.\n",
    "- **E-commerce**: Anticipating prime member subscription cancellations based on browsing and order histories.\n",
    "\n",
    "### 3. Machine Learning vs. Traditional Rule-Based Systems\n",
    "Traditional rule-based systems rely on rigid, static thresholds (e.g., *'Flag a customer if they call tech support more than 3 times in a month'*). These systems suffer from high false-positive rates and fail to capture multi-dimensional non-linear interactions. \n",
    "\n",
    "Machine Learning solves this by:\n",
    "- Spotting complex interaction paths (e.g., a customer with a fiber optic connection, paying by electronic check, on a Month-to-month contract has high risk even if they have zero support calls).\n",
    "- Calculating a continuous, real-time **probability score** rather than binary flag triggers.\n",
    "- Generalizing dynamically to new trends in user behaviors without requiring manual rule writing.\n",
    "\n",
    "### 4. Success Metrics from a Business Perspective\n",
    "- **Retention Rate Improvement**: Minimizing overall monthly customer churn rate by 10-15%.\n",
    "- **Campaign Return on Investment (ROI)**: Optimizing outreach costs by contacting only high-risk segments.\n",
    "- **Customer Lifetime Value (LTV)**: Increasing average customer lifespan in months, leading to stable recurring revenues."
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## ═══════════════════════════════════════════════════\n",
    "### SECTION 2 — DATASET DESCRIPTION\n",
    "## ═══════════════════════════════════════════════════\n",
    "\n",
    "This dataset is originally sourced from IBM and simulates a typical telecommunication company's customer profiles. It contains **7,043 rows** and **21 columns (features)**, describing:\n",
    "\n",
    "#### 👤 Demographic Features\n",
    "1. **`customerID`**: Unique alphanumeric identifier for each customer (dropped during modeling).\n",
    "2. **`gender`**: Nominal categorical feature ('Male', 'Female').\n",
    "3. **`SeniorCitizen`**: Binary categorical integer ('0' = No, '1' = Yes).\n",
    "4. **`Partner`**: Binary categorical ('Yes', 'No') indicating if customer is married/partnered.\n",
    "5. **`Dependents`**: Binary categorical ('Yes', 'No') indicating if customer lives with family/dependents.\n",
    "\n",
    "#### 📶 Service Features\n",
    "6. **`PhoneService`**: Binary categorical ('Yes', 'No') indicating active phone line.\n",
    "7. **`MultipleLines`**: Nominal categorical ('Yes', 'No', 'No phone service').\n",
    "8. **`InternetService`**: Nominal categorical ('DSL', 'Fiber optic', 'No').\n",
    "9. **`OnlineSecurity`**: Nominal categorical ('Yes', 'No', 'No internet service').\n",
    "10. **`OnlineBackup`**: Nominal categorical ('Yes', 'No', 'No internet service').\n",
    "11. **`DeviceProtection`**: Nominal categorical ('Yes', 'No', 'No internet service').\n",
    "12. **`TechSupport`**: Nominal categorical ('Yes', 'No', 'No internet service').\n",
    "13. **`StreamingTV`**: Nominal categorical ('Yes', 'No', 'No internet service').\n",
    "14. **`StreamingMovies`**: Nominal categorical ('Yes', 'No', 'No internet service').\n",
    "\n",
    "#### 💳 Account Features\n",
    "15. **`Contract`**: Nominal categorical indicating commitment period ('Month-to-month', 'One year', 'Two year').\n",
    "16. **`PaperlessBilling`**: Binary categorical ('Yes', 'No') representing electronic invoice preference.\n",
    "17. **`PaymentMethod`**: Nominal categorical representing billing channel ('Electronic check', 'Mailed check', 'Bank transfer (automatic)', 'Credit card (automatic)').\n",
    "18. **`tenure`**: Continuous integer representing number of months customer has stayed with the company.\n",
    "19. **`MonthlyCharges`**: Continuous float representing amount charged to customer monthly ($).\n",
    "20. **`TotalCharges`**: Continuous object (string) containing total charges over customer lifetime ($).\n",
    "\n",
    "#### 🎯 Target Variable\n",
    "21. **`Churn`**: Nominal categorical indicating if the customer terminated their service ('Yes', 'No'). Maps to binary (1 / 0)."
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## ═══════════════════════════════════════════════════\n",
    "### SECTION 3 — SETUP & DATA CLEANING\n",
    "## ═══════════════════════════════════════════════════"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "import os\n",
    "import pandas as pd\n",
    "import numpy as np\n",
    "import matplotlib.pyplot as plt\n",
    "import seaborn as sns\n",
    "from sklearn.model_selection import train_test_split\n",
    "from sklearn.preprocessing import StandardScaler\n",
    "from imblearn.over_sampling import SMOTE\n",
    "import joblib\n",
    "\n",
    "# Set plotting style\n",
    "sns.set_style(\"whitegrid\")\n",
    "plt.rcParams.update({'font.size': 11, 'axes.labelsize': 12, 'axes.titlesize': 14})"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Load raw dataset\n",
    "df = pd.read_csv('../data/WA_Fn-UseC_-Telco-Customer-Churn.csv')\n",
    "print(f\"Raw dataset shape: {df.shape}\")\n",
    "df.head()"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Clean TotalCharges: convert empty spaces to NaN and fill with median\n",
    "df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')\n",
    "print(f\"Number of missing TotalCharges rows: {df['TotalCharges'].isnull().sum()}\")\n",
    "\n",
    "# Fill with training median\n",
    "total_charges_median = df['TotalCharges'].median()\n",
    "df['TotalCharges'].fillna(total_charges_median, inplace=True)\n",
    "df.info()"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## ═══════════════════════════════════════════════════\n",
    "### SECTION 4 — EXPLORATORY DATA ANALYSIS (EDA)\n",
    "## ═══════════════════════════════════════════════════"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Palette Definition\n",
    "PRIMARY_COLOR = \"#2b5c8f\"\n",
    "SECONDARY_COLOR = \"#e07a5f\"\n",
    "PALETTE = [PRIMARY_COLOR, SECONDARY_COLOR]\n",
    "\n",
    "# 1. Churn distribution bar chart with percentage annotations\n",
    "plt.figure(figsize=(7, 5))\n",
    "ax = sns.countplot(x='Churn', data=df, palette=PALETTE)\n",
    "plt.title(\"Customer Churn Distribution\", pad=15)\n",
    "plt.xlabel(\"Churn Status\")\n",
    "plt.ylabel(\"Number of Customers\")\n",
    "\n",
    "total = len(df)\n",
    "for p in ax.patches:\n",
    "    height = p.get_height()\n",
    "    percentage = (height / total) * 100\n",
    "    ax.annotate(f'{height}\\n({percentage:.1f}%)',\n",
    "                (p.get_x() + p.get_width() / 2., height),\n",
    "                ha='center', va='bottom', xytext=(0, 5),\n",
    "                textcoords='offset points', fontsize=10, weight='bold')\n",
    "plt.ylim(0, total * 1.1)\n",
    "plt.tight_layout()\n",
    "plt.show()"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# 2. Churn vs tenure boxplot\n",
    "plt.figure(figsize=(8, 5))\n",
    "sns.boxplot(x='Churn', y='tenure', data=df, palette=PALETTE)\n",
    "plt.title(\"Customer Tenure vs Churn Status\", pad=15)\n",
    "plt.xlabel(\"Churn Status\")\n",
    "plt.ylabel(\"Tenure (Months)\")\n",
    "plt.tight_layout()\n",
    "plt.show()"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# 3. Churn vs MonthlyCharges distribution (KDE plot)\n",
    "plt.figure(figsize=(9, 5))\n",
    "sns.kdeplot(data=df, x=\"MonthlyCharges\", hue=\"Churn\", fill=True, common_norm=False, palette=PALETTE, alpha=0.5, linewidth=2)\n",
    "plt.title(\"Monthly Charges Distribution by Churn Status\", pad=15)\n",
    "plt.xlabel(\"Monthly Charges ($)\")\n",
    "plt.ylabel(\"Density\")\n",
    "plt.tight_layout()\n",
    "plt.show()"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# 4. Correlation heatmap of numerical features\n",
    "plt.figure(figsize=(6, 5))\n",
    "numerical_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']\n",
    "corr_matrix = df[numerical_cols].corr()\n",
    "sns.heatmap(corr_matrix, annot=True, cmap=\"coolwarm\", fmt=\".3f\", linewidths=0.5, vmin=-1, vmax=1)\n",
    "plt.title(\"Correlation Heatmap of Numerical Features\", pad=15)\n",
    "plt.tight_layout()\n",
    "plt.show()"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# 5. Churn rate by Contract type (grouped bar chart)\n",
    "plt.figure(figsize=(8, 5))\n",
    "contract_churn = df.groupby('Contract')['Churn'].value_counts(normalize=True).rename('percentage').mul(100).reset_index()\n",
    "ax = sns.barplot(x='Contract', y='percentage', hue='Churn', data=contract_churn, palette=PALETTE)\n",
    "plt.title(\"Churn Rate by Contract Type\", pad=15)\n",
    "plt.xlabel(\"Contract Type\")\n",
    "plt.ylabel(\"Percentage (%)\")\n",
    "for p in ax.patches:\n",
    "    height = p.get_height()\n",
    "    if height > 0:\n",
    "        ax.annotate(f'{height:.1f}%',\n",
    "                    (p.get_x() + p.get_width() / 2., height),\n",
    "                    ha='center', va='bottom', xytext=(0, 3),\n",
    "                    textcoords='offset points', fontsize=9)\n",
    "plt.ylim(0, 110)\n",
    "plt.tight_layout()\n",
    "plt.show()"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# 6. Churn rate by PaymentMethod\n",
    "plt.figure(figsize=(10, 5))\n",
    "payment_churn = df.groupby('PaymentMethod')['Churn'].value_counts(normalize=True).rename('percentage').mul(100).reset_index()\n",
    "ax = sns.barplot(x='PaymentMethod', y='percentage', hue='Churn', data=payment_churn, palette=PALETTE)\n",
    "plt.title(\"Churn Rate by Payment Method\", pad=15)\n",
    "plt.xlabel(\"Payment Method\")\n",
    "plt.ylabel(\"Percentage (%)\")\n",
    "plt.xticks(rotation=15, ha='right')\n",
    "for p in ax.patches:\n",
    "    height = p.get_height()\n",
    "    if height > 0:\n",
    "        ax.annotate(f'{height:.1f}%',\n",
    "                    (p.get_x() + p.get_width() / 2., height),\n",
    "                    ha='center', va='bottom', xytext=(0, 3),\n",
    "                    textcoords='offset points', fontsize=9)\n",
    "plt.ylim(0, 110)\n",
    "plt.tight_layout()\n",
    "plt.show()"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# 7. Churn rate by InternetService type\n",
    "plt.figure(figsize=(8, 5))\n",
    "internet_churn = df.groupby('InternetService')['Churn'].value_counts(normalize=True).rename('percentage').mul(100).reset_index()\n",
    "ax = sns.barplot(x='InternetService', y='percentage', hue='Churn', data=internet_churn, palette=PALETTE)\n",
    "plt.title(\"Churn Rate by Internet Service Type\", pad=15)\n",
    "plt.xlabel(\"Internet Service Type\")\n",
    "plt.ylabel(\"Percentage (%)\")\n",
    "for p in ax.patches:\n",
    "    height = p.get_height()\n",
    "    if height > 0:\n",
    "        ax.annotate(f'{height:.1f}%',\n",
    "                    (p.get_x() + p.get_width() / 2., height),\n",
    "                    ha='center', va='bottom', xytext=(0, 3),\n",
    "                    textcoords='offset points', fontsize=9)\n",
    "plt.ylim(0, 110)\n",
    "plt.tight_layout()\n",
    "plt.show()"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# 8. Pairplot of key numerical features colored by Churn\n",
    "pairplot_df = df[['tenure', 'MonthlyCharges', 'TotalCharges', 'Churn']]\n",
    "g = sns.pairplot(pairplot_df, hue='Churn', palette=PALETTE, height=2.5, plot_kws={'alpha': 0.6})\n",
    "g.fig.suptitle(\"Pairplot of Numerical Features by Churn Status\", y=1.02, fontsize=14)\n",
    "plt.show()"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## ═══════════════════════════════════════════════════\n",
    "### SECTION 5 — MODEL TRAINING & SELECTION\n",
    "## ═══════════════════════════════════════════════════"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Perform full preprocessing from pipeline module\n",
    "import sys\n",
    "sys.path.append('../src')\n",
    "from preprocessing import preprocess_data\n",
    "from train import train_and_compare\n",
    "\n",
    "best_model_name, best_score = train_and_compare()\n",
    "print(f\"Best model was {best_model_name} with CV F1-Score of {best_score:.4f}\")"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## ═══════════════════════════════════════════════════\n",
    "### SECTION 6 — MODEL EVALUATION ON TEST SET\n",
    "## ═══════════════════════════════════════════════════"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "from evaluate import evaluate_best_model\n",
    "evaluate_best_model()"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## ═══════════════════════════════════════════════════\n",
    "### SECTION 7 — FEATURE IMPORTANCE & BUSINESS INSIGHTS\n",
    "## ═══════════════════════════════════════════════════"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "from feature_importance import analyze_feature_importance\n",
    "analyze_feature_importance()"
   ]
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "Python 3",
   "language": "python",
   "name": "python3"
  },
  "language_info": {
   "name": "python"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 2
}

with open(notebook_path, 'w') as f:
    json.dump(notebook_content, f, indent=1)

print(f"[Success] Created notebook at {notebook_path}")
