import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Set style for all plots
sns.set_style("whitegrid")
plt.rcParams.update({'font.size': 11, 'axes.labelsize': 12, 'axes.titlesize': 14})

# Color palette definition
PRIMARY_COLOR = "#2b5c8f"    # Deep corporate blue
SECONDARY_COLOR = "#e07a5f"  # Warm coral/orange
PALETTE = [PRIMARY_COLOR, SECONDARY_COLOR]

DATA_PATH = os.path.join("data", "WA_Fn-UseC_-Telco-Customer-Churn.csv")
VIS_DIR = "visualizations"
os.makedirs(VIS_DIR, exist_ok=True)

def load_clean_data():
    """Loads dataset and performs minimal cleaning (TotalCharges numeric conversion) for EDA."""
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Dataset not found at {DATA_PATH}. Run preprocessing first.")
    
    df = pd.read_csv(DATA_PATH)
    # Convert TotalCharges to float, coerce errors (spaces to NaN)
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    # Fill NaN values with median for EDA correlation/pairplots
    df['TotalCharges'].fillna(df['TotalCharges'].median(), inplace=True)
    return df

def generate_visualizations():
    """Generates all 8 requested EDA plots and saves them to the visualizations/ directory."""
    df = load_clean_data()
    
    # 1. Churn distribution bar chart with percentage annotations
    plt.figure(figsize=(7, 5))
    ax = sns.countplot(x='Churn', data=df, palette=PALETTE)
    plt.title("Customer Churn Distribution", pad=15)
    plt.xlabel("Churn Status")
    plt.ylabel("Number of Customers")
    
    # Add percentage annotations
    total = len(df)
    for p in ax.patches:
        height = p.get_height()
        percentage = (height / total) * 100
        ax.annotate(f'{height}\n({percentage:.1f}%)',
                    (p.get_x() + p.get_width() / 2., height),
                    ha='center', va='bottom', xytext=(0, 5),
                    textcoords='offset points', fontsize=10, weight='bold')
    plt.ylim(0, total * 1.1)
    plt.tight_layout()
    plt.savefig(os.path.join(VIS_DIR, "churn_distribution.png"), dpi=300)
    plt.close()
    print("[1/8] Saved Churn distribution bar chart.")

    # 2. Churn vs tenure boxplot
    plt.figure(figsize=(8, 5))
    sns.boxplot(x='Churn', y='tenure', data=df, palette=PALETTE)
    plt.title("Customer Tenure vs Churn Status", pad=15)
    plt.xlabel("Churn Status")
    plt.ylabel("Tenure (Months)")
    plt.tight_layout()
    plt.savefig(os.path.join(VIS_DIR, "churn_vs_tenure_boxplot.png"), dpi=300)
    plt.close()
    print("[2/8] Saved Churn vs tenure boxplot.")

    # 3. Churn vs MonthlyCharges distribution (KDE plot)
    plt.figure(figsize=(9, 5))
    sns.kdeplot(data=df, x="MonthlyCharges", hue="Churn", fill=True, common_norm=False, palette=PALETTE, alpha=0.5, linewidth=2)
    plt.title("Monthly Charges Distribution by Churn Status", pad=15)
    plt.xlabel("Monthly Charges ($)")
    plt.ylabel("Density")
    plt.tight_layout()
    plt.savefig(os.path.join(VIS_DIR, "churn_vs_monthly_charges_kde.png"), dpi=300)
    plt.close()
    print("[3/8] Saved Churn vs MonthlyCharges KDE plot.")

    # 4. Correlation heatmap of numerical features
    plt.figure(figsize=(6, 5))
    numerical_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']
    corr_matrix = df[numerical_cols].corr()
    sns.heatmap(corr_matrix, annot=True, cmap="coolwarm", fmt=".3f", linewidths=0.5, vmin=-1, vmax=1)
    plt.title("Correlation Heatmap of Numerical Features", pad=15)
    plt.tight_layout()
    plt.savefig(os.path.join(VIS_DIR, "numerical_correlation_heatmap.png"), dpi=300)
    plt.close()
    print("[4/8] Saved Correlation heatmap.")

    # 5. Churn rate by Contract type (grouped bar chart)
    plt.figure(figsize=(8, 5))
    # Calculate churn rates per contract
    contract_churn = df.groupby('Contract')['Churn'].value_counts(normalize=True).rename('percentage').mul(100).reset_index()
    ax = sns.barplot(x='Contract', y='percentage', hue='Churn', data=contract_churn, palette=PALETTE)
    plt.title("Churn Rate by Contract Type", pad=15)
    plt.xlabel("Contract Type")
    plt.ylabel("Percentage (%)")
    # Annotate bars
    for p in ax.patches:
        height = p.get_height()
        if height > 0:
            ax.annotate(f'{height:.1f}%',
                        (p.get_x() + p.get_width() / 2., height),
                        ha='center', va='bottom', xytext=(0, 3),
                        textcoords='offset points', fontsize=9)
    plt.ylim(0, 110)
    plt.tight_layout()
    plt.savefig(os.path.join(VIS_DIR, "churn_by_contract.png"), dpi=300)
    plt.close()
    print("[5/8] Saved Churn rate by Contract type chart.")

    # 6. Churn rate by PaymentMethod (grouped bar chart)
    plt.figure(figsize=(10, 6))
    payment_churn = df.groupby('PaymentMethod')['Churn'].value_counts(normalize=True).rename('percentage').mul(100).reset_index()
    ax = sns.barplot(x='PaymentMethod', y='percentage', hue='Churn', data=payment_churn, palette=PALETTE)
    plt.title("Churn Rate by Payment Method", pad=15)
    plt.xlabel("Payment Method")
    plt.ylabel("Percentage (%)")
    plt.xticks(rotation=15, ha='right')
    for p in ax.patches:
        height = p.get_height()
        if height > 0:
            ax.annotate(f'{height:.1f}%',
                        (p.get_x() + p.get_width() / 2., height),
                        ha='center', va='bottom', xytext=(0, 3),
                        textcoords='offset points', fontsize=9)
    plt.ylim(0, 110)
    plt.tight_layout()
    plt.savefig(os.path.join(VIS_DIR, "churn_by_payment_method.png"), dpi=300)
    plt.close()
    print("[6/8] Saved Churn rate by PaymentMethod chart.")

    # 7. Churn rate by InternetService type (grouped bar chart)
    plt.figure(figsize=(8, 5))
    internet_churn = df.groupby('InternetService')['Churn'].value_counts(normalize=True).rename('percentage').mul(100).reset_index()
    ax = sns.barplot(x='InternetService', y='percentage', hue='Churn', data=internet_churn, palette=PALETTE)
    plt.title("Churn Rate by Internet Service Type", pad=15)
    plt.xlabel("Internet Service Type")
    plt.ylabel("Percentage (%)")
    for p in ax.patches:
        height = p.get_height()
        if height > 0:
            ax.annotate(f'{height:.1f}%',
                        (p.get_x() + p.get_width() / 2., height),
                        ha='center', va='bottom', xytext=(0, 3),
                        textcoords='offset points', fontsize=9)
    plt.ylim(0, 110)
    plt.tight_layout()
    plt.savefig(os.path.join(VIS_DIR, "churn_by_internet_service.png"), dpi=300)
    plt.close()
    print("[7/8] Saved Churn rate by InternetService type chart.")

    # 8. Pairplot of key numerical features colored by Churn
    # Limit to sample for speed, pairplot is heavy
    pairplot_df = df[['tenure', 'MonthlyCharges', 'TotalCharges', 'Churn']]
    g = sns.pairplot(pairplot_df, hue='Churn', palette=PALETTE, height=2.5, plot_kws={'alpha': 0.6})
    g.fig.suptitle("Pairplot of Numerical Features by Churn Status", y=1.02, fontsize=14)
    g.savefig(os.path.join(VIS_DIR, "numerical_pairplot.png"), dpi=300)
    plt.close()
    print("[8/8] Saved Pairplot of numerical features.")
    
    print("\n[Success] All 8 EDA visualizations generated and saved in 'visualizations/' directory.")

if __name__ == "__main__":
    generate_visualizations()
