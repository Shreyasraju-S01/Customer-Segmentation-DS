"""
Customer Segmentation using K-Means Clustering
Beginner-friendly script suitable for demonstration or internship project.
Saves visualizations to a `graphs` folder and the clustered CSV as `customer_segments.csv`.
"""

# Import required libraries
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# ---------------------------
# Configuration / constants
# ---------------------------
DATA_PATH = 'customer_data.csv'                # input dataset (placed in project folder)
OUTPUT_CSV = 'customer_segments.csv'           # clustered output
GRAPHS_DIR = 'graphs'                          # folder to save plots
RANDOM_STATE = 42

# Create graphs directory if it doesn't exist
os.makedirs(GRAPHS_DIR, exist_ok=True)

# ---------------------------
# 1) Load and display dataset
# ---------------------------
print('\nLoading dataset from', DATA_PATH)
df = pd.read_csv(DATA_PATH)
print('\nFirst 5 rows:')
print(df.head())

# ---------------------------
# 2) Preprocessing
# ---------------------------
print('\nChecking for missing values:')
print(df.isnull().sum())

# Encode Gender column (Male -> 0, Female -> 1)
if 'Gender' in df.columns:
    print('\nEncoding `Gender` column...')
    df['Gender_Encoded'] = df['Gender'].map({'Male': 0, 'Female': 1})

print('\nDataset info:')
print(df.info())

# ---------------------------
# 3) Exploratory Data Analysis (EDA)
# ---------------------------
sns.set(style='whitegrid')

# Age distribution
plt.figure(figsize=(8,4))
sns.histplot(df['Age'], bins=20, kde=True, color='steelblue')
plt.title('Age Distribution')
plt.xlabel('Age')
plt.tight_layout()
plt.savefig(os.path.join(GRAPHS_DIR, 'age_distribution.png'))
plt.close()

# Annual Income distribution
plt.figure(figsize=(8,4))
sns.histplot(df['Annual_Income'], bins=20, kde=True, color='seagreen')
plt.title('Annual Income Distribution')
plt.xlabel('Annual Income')
plt.tight_layout()
plt.savefig(os.path.join(GRAPHS_DIR, 'income_distribution.png'))
plt.close()

# Spending Score distribution
plt.figure(figsize=(8,4))
sns.histplot(df['Spending_Score'], bins=20, kde=True, color='darkorange')
plt.title('Spending Score Distribution')
plt.xlabel('Spending Score')
plt.tight_layout()
plt.savefig(os.path.join(GRAPHS_DIR, 'spending_distribution.png'))
plt.close()

# Income vs Spending scatter
plt.figure(figsize=(8,6))
sns.scatterplot(x='Annual_Income', y='Spending_Score', hue='Gender' if 'Gender' in df.columns else None, data=df, palette='tab10')
plt.title('Annual Income vs Spending Score')
plt.tight_layout()
plt.savefig(os.path.join(GRAPHS_DIR, 'income_vs_spending.png'))
plt.close()

# Correlation heatmap
plt.figure(figsize=(8,6))
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
corr = df[numeric_cols].corr()
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm')
plt.title('Correlation Heatmap')
plt.tight_layout()
plt.savefig(os.path.join(GRAPHS_DIR, 'correlation_heatmap.png'))
plt.close()

print(f'\nEDA plots saved to `{GRAPHS_DIR}`')

# ---------------------------
# 4) Define clustering features
# ---------------------------
features = ['Annual_Income', 'Spending_Score']
X = df[features].values

# Standardize features to improve K-Means performance
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ---------------------------
# 5) Elbow Method to find optimal k
# ---------------------------
print('\nComputing Elbow method (inertia) for k=1..10...')
inertias = []
K_RANGE = range(1, 11)
for k in K_RANGE:
    km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
    km.fit(X_scaled)
    inertias.append(km.inertia_)

plt.figure(figsize=(8,4))
plt.plot(K_RANGE, inertias, '-o')
plt.xlabel('Number of clusters (k)')
plt.ylabel('Inertia')
plt.title('Elbow Method for Optimal k')
plt.xticks(K_RANGE)
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(GRAPHS_DIR, 'elbow_method.png'))
plt.close()

# Heuristic: choose k where the elbow appears. For demonstration pick k=4 unless user decides otherwise.
# You can inspect `graphs/elbow_method.png` to choose another k.
optimal_k = 4
print(f'\nSelected number of clusters: {optimal_k} (change after inspecting elbow plot if desired)')

# ---------------------------
# 6) Apply K-Means Clustering
# ---------------------------
kmeans = KMeans(n_clusters=optimal_k, random_state=RANDOM_STATE, n_init=10)
labels = kmeans.fit_predict(X_scaled)

# Add cluster labels to original dataframe
df['Cluster'] = labels

# Compute cluster centers in original feature space
centers_scaled = kmeans.cluster_centers_
centers = scaler.inverse_transform(centers_scaled)
centers_df = pd.DataFrame(centers, columns=features)
centers_df['Cluster'] = centers_df.index

print('\nCluster centers (in original feature scale):')
print(centers_df)

# ---------------------------
# 7) Visualize clusters
# ---------------------------
plt.figure(figsize=(8,6))
palette = sns.color_palette('tab10', optimal_k)
for i in range(optimal_k):
    cluster_data = df[df['Cluster'] == i]
    plt.scatter(cluster_data['Annual_Income'], cluster_data['Spending_Score'], s=40, color=palette[i], label=f'Cluster {i}', alpha=0.6)

# Plot centers
plt.scatter(centers_df['Annual_Income'], centers_df['Spending_Score'], s=250, c='black', marker='X', label='Centers')
plt.xlabel('Annual Income')
plt.ylabel('Spending Score')
plt.title('Customer Segments (K-Means)')
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(GRAPHS_DIR, 'kmeans_clusters.png'))
plt.close()

print(f'\nCluster visualization saved to `{GRAPHS_DIR}/kmeans_clusters.png`')

# ---------------------------
# 8) Interpret clusters
# ---------------------------
# We'll use the centers and dataset medians to assign readable labels.
median_income = df['Annual_Income'].median()
median_spend = df['Spending_Score'].median()

def interpret(center_income, center_spend, med_inc=median_income, med_sp=median_spend):
    if center_income >= med_inc and center_spend >= med_sp:
        return 'Premium Customers (High income, High spending)'
    if center_income < med_inc and center_spend < med_sp:
        return 'Budget Customers (Low income, Low spending)'
    if center_income >= med_inc and center_spend < med_sp:
        return 'High Income Low Spending Customers'
    return 'Moderate Customers'

centers_df['Interpretation'] = centers_df.apply(lambda r: interpret(r['Annual_Income'], r['Spending_Score']), axis=1)
print('\nCluster interpretations:')
print(centers_df[['Cluster','Annual_Income','Spending_Score','Interpretation']])

# Map interpretations back to df
interpret_map = centers_df.set_index('Cluster')['Interpretation'].to_dict()
df['Cluster_Interpretation'] = df['Cluster'].map(interpret_map)

# ---------------------------
# 9) Save clustered dataset
# ---------------------------
output_path = OUTPUT_CSV
save_cols = ['Customer_ID','Age','Gender','Annual_Income','Spending_Score','Purchase_Frequency','Cluster','Cluster_Interpretation']
# Some datasets may not have all fields; adapt gracefully
save_cols = [c for c in save_cols if c in df.columns]
df.to_csv(output_path, index=False)
print(f'\nClustered dataset saved to {output_path}')

# ---------------------------
# 10) Final summary outputs
# ---------------------------
print('\n--- Final Summary ---')
print('Number of clusters:', optimal_k)
print('\nCluster centers:')
print(centers_df[['Cluster','Annual_Income','Spending_Score','Interpretation']])

print('\nSample customer records with cluster labels:')
print(df[save_cols].head(10))

print('\nAll done. Inspect the `graphs` folder and `customer_segments.csv` for results.')
