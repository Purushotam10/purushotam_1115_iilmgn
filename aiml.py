import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import silhouette_score, classification_report
import shap

# ==========================================
# 1. SYNTHETIC DATA GENERATION (Simulating Smart Meters)
# ==========================================
def generate_synthetic_data(n_households=1000):
    print("Generating synthetic smart meter data...")
    # We create 48 time steps (every 30 mins for 24 hours)
    time_cols = [f"{h:02d}:{m:02d}" for h in range(24) for m in (0, 30)]
    data = []
    
    # We simulate 3 main behaviors to ensure clustering works
    for _ in range(n_households):
        profile_type = np.random.choice(['evening_peak', 'morning_peak', 'night_owl'])
        
        # Base load (fridge, standby devices)
        usage = np.random.uniform(0.1, 0.3, 48)
        
        if profile_type == 'evening_peak':
            # Spike between 6 PM (index 36) and 10 PM (index 44)
            usage[36:44] += np.random.uniform(0.8, 1.5, 8)
        elif profile_type == 'morning_peak':
            # Spike between 6 AM (index 12) and 9 AM (index 18)
            usage[12:18] += np.random.uniform(0.7, 1.2, 6)
        elif profile_type == 'night_owl':
            # Spike between 11 PM (index 46) and 4 AM (index 8)
            usage[46:] += np.random.uniform(0.6, 1.0, 2)
            usage[:8] += np.random.uniform(0.6, 1.0, 8)
            
        # Add random noise
        usage += np.random.normal(0, 0.05, 48)
        usage = np.clip(usage, 0, None) # No negative energy
        data.append(usage)
        
    df = pd.DataFrame(data, columns=time_cols)
    return df

# Load the data
df = generate_synthetic_data(n_households=500)
print(f"Data Shape: {df.shape} (Households, TimeSteps)")

# ==========================================
# 2. DATA PREPROCESSING
# ==========================================
print("\nPreprocessing data...")
# Normalization (0-1 Scaling) - Crucial for comparing patterns, not magnitude
scaler = MinMaxScaler()
df_normalized = pd.DataFrame(scaler.fit_transform(df.T).T, columns=df.columns)

# ==========================================
# 3. DIMENSIONALITY REDUCTION (PCA)
# ==========================================
print("Applying PCA...")
pca = PCA(n_components=2) # Reduce to 2D for visualization
pca_result = pca.fit_transform(df_normalized)

# ==========================================
# 4. CLUSTERING (K-Means)
# ==========================================
print("Running K-Means Clustering...")
# In your PPT you used k=7. For this small demo, we'll let it find the patterns.
k = 3 # Simplified for demo clarity (Evening, Morning, Night)
kmeans = KMeans(n_clusters=k, random_state=42)
clusters = kmeans.fit_predict(df_normalized)

# Add cluster labels to our dataframe
df_normalized['Cluster'] = clusters
print(f"Clusters assigned: {np.unique(clusters)}")

# Calculate Silhouette Score (Math Proof)
score = silhouette_score(df_normalized.drop('Cluster', axis=1), clusters)
print(f"Silhouette Score: {score:.2f} (Higher is better)")

# ==========================================
# 5. CLASSIFICATION & XAI (The "Explainable" Part)
# ==========================================
print("\nTraining Classifier for XAI...")
# Train a Random Forest to predict the Cluster ID
X = df_normalized.drop('Cluster', axis=1)
y = df_normalized['Cluster']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

clf = RandomForestClassifier(n_estimators=100, random_state=42)
clf.fit(X_train, y_train)

print(f"Classifier Accuracy: {clf.score(X_test, y_test):.2f}")

# ==========================================
# 6. SHAP EXPLANATION
# ==========================================
print("Generating SHAP Explanations...")

# Create a SHAP explainer
explainer = shap.TreeExplainer(clf)
shap_values = explainer.shap_values(X_test)

# ==========================================
# 7. VISUALIZATIONS
# ==========================================
# Plot 1: The Mean Load Profiles (What the clusters look like)
plt.figure(figsize=(12, 5))
for c in range(k):
    cluster_data = df_normalized[df_normalized['Cluster'] == c].drop('Cluster', axis=1)
    mean_profile = cluster_data.mean()
    plt.plot(mean_profile, label=f'Cluster {c}')

plt.title("Mean Load Profiles (Centroids)")
plt.xticks(range(0, 48, 4), df.columns[::4], rotation=45)
plt.ylabel("Normalized Usage")
plt.legend()
plt.show()

# Plot 2: SHAP Summary (Why the model chose these clusters)
# This shows which time of day was most important for the decision
print("Displaying SHAP Summary Plot...")
shap.summary_plot(shap_values, X_test, plot_type="bar", class_names=["Cluster 0", "Cluster 1", "Cluster 2"])