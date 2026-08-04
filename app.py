import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
from scipy.cluster.hierarchy import dendrogram, linkage

os.makedirs("plots", exist_ok=True)

df = pd.read_csv("Mall_Customers.csv")
print(df.head())

X = df[["Annual Income (k$)", "Spending Score (1-100)"]]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

inertia = []
k_range = range(2, 11)
for k in k_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(X_scaled)
    inertia.append(km.inertia_)

plt.plot(list(k_range), inertia, marker="o")
plt.xlabel("Number of Clusters (k)")
plt.ylabel("Inertia")
plt.title("Elbow Method")
plt.savefig("plots/elbow_method.png")
plt.close()

kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
df["KMeans_Cluster"] = kmeans.fit_predict(X_scaled)
print("KMeans Silhouette Score:", silhouette_score(X_scaled, df["KMeans_Cluster"]))

dbscan = DBSCAN(eps=0.3, min_samples=5)
df["DBSCAN_Cluster"] = dbscan.fit_predict(X_scaled)
n_dbscan_clusters = len(set(df["DBSCAN_Cluster"])) - (1 if -1 in df["DBSCAN_Cluster"].values else 0)
print("DBSCAN clusters found:", n_dbscan_clusters)
if n_dbscan_clusters > 1:
    mask = df["DBSCAN_Cluster"] != -1
    print("DBSCAN Silhouette Score:", silhouette_score(X_scaled[mask], df["DBSCAN_Cluster"][mask]))

hierarchical = AgglomerativeClustering(n_clusters=5)
df["Hierarchical_Cluster"] = hierarchical.fit_predict(X_scaled)
print("Hierarchical Silhouette Score:", silhouette_score(X_scaled, df["Hierarchical_Cluster"]))

linked = linkage(X_scaled, method="ward")
plt.figure(figsize=(8, 5))
dendrogram(linked)
plt.title("Hierarchical Clustering Dendrogram")
plt.xlabel("Customers")
plt.ylabel("Distance")
plt.savefig("plots/dendrogram.png")
plt.close()

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)
plt.scatter(X_pca[:, 0], X_pca[:, 1], c=df["KMeans_Cluster"], cmap="tab10")
plt.xlabel("PCA Component 1")
plt.ylabel("PCA Component 2")
plt.title("Clusters Visualized with PCA")
plt.savefig("plots/pca_clusters.png")
plt.close()

print("\nCluster Profiles (KMeans):")
print(df.groupby("KMeans_Cluster")[["Age", "Annual Income (k$)", "Spending Score (1-100)"]].mean())

df.to_csv("Mall_Customers_clustered.csv", index=False)
print("\nDone.")
