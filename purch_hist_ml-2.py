import pandas as pd
df = pd.read_csv("E://foordeliver//aids//Project//ML tasks//Mall_Customers.csv")  # from that Kaggle dataset
print(df.head())
print(df.info())

features = ['Annual Income (k$)', 'Spending Score (1-100)']
X = df[features]

from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

wcss = []
for k in range(1, 11):
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit(X_scaled)
    wcss.append(kmeans.inertia_)

plt.plot(range(1, 11), wcss, marker='o')
plt.xlabel('Number of clusters (k)')
plt.ylabel('WCSS (within-cluster sum of squares)')
plt.title('Elbow Method For Optimal k')
plt.show()

kmeans = KMeans(n_clusters=5, random_state=42)
cluster_labels = kmeans.fit_predict(X_scaled)
df['Cluster'] = cluster_labels

cluster_summary = df.groupby('Cluster')[features].mean()
print(cluster_summary)

num_clusters=5

plt.figure(figsize=(8,6))

# Plot each cluster
for cluster in range(num_clusters):   # num_clusters = 5 in your case
    plt.scatter(
        X_scaled[cluster_labels == cluster, 0],
        X_scaled[cluster_labels == cluster, 1],
        label=f'Cluster {cluster}'
    )

plt.xlabel('Annual Income (scaled)')
plt.ylabel('Spending Score (scaled)')
plt.title('Customer Segments')
plt.legend()
plt.show()
