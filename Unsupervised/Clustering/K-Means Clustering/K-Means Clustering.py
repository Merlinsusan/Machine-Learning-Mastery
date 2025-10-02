from sklearn.cluster import KMeans
from sklearn.datasets import load_iris
import matplotlib.pyplot as plt
import numpy as np

iris = load_iris()
X = iris.data

kmeans = KMeans(n_clusters=3, random_state=0)
kmeans.fit(X)

labels = kmeans.labels_
centroids = kmeans.cluster_centers_

plt.figure(figsize=(8, 6))
plt.scatter(X[:, 2], X[:, 3], c=labels, cmap='viridis', s=50)  
plt.scatter(centroids[:, 2], centroids[:, 3], s=200, c='red', marker='X', label='Centroids')
plt.xlabel('Petal Length (cm)')
plt.ylabel('Petal Width (cm)')
plt.title('KMeans Clustering of Iris Dataset')
plt.legend()
plt.grid(True)
plt.show()

print("Cluster Centers:\n", centroids)
