from sklearn.decomposition import PCA
from sklearn.datasets import load_iris
import matplotlib.pyplot as plt
import numpy as np

data = load_iris()
X = data.data
y = data.target
target_names = data.target_names

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X)

print("Reduced data shape:", X_pca.shape)

plt.figure(figsize=(8, 6))
for label in np.unique(y):
    plt.scatter(
        X_pca[y == label, 0], X_pca[y == label, 1],
        label=target_names[label]
    )

plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.title("PCA of Iris Dataset (2D Projection)")
plt.legend()
plt.grid(True)
plt.show()
