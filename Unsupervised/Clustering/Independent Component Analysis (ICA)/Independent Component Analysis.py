from sklearn.decomposition import FastICA
from sklearn.datasets import load_iris
import matplotlib.pyplot as plt
import numpy as np

data = load_iris()
X = data.data
y = data.target
target_names = data.target_names

ica = FastICA(n_components=2, random_state=0)
X_ica = ica.fit_transform(X)

print("Reduced data shape:", X_ica.shape)

plt.figure(figsize=(8, 6))
for label in np.unique(y):
    plt.scatter(
        X_ica[y == label, 0], X_ica[y == label, 1],
        label=target_names[label]
    )

plt.xlabel("Independent Component 1")
plt.ylabel("Independent Component 2")
plt.title("ICA of Iris Dataset (2D Projection)")
plt.legend()
plt.grid(True)
plt.show()
