from sklearn.semi_supervised import LabelPropagation
from sklearn.datasets import make_classification
import numpy as np

X, y_true = make_classification(n_samples=100, n_features=20, n_informative=15, random_state=0)

y = np.copy(y_true)
y[50:] = -1  

model = LabelPropagation(kernel='rbf', gamma=0.1)
model.fit(X, y)

predictions = model.predict(X)

print("True Labels (first 60):     ", y_true[:60])
print("Predicted Labels (first 60):", predictions[:60])
