from sklearn.ensemble import IsolationForest
import numpy as np

X = np.array([[1], [2], [3], [100], [5]])

model = IsolationForest(contamination=0.1)
model.fit(X)

predictions = model.predict(X)

print("Predictions (-1 is anomaly):", predictions)
