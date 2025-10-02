from sklearn.semi_supervised import SelfTrainingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.datasets import load_iris
import numpy as np
import pandas as pd

iris = load_iris()
X = iris.data
y = iris.target

y_semi = np.copy(y)
y_semi[::2] = -1 

base_model = LogisticRegression(max_iter=1000)
self_training_model = SelfTrainingClassifier(base_model)

self_training_model.fit(X, y_semi)

predictions = self_training_model.predict(X)

df_result = pd.DataFrame({
    'Sepal Length': X[:, 0],
    'Sepal Width': X[:, 1],
    'Petal Length': X[:, 2],
    'Petal Width': X[:, 3],
    'True Label': y,
    'Predicted Label': predictions
})

print(df_result.head(10))
