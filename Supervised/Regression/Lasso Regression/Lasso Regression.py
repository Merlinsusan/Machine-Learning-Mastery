from sklearn.linear_model import Lasso
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import pandas as pd

data = load_iris()
df = pd.DataFrame(data.data, columns=data.feature_names)

X = df.drop("petal length (cm)", axis=1)
y = df["petal length (cm)"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = Lasso(alpha=0.1)
model.fit(X_train, y_train)

predictions = model.predict(X_test)
print("\nPredictions:\n", predictions)

mse = mean_squared_error(y_test, predictions)
r2 = r2_score(y_test, predictions)
print(f"\nMean Squared Error: {mse:.2f}")
print(f"R² Score: {r2:.2f}")

sample = pd.DataFrame([[5.1, 3.5, 0.2]], columns=X.columns)
single_pred = model.predict(sample)[0]
print(f"\nPredicted Petal Length for [5.1, 3.5, 0.2] → {single_pred:.2f} cm")
