from sklearn.linear_model import LinearRegression
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

data = load_iris()
df = pd.DataFrame(data.data, columns=data.feature_names)

X = df.drop("petal length (cm)", axis=1)  # Use 3 features
y = df["petal length (cm)"]               # Target: Petal Length

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

predictions = model.predict(X_test)
print("Predictions:\n", predictions[:5])

mse = mean_squared_error(y_test, predictions)
r2 = r2_score(y_test, predictions)
print(f"\nMean Squared Error: {mse:.2f}")
print(f"R² Score: {r2:.2f}")

sample = [[5.1, 3.5, 0.2]]  # [sepal length, sepal width, petal width]
pred = model.predict(sample)[0]
print(f"\nPredicted Petal Length for {sample[0]} → {pred:.2f} cm")

plt.figure(figsize=(6, 6))
plt.scatter(y_test, predictions, color='blue')
plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--')
plt.xlabel("Actual Petal Length (cm)")
plt.ylabel("Predicted Petal Length (cm)")
plt.title("Actual vs Predicted Petal Length")
plt.grid(True)
plt.show()
