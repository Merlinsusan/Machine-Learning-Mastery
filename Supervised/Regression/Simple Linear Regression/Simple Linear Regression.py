from sklearn.linear_model import LinearRegression
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt

data = load_iris()
X = data.data[:, [0, 1, 3]]  
y = data.data[:, 2]          

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

predictions = model.predict(X_test)

mse = mean_squared_error(y_test, predictions)
r2 = r2_score(y_test, predictions)
print(f"\nMean Squared Error (MSE): {mse:.2f}")
print(f"R² Score (Goodness of Fit): {r2:.2f}")

plt.figure(figsize=(8, 5))
plt.scatter(y_test, predictions, color='blue', edgecolor='k')
plt.plot([min(y_test), max(y_test)], [min(y_test), max(y_test)], color='red', linestyle='--')  # Perfect prediction line
plt.xlabel("Actual Petal Length (cm)")
plt.ylabel("Predicted Petal Length (cm)")
plt.title("Actual vs Predicted Petal Length (Linear Regression)")
plt.grid(True)
plt.show()

sample = [[5.1, 3.5, 0.2]]
pred = model.predict(sample)[0]
print(f"\nPredicted Petal Length for sample {sample}: {pred:.2f} cm")
