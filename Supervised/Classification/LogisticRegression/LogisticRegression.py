from sklearn.linear_model import LogisticRegression
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
import pandas as pd

data = load_iris()
X = data.data
y = data.target > 0

# df = pd.read_csv("Iris.csv")
# df.drop("Id", axis=1, inplace=True)
# X = df.iloc[:, 0:4].values
# y = df["Species"].apply(lambda x: 1 if x != "Iris-setosa" else 0)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LogisticRegression()
model.fit(X_train, y_train)

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)
print(f"\nModel Accuracy: {accuracy * 100:.2f}%")

cm = confusion_matrix(y_test, predictions)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Setosa", "Non-Setosa"])
disp.plot(cmap='Blues')
plt.title("Confusion Matrix")
plt.show()

# try:
#     print("\nEnter flower features in cm to predict if it is 'Setosa' or 'Not Setosa':")
#     sepal_length = float(input("Sepal length: "))
#     sepal_width = float(input("Sepal width: "))
#     petal_length = float(input("Petal length: "))
#     petal_width = float(input("Petal width: "))
# 
#     sample = [[sepal_length, sepal_width, petal_length, petal_width]]
#     pred = model.predict(sample)[0]
#     result = "Non-Setosa" if pred else "Setosa"
#     print(f"\nPrediction: The flower is likely → {result}")
# 
# except ValueError:
#     print("Invalid input. Please enter numeric values.")
# 