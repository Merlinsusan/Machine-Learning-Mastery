from sklearn.neighbors import KNeighborsClassifier
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
import pandas as pd

data = load_iris()
X = data.data
y = data.target
target_names = data.target_names  # ['setosa', 'versicolor', 'virginica']

# df = pd.read_csv("Iris.csv")
# df.drop("Id", axis=1, inplace=True)  # drop if 'Id' column exists
# X = df.iloc[:, 0:4].values
# y = df["Species"].map({
#     "Iris-setosa": 0,
#     "Iris-versicolor": 1,
#     "Iris-virginica": 2
# }).values
# target_names = ["setosa", "versicolor", "virginica"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = KNeighborsClassifier(n_neighbors=3)
model.fit(X_train, y_train)

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)
print(f"\nModel Accuracy: {accuracy * 100:.2f}%")

cm = confusion_matrix(y_test, predictions)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=target_names)
disp.plot(cmap='Blues')
plt.title("Confusion Matrix")
plt.show()

# try:
#     print("\nEnter flower features in cm to predict the species:")
#     sepal_length = float(input("Sepal length: "))
#     sepal_width = float(input("Sepal width: "))
#     petal_length = float(input("Petal length: "))
#     petal_width = float(input("Petal width: "))
# 
#     sample = [[sepal_length, sepal_width, petal_length, petal_width]]
#     prediction = model.predict(sample)[0]
#     print(f"\nPredicted flower species: {target_names[prediction].capitalize()}")
# 
# except ValueError:
#     print("Invalid input. Please enter numeric values.")
