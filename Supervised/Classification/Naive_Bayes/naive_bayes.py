from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import train_test_split
from sklearn.datasets import load_iris
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, accuracy_score
import matplotlib.pyplot as plt
import pandas as pd


# data = load_iris()
# X, y = data.data, data.target
# target_names = data.target_names  # ['setosa', 'versicolor', 'virginica']


df = pd.read_csv("Iris.csv")
if 'Id' in df.columns:
    df.drop('Id', axis=1, inplace=True)  # Drop ID column if present
df['Species'] = df['Species'].astype('category')
df['Species_cat'] = df['Species'].cat.codes
X = df.iloc[:, :-2].values  # All 4 feature columns
y = df['Species_cat'].values
target_names = df['Species'].cat.categories.tolist()


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = GaussianNB()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

acc = accuracy_score(y_test, y_pred)
print(f"\nModel Accuracy on Test Data: {acc * 100:.2f}%")

cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=target_names)
disp.plot(cmap='Blues')
plt.title("Confusion Matrix")
plt.show()

try:
    print("\n Enter flower features in cm to predict the species:")
    sepal_length = float(input("Sepal length: "))
    sepal_width = float(input("Sepal width: "))
    petal_length = float(input("Petal length: "))
    petal_width = float(input("Petal width: "))

    sample = [[sepal_length, sepal_width, petal_length, petal_width]]
    prediction = model.predict(sample)[0]
    print(f"\n Predicted flower species: {target_names[prediction].capitalize()}")

except ValueError:
    print("Invalid input. Please enter numeric values.")
