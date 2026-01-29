import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
from softmax import SoftmaxRegression

df = pd.read_csv('Iris.csv')
X = df[['SepalLengthCm', 'PetalLengthCm', 'PetalWidthCm']].to_numpy() #'SepalWidthCm', exluded
y = df['Species'].to_numpy()
scaler = StandardScaler()
X = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=1234)

def accuracy(y_true, y_pred):
    return np.sum(y_true == y_pred) / len(y_true)

regressor = SoftmaxRegression(lr=0.01, n_iters=1000)
regressor.fit(X_train, y_train)
predictions = regressor.predict(X_test)

print("Accuracy: ", accuracy(y_test, predictions))

fig = plt.figure(figsize=(8,6))
plt.subplot(2,2,1)
plt.scatter(X[:, 0], y, color="b", marker="o", s=30)
#plt.subplot(2,2,2)
#plt.scatter(X[:, 1], y, color="b", marker="o", s=30)
plt.subplot(2,2,3)
plt.scatter(X[:, 1], y, color="b", marker="o", s=30) # would be X[:, 2]
plt.subplot(2,2,4)
plt.scatter(X[:, 2], y, color="b", marker="o", s=30) # would be X[:,3]
plt.show()