import numpy as np
import matplotlib.pyplot as plt

from linear_regression import LinearRegression

# Fake data where the true answer is known: y = 3x + 2, plus noise
np.random.seed(0)
X = np.random.rand(100, 1) * 10
y = 3 * X[:, 0] + 2 + np.random.randn(100)

model = LinearRegression(lr=0.01, epochs=1000)
model.fit(X, y)
print("w:", model.w, "b:", model.b)
print("R^2:", model.score(X, y))

# TODO: compare with sklearn.linear_model.LinearRegression on the same data
# TODO: plot model.losses and save it to plots/loss.png
