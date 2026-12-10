import numpy as np
import matplotlib.pyplot as plt

from linear_regression import LinearRegression

# Fake data where the true answer is known: y = 3x + 2, plus noise
np.random.seed(0)
X = np.random.rand(100, 1) * 10
y = 3 * X[:, 0] + 2 + np.random.randn(100)

model = LinearRegression()
model.fit(X,y)
print("slope:", model.w)
print("y_int:", model.b)



# TODO: compare with sklearn.linear_model.LinearRegression on the same data
# TODO: Plot model losses
plt.plot(model.losses)
plt.xlabel("Epochs")
plt.ylabel("MSE loss (log scale)")
plt.title("Training loss")
plt.yscale("log")
plt.savefig("plots/loss.png")
plt.show()