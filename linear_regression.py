import numpy as np
import matplotlib.pyplot as plt


class LinearRegression:
    """Linear regression trained with gradient descent, using only NumPy."""

    def __init__(self, lr=0.01, epochs=1000):
        self.lr = lr              # learning rate (eta)
        self.epochs = epochs      # number of gradient descent steps
        self.w = None             # weights (slope), set in fit()
        self.b = 0.0              # bias (intercept)
        self.losses = []          # MSE after each epoch, for plotting

    def _mse(self, y, y_pred): #m Mean Squared Error: the average of the squared residuals 
        return ((y - y_pred) ** 2).mean()
    
    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.w = np.zeros(n_features)
        self.losses = []
        for _ in range(self.epochs):
            y_pred = self.predict(X)
            # TODO: residuals for every point at once
            # TODO: dw and db from your derived gradients
            # TODO: update self.w and self.b (compute both gradients first!)
            # TODO: append this epoch's MSE to self.losses
        return self

    def predict(self, X):
        return X @ self.w + self.b

    def score(self, X, y):
        """Return R^2 = 1 - RSS/TSS."""
        # TODO
        pass
