import numpy as np #Use for math
import matplotlib.pyplot as plt #Visualizing results

class LinearRegression:
    def __init__(self, lr=0.01, epochs=1000): #lr is small enough so that while doing gradient descent it doesn't overshoot. 
    #epochs high to update w and b to be accurate. 
    
        #settings or hyperparameters that are passed in by the caller or default to the set values. 
        self.lr = lr
        self.epochs = epochs
        
        # Learned by the fit() function 
        self.b = 0.0 #y intercept 
        self.w = None #slope(s) create one per feature once num of features is known they will be created in fit()
        
        # Recorded during training
        self.losses = []        # MSE after each epoch, for plotting the training curve
    
    def predict(self, X): 
        #return a prediction for each row of x: y_hat = wX + b
        return X @ self.w + self.b 

    def mse(self, y, y_pred): 
        #Calculate mean square error for each prediction
        return ((y - y_pred) ** 2).mean()
        #array of 100 residuals instead of for i in range(n) loop
        # sum and 1/n simplified using .mean()
    def fit(self, X, y):
        n_samples, n_features = X.shape
        #reads X's size which is (100,1) and stores the number of rows in n_samples
        #Stores number of coluns in n_features.
        self.w = np.zeros(n_features) #Makes one weight per feature since only one feature used here it creates [0.]
        self.b = 0.0
        self.losses = []
        
        for i in range(self.epochs):
            y_pred = self.predict(X)
            residuals = y - y_pred
            db = (-2/n_samples) * residuals.sum()
            dw = (-2/n_samples) * (X.T @ residuals)
            self.b = self.b - self.lr * db
            self.w = self.w - self.lr * dw
            self.losses.append(self.mse(y,y_pred))
            
        return self