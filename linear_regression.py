import numpy as np #Use for math
import matplotlib.pyplot as plt #Visualizing results

class LinearRegression:
    def __init__(self, lr=0.01, epochs = 1000) #lr is small enough so that while doing gradient descent it doesn't overshoot. 
    #epochs high to update w and b to be accurate. 
    
        #settings or hyperparameters that are passed in by the caller or default to the set values. 
        self.lr = 0.01
        self.epochs = 1000
        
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

