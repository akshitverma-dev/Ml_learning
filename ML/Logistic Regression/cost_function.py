import numpy as np 
import matplotlib.pyplot as plt
X_train = np.array()
y_train = np.array()
def cost_function(X, y, w, b):
    z = np.dot(X,w) + b
    f_wb = 1/(1+np.exp((-1)*z))  
    m = X.shape[0]
    cost = 0
    for i in range(m):
        
        if y[i] == 1:
            loss = (-1)*(np.log(f_wb[i]))
            cost += loss
        else:
            loss = (-1)*(np.log(1-f_wb[i]))
            cost += loss
    return cost
