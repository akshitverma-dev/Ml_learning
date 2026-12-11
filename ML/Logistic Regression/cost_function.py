import numpy as np 
import matplotlib.pyplot as plt
X_train = np.array([0., 1, 2, 3, 4, 5],dtype=np.longdouble)
y_train = np.array([0,  0, 0, 1, 1, 1],dtype=np.longdouble)

def cost_function(X, y, w, b):
    z = np.dot(X,w) + b
    f_wb = 1/(1+np.exp((-1)*z))  
    m = X.shape[0]
    cost = 0
    for i in range(m):
        
        if y[i] == 1:
            loss = (-1)*(np.log(f_wb[i]))
        else:
            loss = (-1)*(np.log(1-f_wb[i]))
        cost += loss    
    cost/=m
    return cost
