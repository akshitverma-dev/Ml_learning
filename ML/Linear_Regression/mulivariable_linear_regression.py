import numpy as np 

X_train = np.array([[2104, 5, 1, 45], 
                    [1416, 3, 2, 40], 
                    [852, 2, 1, 35]])

y_train = np.array([460, 232, 178])

print(X_train.shape)

# PREDICTING THE F_WB BY ITERATING OVER EACH ROW OF THE X AND EACH ELEMENT OF W AND THEM MULTIPLYING THEM 
def single_loop_prediction(X,w,b):
    m = X.shape[0]
    p = 0
    for i in range(m):
        p += X[i]*w[i]
    p+=b
    return p

# FASTER WAY TO DO THE SAME USING NUMPY'S DOT PRODUCT METHOD
def zero_loop_prediction(X,w,b):
    p = np.dot(X,w) + b 
    return p 

def compute_cost(X,y,w,b):
    m = X.shape[0]
    error_sum = 0
    f_wb = np.dot(X,w) + b
    for i in range(m):
        error_sum += (f_wb[i] - y[i])**2
    error_sum/=(2*m)
    return error_sum

def compute_gradient(X,y,w,b):
    m,n = X.shape
    dw = np.zeros((n,))
    db = 0
    err = np.dot(X,w) - y
    dw = np.dot(X.T, err)/m 
    db = np.sum(err)/m
    return dw, db

def gradient_descent(X,y,w,b,nums_iters,alpha):
    for i in range(nums_iters):
        dw, db = compute_gradient(X,y,w,b)
        w = w - (alpha*dw)
        b = b - (alpha*db)
    return w,b