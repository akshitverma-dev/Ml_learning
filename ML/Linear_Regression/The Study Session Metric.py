import numpy as np 

X_train = np.array([
    [7.5, 150.0, 15.0],
    [5.0, 400.0, 35.0],
    [8.0, 50.0,  5.0],
    [4.5, 550.0, 45.0],
    [6.5, 200.0, 20.0]
])

y_train = np.array([85.0, 65.0, 92.0, 45.0, 78.0])
X_mean = np.mean(X_train, axis=0)
X_std = np.std(X_train,  axis=0)
X_scaled = (X_train - X_mean)/X_std

def compute_gradient(X,y,w,b):
    m = X.shape[0]
    err = np.dot(X,w) + b - y
    dw = np.dot(X.T, err)/m
    db = np.sum(err)/m
    return dw, db 

def gradient_descent(X,y,w,b,nums_iters, alpha):
    for i in range(nums_iters):
        dw, db = compute_gradient(X,y,w,b)
        w = w - alpha*dw
        b = b - alpha*db 
    return w,b
w_in = np.array([0,0,0])
w, b = gradient_descent(X_scaled, y_train ,w_in, 0, 10000, 0.1)
