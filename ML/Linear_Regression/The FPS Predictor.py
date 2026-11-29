import numpy as np

X_train = np.array([
    [2100.0, 16.0, 75.0],
    [1850.0, 8.0,  82.0],
    [1500.0, 8.0,  88.0],
    [2400.0, 24.0, 68.0],
    [1950.0, 16.0, 78.0]
])
y_train = np.array([240.0, 165.0, 110.0, 310.0, 215.0])
X_mean = np.mean(X_train, axis=0)
X_std = np.std(X_train, axis=0)
X_scaled = (X_train - X_mean)/X_std
print(X_scaled)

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

def compute_for_data(X,w,b):
    result = np.dot(X,w) + b
    return result

w_in = np.array([0,0,0])
w, b = gradient_descent(X_scaled, y_train, w_in, 0, 100000, 0.2)

data = np.array([2200,16,72.0])
data = (data - X_mean)/X_std

result = compute_for_data(data, w, b)
print(result)