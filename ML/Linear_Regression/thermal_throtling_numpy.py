import numpy as np 

# Column 0: GPU Clock Speed (MHz)
# Column 1: GPU Temperature (°C)
X_raw = np.array([
    [2100.0, 65.0],
    [2150.0, 72.0],
    [2200.0, 80.0],
    [2050.0, 85.0],
    [1800.0, 92.0],
    [1500.0, 98.0]
])
X_poly = np.hstack((X_raw, (X_raw[:,1]**2).reshape(-1,1)))
print(X_poly) 
X_mean = np.mean(X_poly, axis=0)
X_std = np.std(X_poly, axis=0)
X_scaled = (X_poly - X_mean)/X_std


# Target: FPS
y_train = np.array([280.0, 275.0, 250.0, 190.0, 110.0, 45.0])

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
    return w, b

w_in = np.array([0,0,0])
w,b = gradient_descent(X_scaled, y_train, w_in, 0, 10000, 0.1)
print(f"{w=}")
print(f"{b=}")