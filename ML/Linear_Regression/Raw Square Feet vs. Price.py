import numpy as np 
x_train = np.array([850.0, 1200.0, 1500.0, 1850.0, 2100.0, 2500.0, 3000.0])
y_train = np.array([175000.0, 240000.0, 295000.0, 360000.0, 410000.0, 490000.0, 585000.0])
x_mean = np.mean(x_train)
x_std = np.std(x_train)
x_scaled = (x_train - x_mean) / x_std

def compute_gradient(x,y,w,b):
    m = x.shape[0]
    dw = 0 
    db = 0
    for i in range(m):
        f_wb = w*x[i] + b
        dw += (f_wb - y[i])*x[i]
        db += (f_wb - y[i])
    dw /= m 
    db /= m 
    return dw, db 

def gradient_descent(x,y,w,b,alpha, num_iters):
    for i in range(num_iters):
        dw , db = compute_gradient(x,y,w,b)
        w = w - (alpha*dw)
        b = b - (alpha*db)
    return w, b

w, b = gradient_descent(x_scaled, y_train, 0,0, 0.01 , 10000)
print(f"w: {w:.2f}  b: {b:.2f}")
w_orig = w / x_std
b_orig = b - (w * x_mean / x_std)
print(f"Original units -> w: {w_orig:.2f}  b: {b_orig:.2f}")