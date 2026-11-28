import numpy as np
np.random.seed(42)
x_train = np.linspace(0, 10, 100)
y_train = 3.5 * x_train + 7.0 + np.random.randn(100) * 2.5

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

def gradient_descent(x,y,w,b,alpha,num_iters):
    for i in range(num_iters):
        dw , db = compute_gradient(x,y,w,b)
        w = w - (alpha*dw)
        b = b - (alpha*db)
    return w, b


w, b = gradient_descent(x_train, y_train, 0,0,0.001, 100000)
print(f"w: {w:.2f}  b: {b:.2f}")