import numpy as np 
x_train = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
y_train = np.array([45.0, 52.0, 61.0, 68.0, 74.0, 82.0, 88.0, 95.0])

def compute_gradient(w,b,x,y):
    dw = 0
    db = 0
    m = x.shape[0]
    for i in range(m):
        f_wb = w*x[i] + b
        dw += (f_wb - y[i])*x[i]
        db += (f_wb - y[i])
    dw /= m
    db/= m
    return dw, db


def gradiant_descent(w, b, x, y, alpha, num_iters):
    for i in range(num_iters):
        dw, db = compute_gradient(w,b,x,y)
        w = w - (alpha*dw)
        b = b - (alpha*db)
    return w,b

w,b = gradiant_descent(0,0, x_train, y_train, 0.001, 10000)
print(f"w: {w:.2f}  b: {b:.2f}")