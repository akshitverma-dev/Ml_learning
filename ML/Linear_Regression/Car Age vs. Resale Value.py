import numpy as np 
x_train = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
y_train = np.array([28.5, 25.0, 23.2, 20.5, 18.0, 16.5, 14.0, 12.2, 10.5, 8.0])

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
        dw, db = compute_gradient(x, y, w, b)
        w = w - (alpha*dw)
        b = b - (alpha*db)
    return w, b

w, b = gradient_descent(x_train, y_train,0,0, 0.01, 50000)
print(f"w: {w:.2f} b: {b:.2f}")
