import numpy as np

x_train = np.array([1.0, 2.0])  
y_train = np.array([300.0, 500.0])   

def compute_cost(x,y,w,b):
    
  m = x.shape[0]

  cost_sum = 0     
  for i in range(m):
      f = w*x[i] + b
      error = (f - y[i])**2
      cost_sum += error
  
  total_cost = (1/(2*m))*cost_sum 
  return total_cost

def compute_gradient(x,y,w,b):
  m = x.shape[0]
  dw = 0
  db = 0
  for i in range(m):
    f_b = w*x[i] + b
    dw += (f_b - y[i])*x[i]
    db += (f_b - y[i])
  dw /= m
  db /= m
  return dw,db
  


def gradiant_descent(w_in,b_in,x,y,alpha, nums_iters):
  w = w_in
  b = b_in
  for i in range(nums_iters):
    dw, db = compute_gradient(x,y,w,b)
    w = w - alpha*(dw)
    b = b - alpha*(db)
  return w,b

final_w , final_b = gradiant_descent(0,0,x_train,y_train,0.01, 10000)
print(f"w: {final_w:.2f} b: {final_b:.2f}")