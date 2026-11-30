import numpy as np 
from sklearn.linear_model import SGDRegressor
from sklearn.preprocessing import StandardScaler

x_train = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
y_train = np.array([28.5, 25.0, 23.2, 20.5, 18.0, 16.5, 14.0, 12.2, 10.5, 8.0])
X_train = x_train.reshape(-1,1)
scale = StandardScaler()
X_scaled = scale.fit_transform(X_train)


sgdr = SGDRegressor(max_iter=10000)
sgdr.fit(X_scaled, y_train)
print(sgdr.coef_)
print(f"number of iterations completed: {sgdr.n_iter_}, number of weight updates: {sgdr.t_}")