import numpy as np 
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
X_raw = np.array([
    [2100.0, 65.0],
    [2150.0, 72.0],
    [2200.0, 80.0],
    [2050.0, 85.0],
    [1800.0, 92.0],
    [1500.0, 98.0]
])

y_train = np.array([280.0, 275.0, 250.0, 190.0, 110.0, 45.0])
X_raw = np.hstack((X_raw, X_raw[:,[1]]**2))
print(X_raw)
scaler = StandardScaler()
X_raw = scaler.fit_transform(X_raw)

lr = LinearRegression()
lr.fit(X_raw, y_train)

print(lr.coef_)