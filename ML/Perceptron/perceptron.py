import numpy as np 
class Perceptron:
    def __init__(self,eta=0.01, num_iters= 100, random_selector = 1):
        self.eta = eta
        self.num_iters = num_iters
        self.rs = random_selector
        
    
    def fit(self, X, y):
        rgen = np.random.RandomState(self.rs)
        self.w = rgen.normal(float= 0.0, scale=0.01, size=(X.shape[1]))
        self.b = np.float64(0.)
        
        self.errors = []
        for _ in range(self.num_iters):
            error = 0
            for xi, target in zip(X,y):
                update = (target - self.predict(xi))*self.eta
                self.w += update*xi
                self.b += update
                error += int(update != 0)
            self.errors.append(error)        
        return self
            
    def total(self, X):
        sumi = np.dot(X,self.w) + self.b
        return sumi
    
    def predict(self,X):
        return np.where(self.total(X) >= 0.0, 1, -1)
     