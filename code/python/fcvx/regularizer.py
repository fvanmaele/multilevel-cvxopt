import numpy as np
from scipy import special, sparse


# TODO: compare to scipy methods, add other (smooth) regularizers
#       sparse instantiations 


class PseudoHuber:
    def __init__(self, theta):
        self.theta = theta
    
    def obj(self, y):
        return np.sum(np.sqrt(self.theta**2 + y**2) - self.theta)
    
    def gradient(self, y):
        return np.multiply(y, np.divide(1, np.sqrt(self.theta**2 + y**2)))
    
    def gradient_l1(self, y):
        return 1/self.theta
    
    def hess(self, y, ret_sparse=False):
        D = np.divide(self.theta**2, np.sqrt(np.power(self.theta**2 + y**2, 3)))
        
        if ret_sparse:
            return sparse.diags(D)
        else:
            return np.diag(D)

    def hess_p(self, y, b):
        # hessian is diagonal
        D = np.divide(self.theta**2, np.sqrt(np.power(self.theta**2 + y**2, 3)))

        # return inverse
        return np.divide(b, D)

    def hess_l1(self):
        return 1/(self.theta**2)


# Discretization of gradient through forward differences (h = 1)
def forward_differences(n):
    assert n >= 1, "n must be positive"
    diag1 = np.concatenate((-np.ones(n-1), [0]))
    diag2 = np.ones(n-1) 
    return sparse.diags([diag1, diag2], [0, 1]).tocsr()[:-1, :]


# Discretization of 2D gradient through forward differences
def forward_differences_2d(m, n):
    Gm = forward_differences(m)
    Gn = forward_differences(n)
    Im = sparse.eye(m)
    In = sparse.eye(n)
    return sparse.vstack((sparse.kron(Gn, Im), sparse.kron(In, Gm))).tocsr()


class PseudoHuberTV:
    def __init__(self, theta, n, d=1):
        self.theta = theta
        self.d = d
        self.Huber = PseudoHuber(theta)
        if d == 1:
            self.G = forward_differences(n)
        elif d == 2:
            self.G = forward_differences_2d(n, n)
        else:
            self.G = None

    def obj(self, y):
        return self.Huber.obj(self.G @ y)
    
    def gradient(self, y):
        return self.G.T @ self.Huber.gradient(self.G @ y)
    
    def gradient_l1(self, y):
        return sparse.linalg.norm(self.G.T @ self.G, ord=1) * self.Huber.gradient_l1() 
    
    def hess(self, y):
        return self.G.T @ self.Huber.hess(self.G @ y) @ self.G
        
    def hess_p(self, y, b):
        raise NotImplementedError()  # XXX: solve a banded linear system (instead of a diagonal one)
        
    def hess_l1(self):
        raise NotImplementedError()


class Euclidean:
    def obj(self, y):
        return np.dot(y, y)
    
    def gradient(self, y):
        return y
    
    def gradient_l1(self):
        return 1
    
    def hess(self, y, ret_sparse=False):
        if ret_sparse:
            return sparse.identity(len(y))
        else:
            return np.eye(len(y))
    
    def hess_p(self, y, b):
        # hessian is identity
        return b
    
    def hess_l1(self):
        return 1
    

# TODO (not smooth differentiable)
class Huber:
    def obj(self, theta):
        pass
    
    def __call__(self, y):
        pass
    
    def gradient(self, y):
        pass
    
    def hess(self, y):
        pass