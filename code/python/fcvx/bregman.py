
import numpy as np

from scipy import linalg, sparse
from fcvx import regularizer
from fcvx.util import mydiv, mylog

# Least squares problem
class lsq:
    def __init__(self, A, b):
        self.A = A
        self.b = b
        self.m, self.n = np.shape(A)
        self.sparse = sparse.issparse(A)

        if self.sparse:
            self.Q, self.R = None, None

        elif self.m < self.n:     # underdetermined system
            # QR decomposition of A.T
            self.Q, self.R = linalg.qr(self.A.T, mode='economic')
        else:
            # QR decomposition of A
            self.Q, self.R = linalg.qr(self.A, mode='economic')
        
        self.f_count = 0
        self.g_count = 0
        self.h_count = 0
    
    def obj(self, x):
        self.f_count += 1
        res = self.A @ x - self.b

        return 0.5 * np.dot(res, res)
    
    def gradient(self, x):
        self.g_count += 1
        
        return self.A.T @ (self.A @ x - self.b)

    def gradient_l1(self):
        return np.linalg.norm(self.A.T @ self.A, ord=1)
    
    def hess(self, x):
        self.h_count += 1
        return self.A.T @ self.A
    
    def hess_l1(self, x):
        return 1  # eps > 0

    def hess_p(self, x, p):
        self.h_count += 1

        if self.sparse:
            return sparse.linalg.lsqr(self.A, p)

        elif self.m < self.n:
            z = linalg.solve_triangular(self.R, self.Q.T @ p, lower=False)

            return self.Q @ linalg.solve_triangular(self.R.T, z, lower=True)
        else:
            z = linalg.solve_triangular(self.R.T, p, lower=True)

            return linalg.solve_triangular(self.R, z, lower=False)

    def reset(self):
        self.f_count = 0
        self.g_count = 0
        self.h_count = 0


# Regularized least squares (elastic net)
class lsq_reg:
    def __init__(self, A, b, lmb1=1e-3, lmb2=1e-3, theta=0.02):
        self.lsq = lsq(A, b)
        self.sparse = sparse.issparse(A)
        self.lmb1 = lmb1
        self.lmb2 = lmb2
        self.L1 = regularizer.PseudoHuber(theta)
        self.L2 = regularizer.Euclidean()
        self.f_count = 0
        self.g_count = 0
        self.h_count = 0
        
    def obj(self, x):
        self.f_count += 1
        return self.lsq.obj(x) + self.lmb1*self.L1.obj(x) + self.lmb2*self.L2.obj(x)
    
    def gradient(self, x):
        self.g_count += 1
        return self.lsq.gradient(x) + self.lmb1*self.L1.gradient(x) + self.lmb2*self.L2.gradient(x)
    
    def gradient_l1(self):
        L1_lip = self.lmb1*self.L1.gradient_l1()
        L2_lip = self.lmb2*self.L2.gradient_l1()
        
        return self.lsq.gradient_l1() + L1_lip + L2_lip

    def hess(self, x):
        self.h_count += 1
        L1_Hx = self.L1.hess(x, ret_sparse=self.sparse)
        L2_Hx = self.L2.hess(x, ret_sparse=self.sparse)

        return self.lsq.hess(x) + self.lmb1*L1_Hx + self.lmb2*L2_Hx
    
    def hess_l1(self):
        return self.lsq.hess_l1() + self.lmb1*self.L1.hess_l1() + self.lmb2*self.L2.hess_l2()
    
    def hess_p(self, x, p):
        self.h_count += 1
        # TODO: direct factorization since we don't have a QR factorization for the regularized problem
        # (for fixed A' A y = b, we could use the Householder updates described in [Wright])
        Hx = self.hess(x)

        if sparse.issparse(Hx):
            return sparse.linalg.spsolve(Hx, p)
        else:
            return linalg.solve(Hx, p)

    def reset(self):
        self.f_count = 0
        self.g_count = 0
        self.h_count = 0

# Bregman divergence on positive orthant
class bregman_orthant:
    def __init__(self, A, b, eps=0):
        assert eps >= 0
        self.A = A
        self.b = b
        self.m, self.n = np.shape(A)
        self.eps = eps
        self.sparse = sparse.issparse(A)

        # if np.any(b == 0):
        #     raise ValueError("b positive required")

        if self.sparse:
            self.Q, self.R = None, None

        elif self.m < self.n:     # underdetermined system
            # QR decomposition of A.T
            self.Q, self.R = linalg.qr(self.A.T, mode='economic')
        else:
            # QR decomposition of A
            self.Q, self.R = linalg.qr(self.A, mode='economic')
        
        self.f_count = 0
        self.g_count = 0
        self.h_count = 0     
    
    def obj(self, x):
        Ax = self.A @ x
        self.f_count += 1

        # XXX: do element-wise check and mask out elements where 
        # (Ax)_i == 0 (ret b_i),  b_i == 0 (ret np.inf),  Ax_i == b_i (ret 0)
        return np.dot(Ax, mylog(mydiv(Ax, self.b))) - np.dot(np.subtract(Ax, self.b), np.ones(len(self.b)))
    
    def gradient(self, x):
        Ax = self.A @ x  # XXX: redundant computation when evaluating both function and gradient
        self.g_count += 1
        
        return self.A.T @ mylog(mydiv(Ax, self.b))
    
    def gradient_l1(self, norm_ord=None):
        if self.eps == 0:
            raise ValueError("Gradient is not Lipschitz continous on positive orthant")
        
        min_row_sum = np.min(self.A @ (self.eps * np.ones(self.n)))

        if self.sparse:
            return sparse.linalg.norm(self.A, ord=norm_ord)**2 / min_row_sum
        else:
            return np.linalg.norm(self.A, ord=norm_ord)**2 / min_row_sum

    def hess(self, x):
        self.h_count += 1
        Ax = self.A @ x

        # XXX: case where Ax -> 0?
        return self.A.T @ np.diag(np.divide(1, Ax)) @ self.A

    def hess_v(self, x):
        Ax = self.A @ x
        return self.A.T @ np.diag(np.divide(1, Ax)) @ Ax

    def hess_l1(self, x, norm_ord=None):
        if self.eps == 0:
            raise ValueError("Hessian is not Lipschitz continuous on positive orthant")
        
        min_row_sum = np.min(self.A @ (self.eps * np.ones(self.n)))
        
        if norm_ord is np.inf:
            nprod = np.linalg.norm(self.A, ord=norm_ord)**3
        else:
            nprod = np.linalg.norm(self.A, ord=norm_ord)**2 * np.linalg.norm(self.A, ord=np.inf)
        
        return np.divide(nprod, min_row_sum**2)
    
    def hess_p(self, x, p):
        Ax = self.mtx @ x
        self.h_count += 1

        if self.sparse:
            Aop = sparse.linalg.LinearOperator((self.n, self.n), matvec=self.hess_v)
            # TODO: direct factorization since we don't have a sparse equivalent 
            # for the problem A' D A y = b
            #return sparse.linalg.spsolve(self.hess(x), p)
            z, exitCode = sparse.linalg.minres(Aop, p)

            if exitCode == 0:
                return z
            else:
                raise linalg.LinAlgError()

        elif self.m < self.n:
            z = linalg.solve_triangular(self.R, self.Q.T @ p, lower=False)
            
            return self.Q @ linalg.solve_triangular(self.R.T, np.multiply(Ax, z), lower=True)
        else:
            z = self.Q.T @ np.diag(Ax) @ self.Q @ linalg.solve_triangular(self.R.T, p, lower=True)

            return linalg.solve_triangular(self.R, z, lower=False)
    
    def reset(self):
        self.f_count = 0
        self.g_count = 0
        self.h_count = 0


# Bregman divergence on positive orthant with elastic net and optional TV regularizer
class bregman_orthant_reg:
    def __init__(self, A, b, eps=0, lmb1=1e-1, lmb2=0, theta=0.02, TV=None):
        self.m, self.n = A.shape
        self.bregman_orthant = bregman_orthant(A, b, eps=eps)
        if TV == 1:
            self.L1 = regularizer.PseudoHuberTV(theta=theta, n=self.n, d=1)
        elif TV == 2:
            self.L1 = regularizer.PseudoHuberTV(theta=theta, n=int(np.sqrt(self.n)), d=2)
        else:
            self.L1 = regularizer.PseudoHuber(theta=theta)

        self.L2 = regularizer.Euclidean()
        self.sparse = sparse.issparse(A)
        self.lmb1 = lmb1
        self.lmb2 = lmb2
        self.f_count = 0
        self.g_count = 0
        self.h_count = 0
            
    
    def obj(self, x):
        self.f_count += 1
        return self.bregman_orthant.obj(x) + self.lmb1*self.L1.obj(x) + self.lmb2*self.L2.obj(x)
    
    def gradient(self, x):
        self.g_count += 1
        return self.bregman_orthant.gradient(x) + self.lmb1*self.L1.gradient(x) + self.lmb2*self.L2.gradient(x)
    
    def hess(self, x):
        self.h_count += 1
        L1_Hx = self.L1.hess(x, ret_sparse=self.sparse)
        L2_Hx = self.L2.hess(x, ret_sparse=self.sparse)

        return self.bregman_orthant.hess(x) + self.lmb1*L1_Hx + self.lmb2*L2_Hx
    
    def hess_p(self, x, p):
        self.h_count += 1
        # TODO: direct factorization since we don't have a QR factorization for the regularized problem
        if self.sparse:
            return sparse.linalg.spsolve(self.hess(x), p)
        else:
            return np.linalg.solve(self.hess(x), p)

    def reset(self):
        self.f_count = 0
        self.g_count = 0
        self.h_count = 0