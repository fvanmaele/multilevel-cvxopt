#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Jun 15 17:39:17 2024

@author: user
"""

import numpy as np
from fcvx import operators, unconstrained

from scipy import sparse, optimize
from fcvx.multilevel import mg_opt, nemo, nemo_quadratic
from fcvx.trial import run_unconstrained

import matplotlib.pyplot as plt


# %% [Nash, 2.1 An Example]
def mg_test_problem(n):
    h = 1 / (n+1)
    a = np.hstack([0, np.repeat(-1/(h**2), n-2), 0])
    b = np.hstack([1, np.repeat(2 + 2/(h**2), n-1), 1])
    c = np.hstack([0, np.repeat(-1/(h**2), n-2), 0])

    A = sparse.diags([a, b, c], [-1, 0, 1]).tocsr()
    assert A.shape == (n+1, n+1), A.shape

    # Set boundary conditions: x(0) = x(1) = 0
    T = np.linspace(0.0, 1.0, n+1)
    b = [10**6*t*(1-t)*(t-0.5)*(t-0.25)*(0.75-t) for t in T]

    assert len(b) == n+1, len(b)
    assert b[ 0]  == 0, b[ 0]
    assert b[-1]  == 0, b[-1]
    
    return h, A, b


class mg_test_problem_interpolation:
    def __init__(self, n):
        self.n = n
        self.I = operators.linear_interpolation_1d(n)
    
    def norm(self, ord = None):
        return np.linalg.norm(self.I, ord = ord)

    def __matmul__(self, x_coarse):
        x_is_sparse = sparse.issparse(x_coarse)

        if x_coarse.ndim == 1:      # Matrix-vector multiplication
            y = np.zeros(self.n+1)              # y[0] == y[-1] == 0  (fine)
            y[1:-1] = self.I @ x_coarse[1:-1]   # x[0] == x[-1] == 0  (coarse)
            return y
        
        elif x_is_sparse or x_coarse.dim == 2:     # Matrix-matrix multiplication
            y = np.eye(self.n+1)
            y[1:-1, 1:-1] = self.I @ x_coarse[1:-1, 1:-1]
            return y
        else:
            raise ValueError("unsupported dimension")

    def __rmatmul__(self, x_coarse):
        x_is_sparse = sparse.issparse(x_coarse)

        if x_coarse.ndim == 1:      # Matrix-vector multiplication
            y = np.zeros(self.n+1)              # y[0] == y[-1] == 0  (fine)
            y[1:-1] = x_coarse[1:-1] @ self.I   # x[0] == x[-1] == 0  (coarse)
            return y
        
        elif x_is_sparse or x_coarse.dim == 2:     # Matrix-matrix multiplication
            y = np.eye(self.n+1)
            y[1:-1, 1:-1] = x_coarse[1:-1, 1:-1] @ self.I
            return y
        else:
            raise ValueError("unsupported dimension")


class mg_test_problem_restriction:
    def __init__(self, n):
        self.n = n
        self.R = operators.LinearInterpolation1D(n).adj()

    def norm(self, ord = None):
        return np.linalg.norm(self.R, ord = ord)
    
    def __matmul__(self, x_fine):
        x_is_sparse = sparse.issparse(x_fine)

        if x_fine.ndim == 1:                    # Matrix-vector multiplication
            y = np.zeros(self.n//2 + 1)         # y[0] == y[-1] == 0  (coarse)
            y[1:-1] = self.R @ x_fine[1:-1]     # x[0] == x[-1] == 0  (fine)
            return y
        
        elif x_is_sparse or x_fine.dim == 2:    # Matrix-matrix multiplication
            y = np.eye(self.n//2 + 1)
            y[1:-1, 1:-1] = self.R @ x_fine[1:-1, 1:-1]
            return y
        else:
            raise ValueError("unsupported dimension")
    
    def __rmatmul__(self, x_fine):
        x_is_sparse = sparse.issparse(x_fine)

        if x_fine.ndim == 1:                    # Matrix-vector multiplication
            y = np.zeros(self.n//2 + 1)         # y[0] == y[-1] == 0  (coarse)
            y[1:-1] = x_fine[1:-1] @ self.R     # x[0] == x[-1] == 0  (fine)
            return y
        
        elif x_is_sparse or x_fine.dim == 2:    # Matrix-matrix multiplication
            y = np.eye(self.n//2 + 1)
            y[1:-1, 1:-1] = x_fine[1:-1, 1:-1] @ self.R
            return y
        else:
            raise ValueError("unsupported dimension")


# %% Test problem on fine grid
n_fine  = 1024
x0_fine = np.zeros(n_fine+1)
h_fine, A_fine, b_fine = mg_test_problem(n_fine)

# Test problem on coarse grid
n_coarse  = 512
x0_coarse = np.zeros(n_coarse+1)
h_coarse, A_coarse, b_coarse = mg_test_problem(n_coarse)


# %% Direct solution
x_fine_direct = sparse.linalg.spsolve(A_fine.tocsr(), b_fine)
np.linalg.norm(A_fine @ x_fine_direct - b_fine) / np.linalg.norm(b_fine)

# %% Iterative solution on single level
#opt = optimize.minimize(f_fine, x0_fine, jac=f_grad_fine, method='L-BFGS-B', options={ 'ftol': 1e-14 })
#print(opt)
#x_fine_opt = opt.x.copy()


class mg_problem:
    def __init__(self, A, b):
        self.A = A      # symmetric
        self.b = b
        self.f_count = 0
        self.g_count = 0
        self.h_count = 0
        
    def obj(self, x):
        self.f_count += 1
        return 0.5 * np.dot(x, self.A @ x) - np.dot(x, self.b)
    
    def gradient(self, x):
        self.g_count += 1
        return self.A @ x - self.b
    
    def hess(self, x):
        return self.A
    
    def hess_p(self, x, p):
        self.h_count += 1
        return sparse.linalg.spsolve(self.A.tocsr(), p)

    def reset(self):
        self.f_count = 0
        self.g_count = 0
        self.h_count = 0

P_fine = mg_problem(A_fine, b_fine)
P_coarse = mg_problem(A_coarse, b_coarse)

ret_fine = run_unconstrained(P_fine, x0_fine, 'fine')
ret_coarse = run_unconstrained(P_coarse, x0_coarse, 'coarse')

# %% Plot
plt.yscale("log")
plt.ylabel(r'$\|x^* - x\|$')
plt.xlabel(r'$k$')
plt.title(r'$x_0 = 0$')

x_fine_direct_norm = np.linalg.norm(x_fine_direct, ord=np.inf)
plt.plot(np.linalg.norm(x_fine_direct - ret_fine['BFGS']['xk'], ord=np.inf, axis=1) / x_fine_direct_norm, color='b',label='BFGS')
plt.plot(np.linalg.norm(x_fine_direct - ret_fine['L-BFGS']['xk'], ord=np.inf, axis=1) / x_fine_direct_norm, color='c',label='L-BFGS')
plt.plot(np.linalg.norm(x_fine_direct - ret_fine['GDWolfe']['xk'], ord=np.inf, axis=1) / x_fine_direct_norm, color='g',label='GD')
plt.plot(np.linalg.norm(x_fine_direct - ret_fine['HybridWolfe']['xk'], ord=np.inf, axis=1) / x_fine_direct_norm, color='r',label='Hybrid1')
plt.plot(np.linalg.norm(x_fine_direct - ret_fine['NewtonWolfe']['xk'], ord=np.inf, axis=1) / x_fine_direct_norm, color='m',label='Newton')
plt.plot(np.linalg.norm(x_fine_direct - ret_fine['PriceWolfe']['xk'], ord=np.inf, axis=1) / x_fine_direct_norm, color='k',label='Price')

plt.legend()
#plt.show()
plt.savefig('mg_fine_x0_N1024.png', bbox_inches='tight', dpi=300)


# %% Multilevel solution
I = mg_test_problem_interpolation(n_fine)
R = mg_test_problem_restriction(n_fine)
N0, N1 = 10, 10
solutions_mg = []

class fopt:
    def __call__(f, x0, g, Hinv, maxiter):
        unconstrained.L_BFGS(f, g, x0, max_k=maxiter, tol=1e-14)
    
# x_fine_mg, _ = mg_opt(P_fine.obj, P_fine.gradient, P_coarse.obj, P_coarse.gradient, x0_fine, 
#                       I, R, N0, N1, max_outer = 100, method = 'L-BFGS-B', 
#                       solutions = solutions_mg, tol_inner = 1e-14)

# %%

Linear1D = operators.LinearInterpolation1D(n_fine)
I = Linear1D.I
R = Linear1D.adj()

f_opt_fine = lambda f, g, x0, Hinv, maxiter: unconstrained.NewtonWolfe(f, g, x0, Hinv, max_k=maxiter)
MLS_quad = nemo_quadratic(f_opt_fine, I, R)

opt = MLS_quad(P_fine.obj, P_fine.gradient, P_fine.hess, x0_fine, 1, P_fine.hess_p,
               max_outer=100, norm_ord=None)


# %%
plt.yscale("log")
plt.ylabel(r'$\|x^* - x\|$')
plt.xlabel(r'$k$')
plt.title(r'$x_0 = 0$')
plt.plot(np.linalg.norm(x_fine_direct - solutions_mg, ord=np.inf, axis=1), color='b', label='MG-LBFGS')

plt.legend()
plt.savefig('mg_lbfgs_N1024.png', bbox_inches='tight', dpi=300)