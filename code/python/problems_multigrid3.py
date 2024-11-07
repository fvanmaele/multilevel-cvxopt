#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@author: user
"""

import numpy as np
from scipy import sparse, ndimage
import pandas as pd
import time

from fcvx.multilevel import mg_opt, nemo, nemo_quadratic
from fcvx.trial import run_unconstrained
from fcvx.util import myexp
from fcvx import operators, unconstrained

       

# %%
def laplace_1d(n):
    return (n+1)**2 * sparse.diags([-np.ones(n-1), 2*np.ones(n), -np.ones(n-1)], [-1, 0, 1])

def laplace_2d(nx, ny):
    Dxx = laplace_1d(nx)
    Dyy = laplace_1d(ny)
    return sparse.kron(Dyy, sparse.eye(nx)) + sparse.kron(sparse.eye(ny), Dxx)

def unit_mesh(nx, ny):
    lx = np.linspace(0, 1, nx)
    ly = np.linspace(0, 1, ny)
    return np.meshgrid(lx, ly)

def nemo_b(x, y):
    return (9*np.pi**2 + myexp((x**2 - x**3)*np.sin(3*np.pi*y)) * (x**2 - x**3) + 6*x - 2) * np.sin(3*np.pi*x)

# %%
class nemo_problem_2d:
    def __init__(self, n):
        self.n = n
        self.A = laplace_2d(n, n)
        self.lmb = 10
        self.h = 1/(n+1)

        xx, yy = unit_mesh(n, n)
        self.b = nemo_b(xx, yy).flatten(order='F')  # stacking of columns
        
        self.f_count = 0
        self.g_count = 0
        self.h_count = 0
            
    def obj(self, x):
        self.f_count += 1
        cx = np.sum(x**2*myexp(x) - myexp(x))
        return 0.5 * np.dot(x, self.A @ x) + self.h*self.lmb*cx - np.dot(self.b, x)
    
    def gradient(self, x):
        self.g_count += 1
        # A is symmetric
        Dcx = myexp(x)*(x**2 + 2*x - 1)
        return 0.5 * (self.A + self.A.T) @ x + self.h*self.lmb*Dcx - self.b
    
    def hess(self, x):
        self.h_count += 1
        # A is symmetric
        D2cx = myexp(x) * (x**2 + 4*x + 1)
        return 0.5 * (self.A + self.A.T) + self.h*self.lmb*sparse.diags(D2cx).tocsr()
    
    def hess_p(self, x, p):
        self.h_count += 1
        Hx = self.hess(x)
        return sparse.linalg.spsolve(Hx, p)
    
    def reset(self):
        self.f_count = 0
        self.g_count = 0
        self.h_count = 0

# %%
n_fine = 256
n_coarse = 128

Prob2D_fine = nemo_problem_2d(n_fine)
Prob2D_coarse = nemo_problem_2d(n_coarse)
np.random.seed(42)
x0 = 5*np.random.normal(size=n_fine**2)
x0[ 0] = 0
x0[-1] = 0

# XXX: boundary conditions for interpolation?
#res_fine['NewtonWolfe']['xk'][-1][0]
#Out[53]: 0.004455361213789062

#res_coarse['NewtonWolfe']['xk'][-1][0]
#Out[54]: 0.0156543718602799

from scipy.io import mmread

I2D = mmread('/Users/fvanmaele/source/mtx/P_256_128.mtx')
R2D = mmread('/Users/fvanmaele/source/mtx/R_128_256.mtx')
# Interpolation2D = operators.LinearInterpolation2D(n_fine-1, n_fine-1)
# I2D = Interpolation2D.I
# R2D = Interpolation2D.adj()

# %%
methods = {'L-BFGS': 1, 'GDWolfe': 1, 'NewtonWolfe': 1, 'PriceWolfe': 1, 'HybridWolfe': 1}
res_fine = run_unconstrained(Prob2D_fine, x0, f'NeMO2D_N{n_fine}', max_k_ord1=1000, max_k_ord2=1000, 
                      methods=methods, xp=None)

res_coarse = run_unconstrained(Prob2D_coarse, R2D @ x0, f'NeMO2D_N{n_coarse}', max_k_ord1=1000, max_k_ord2=1000,
                      methods=methods, xp=None)

# %% 2-level formulation
# class fopt:
#     def __call__(f, x0, g, Hinv, maxiter):
#         pass
class SaveResultsMLS:
    def __init__(self):
        self.xk = []
        self.gk = []
        self.k = 0

    def __call__(self, xk: np.ndarray, gk: np.ndarray):
        self.k += 1
        self.xk.append(xk)
        self.gk.append(gk)

        print(self.k, np.linalg.norm(self.gk[-1], ord=1))

f_opt_fine = lambda f, g, x0, Hinv, maxiter: unconstrained.NewtonWolfe(f, g, x0, Hinv, max_k=maxiter)
f_opt_coarse = lambda f, g, x0, Hinv, maxiter: unconstrained.NewtonWolfe(f, g, x0, Hinv, max_k=maxiter)


# %% Geometric model
# TODO: fix MLS implementation
# MLS_trial = SaveResultsMLS()
# MLS = nemo(f_opt_fine, f_opt_coarse, I2D, R2D)

# start_t = time.process_time_ns() 
# opt = MLS(Prob2D_fine.obj, Prob2D_fine.gradient, Prob2D_coarse.obj, Prob2D_coarse.gradient, x0, 1, 100,
#           Prob2D_fine.hess_p, Prob2D_coarse.hess_p, max_outer=100, norm_ord=1, callback=MLS_trial)

# stop_t = time.process_time_ns()
# elapsed_t = (stop_t - start_t) * 1e-9


# %% Quadratic model
# TODO: fix MLS implementation
# MLS_quad_trial = SaveResultsMLS()
# MLS_quad = nemo_quadratic(f_opt_fine, I2D, R2D, kappa=0.3)

# start_t = time.process_time_ns()
# opt = MLS_quad(Prob2D_fine.obj, Prob2D_fine.gradient, Prob2D_fine.hess, x0, 100, Prob2D_fine.hess_p,
#                max_outer=100, norm_ord=None)

# stop_t = time.process_time_ns()
# elapsed_t = (stop_t - start_t) * 1e-9

# %% MG-OPT


# %% Condition of geometric model
from fcvx.condest import condest

smax_geom  = np.empty(100)
smin_geom  = np.empty(100)
np.random.seed(21)

for k in range(0, 100):
    x1 = 5*np.random.normal(size=n_coarse**2)
    s_max, s_min = condest(Prob2D_coarse.hess(x1))
    
    smax_geom[k] = s_max
    smin_geom[k] = s_min

# %%
pd.Series(smax_geom / smin_geom).describe()


# %% Condition of quadratic model
# XXX: how to directly compare the starting points?
smax_quad  = np.empty(100)
smin_quad  = np.empty(100)
np.random.seed(21)

for k in range(0, 100):
    x1 = 5*np.random.normal(size=n_fine**2)
    s_max, s_min = condest(R2D @ Prob2D_fine.hess(x1) @ I2D)

    smax_quad[k] = s_max
    smin_quad[k] = s_min

# %%
pd.Series(smax_quad / smin_quad).describe()

