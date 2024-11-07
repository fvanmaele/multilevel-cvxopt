#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Jun 13 14:30:58 2024

@author: archie
"""
# %%
import os
import sys
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib import rcParams
from matplotlib.ticker import LinearLocator
from scipy import linalg, special
from contextlib import redirect_stdout

from fcvx.bregman import lsq, lsq_reg
from fcvx.trial import run_unconstrained, run_admm

home = os.environ['HOME']

rcParams['text.usetex'] = True

import json

class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return json.JSONEncoder


# %% Problems with constant Hessian, parametrized by condition number
class problem1:
    def __init__(self, gamma):
        self.gamma = gamma
        self.f_count = 0
        self.g_count = 0
        self.h_count = 0

    def obj(self, x):
        x1, x2 = x
        self.f_count += 1
        return 0.5*(x1**2 + self.gamma*x2**2)
    
    def gradient(self, x):
        x1, x2 = x
        self.g_count += 1
        return np.array([x1, self.gamma*x2])
    
    def hess(self, x):
        x1, x2 = x
        return np.diag([1, self.gamma])

    def hess_p(self, x, y):
        self.h_count += 1
        return np.diag([1, 1/self.gamma]) @ y
    
    def reset(self):
        self.f_count = 0
        self.g_count = 0
        self.h_count = 0


Results_P1 = {}

with open('results_P1.csv', 'w') as f:
    print("label,method,k,f_grad,f,x_forward_p,f_eval,f_grad_eval,f_ihess_eval", file=f)
    
    with redirect_stdout(f):
        for Gamma in [0.01, 1/3, 1, 2, 3, 10, 100]:
            P1 = problem1(Gamma)
            x0 = np.array([Gamma, 1])
        
            Results_P1[f'{Gamma:.2f}'] = run_unconstrained(P1, x0, label=f'P1-{Gamma:.2f}')

# %% Store results for external processing
with open('results_P1.json', 'w') as f:
    json.dump(Results_P1, f, cls=NumpyEncoder)


# %% Problem with varying hess, with increasing condition number removed from the solution
def myexp(x: np.ndarray, min_exp = -700, max_exp = 700):
    return np.exp(np.clip(x, min_exp, max_exp))


class problem2:
    def __init__(self):
        self.f_count = 0
        self.g_count = 0
        self.h_count = 0

    def obj(self, x):
        x1, x2 = x
        self.f_count += 1
        return myexp(x1+3*x2-0.1) + myexp(x1-3*x2-0.1) + myexp(-x1-0.1)
    
    def gradient(self, x):
        x1, x2 = x
        self.g_count += 1
        return np.array([myexp(x1+3*x2-0.1) + myexp(x1-3*x2-0.1) - myexp(-x1-0.1),
                         3*myexp(x1+3*x2-0.1) - 3*myexp(x1-3*x2-0.1)])
    
    def hess(self, x):
        x1, x2 = x
        return np.array([[myexp(x1+3*x2-0.1) + myexp(x1-3*x2-0.1) + myexp(-x1-0.1), 
                          3*myexp(x1+3*x2-0.1) - 3*myexp(x1-3*x2-0.1)],
                         [3*myexp(x1+3*x2-0.1) - 3*myexp(x1-3*x2-0.1),
                          9*myexp(x1+3*x2-0.1) + 9*myexp(x1-3*x2-0.1)]])
    
    def hess_p(self, x, y):
        self.h_count += 1
        return np.linalg.solve(self.hess(x), y)

    def reset(self):
        self.f_count = 0
        self.g_count = 0
        self.h_count = 0


P2 = problem2()
Results_P2 = {}

with open('results_P2.csv', 'w') as f:
    print("label,method,k,f_grad,f,x_forward_p,f_eval,f_grad_eval,f_ihess_eval", file=f)

    with redirect_stdout(f):
        for i, x0 in enumerate([np.array([0, 0]), np.array([0, 1]), np.array([1, 0]), 
                                np.array([1, 1]), np.array([8, 8])]):
            #label = np.array2string(x0)
            label = np.array2string(x0)
            Results_P2[label] = run_unconstrained(P2, x0, label=label)

# %% Store results for external processing
#with open('results_P2.json', 'w') as f:
#    json.dump(Results_P2, f, cls=NumpyEncoder)
xp = np.array([-1/2 * np.log(2), 0])
xp_norm = np.linalg.norm(xp, ord=np.inf)

with open('iterations_P2.csv', 'w') as f:
    print('x0,method,k,xk_fre,fk', file=f)

    for x0_lab in Results_P2.keys():
        for method in Results_P2[x0_lab].keys():

            for k in range(0, len(Results_P2[x0_lab][method]['fk'])):
                xk = Results_P2[x0_lab][method]['xk'][k]
                fk = Results_P2[x0_lab][method]['fk'][k]
                xk_fre = np.linalg.norm(xk - xp, ord=np.inf) / xp_norm
                
                print(f'{x0_lab},{method},{k+1},{xk_fre},{fk}', file=f)
            

# %% Visualization
# import regularizer

# def func2(x1, x2):
#     return np.exp(x1+3*x2-0.1) + np.exp(x1-3*x2-0.1) + np.exp(-x1-0.1)

# v_func = np.vectorize(func2)
# x, y = np.meshgrid(np.linspace(-3, 3, 500),
#                     np.linspace(-3, 3, 500))
# z = v_func(x, y)

# fig, ax = plt.subplots(subplot_kw={"projection": "3d"})
# ax.plot_surface(x, y, z, cmap=cm.coolwarm, linewidth=0, antialiased=False)
# plt.show()

# a1 = np.linspace(-1, 1, 100)
# a2 = [regularizer.PseudoHuber(0.005).obj(ai) for ai in a1]
# plt.plot(a1, a2)

# %% Sparse recovery
seed_v = 42
seed_A = 24
num_trials = 100
sparsity = 10
rng_v = np.random.default_rng(seed_v)
rng_A = np.random.default_rng(seed_A)
m = 100
n = 500

# TODO: experiment with different initial points
x0 = np.zeros(n)
A = rng_A.standard_normal((m, n))

trials_bp = []
trials_bpdn1 = []
trials_bpdn2 = []
trials_bpdn3 = []
trials_admm = []

with open('results_gauss.csv', 'w') as f:
    with redirect_stdout(f):
        print('label,method,k,f_grad_prime,f_prime,x_prime_diff,f_eval,f_grad_eval,f_ihess_eval')

        for n_trial in range(0, num_trials):
            print("Trial", n_trial, file=sys.stderr)
            v = np.arange(0, n)
            rng_v.shuffle(v)
        
            # Generate sparse signal
            x = np.zeros(n)
            #x[v[:sparsity]] = rng_A.standard_normal(sparsity)
            x[v[:sparsity]] = rng_A.uniform(-1, 1, sparsity)    
        
            # Measurement vector
            b = A @ x
            BP = lsq(A, b)
            BPDN1 = lsq_reg(A, b, lmb1=0.1, lmb2=0, theta=0.005)
            BPDN2 = lsq_reg(A, b, lmb1=0.1, lmb2=0, theta=0.02)
            BPDN3 = lsq_reg(A, b, lmb1=0.1, lmb2=0, theta=0.1)
            
            # TODO: comparision against cvxpy (linear solver) or ADMM (pyproximal)
            #       summarize results (mean / stddev + shaded plots?)
            print(" ", "LSQ", file=sys.stderr)
            ret1 = run_unconstrained(BP, x0, f'LSQ-{n_trial:03d}', xp=x)
            trials_bp.append(ret1)

            print(" ", "BPDN1", file=sys.stderr)        
            ret2 = run_unconstrained(BPDN1, x0, f'BPDN1-{n_trial:03d}', xp=x)
            trials_bpdn1.append(ret2)

            print(" ", "BPDN2", file=sys.stderr)
            ret3 = run_unconstrained(BPDN2, x0, f'BPDN2-{n_trial:03d}', xp=x)
            trials_bpdn1.append(ret3)
            
            print(" ", "BPDN3", file=sys.stderr)
            ret4 = run_unconstrained(BPDN3, x0, f'BPDN3-{n_trial:03d}', xp=x)
            trials_bpdn1.append(ret4)
            
            # Comparison to ADMM with l1-norm
            print(" ", "ADMM", file=sys.stderr)
            ret5 = run_admm(A, b, x0, f'ADMM-{n_trial:03d}', xp=x)
            trials_admm.append(ret5)
            

# %%
with open(home + '/lsq.json', 'w') as f:
    json.dump(trials_bp, f, cls=NumpyEncoder)
    
with open(home + '/lsq_reg.json', 'w') as f:
    json.dump(trials_bpdn1, f, cls=NumpyEncoder)

