#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Jun 15 17:38:53 2024

@author: user
"""

import numpy as np
import json

from contextlib import redirect_stdout
from sys import stderr

from fcvx import bregman, project
from fcvx.trial import run_orthant, run_smart, run_admm


# %%
seed_v = 42
seed_A = 24
num_trials = 100
sparsity = 10
rng_v = np.random.default_rng(seed_v)
rng_A = np.random.default_rng(seed_A)
m = 100
n = 500

# TODO: experiment with different initial points
eps = 1e-8
x0 = eps * np.ones(n)
A = np.abs(rng_A.standard_normal((m, n))) # Half-Gaussian distribution
P = project.ProjectOrthant(eps=eps)
A_norm1 = np.linalg.norm(A, ord=1)

# %%
lmb = 0.1
theta = 0.02

with open('results_halfgauss.csv', 'w') as f:
    with redirect_stdout(f):
        print('label,method,k,f_proj_grad_prime,f_prime,x_prime_diff,f_eval,f_grad_eval,f_ihess_eval,process_time')
        
        for n_trial in range(0, num_trials):
            print(n_trial, file=stderr)
            v = np.arange(0, n)
            rng_v.shuffle(v)
        
            # Generate sparse signal
            x = np.zeros(n)
            x[v[:sparsity]] = rng_A.uniform(0.5, 1.5, sparsity)
        
            # Measurement vector (thresholded when used with KL)
            b = A @ x
            NNLS = bregman.lsq(A, b)
            NNLS_reg = bregman.lsq_reg(A, b, lmb1=lmb, lmb2=0, theta=theta)
            
            run_orthant(NNLS, x0, f'NNLS-{n_trial:03d}', xp=x)
            run_orthant(NNLS_reg, x0, f'NNLS_reg-{n_trial:03d}', xp=x)
            
            # ADMM
            run_admm(A, b, x0, f'NNLS-{n_trial:03d}', non_neg=True, l1_reg=False, xp=x)
            run_admm(A, b, x0, f'NNLS_reg-{n_trial:03d}', non_neg=True, l1_reg=True, xp=x)
    
            KLO = bregman.bregman_orthant(A, b)
            KLO_reg = bregman.bregman_orthant_reg(A, b, lmb1=lmb, lmb2=0, theta=theta)
        
            run_orthant(KLO, x0, f'KLO-{n_trial:03d}', xp=x)
            run_orthant(KLO_reg, x0, f'KLO_reg-{n_trial:03d}', xp=x)
        
            # SMART
            run_smart(KLO, x0, 1/A_norm1, f'KLO-{n_trial:03d}', xp=x)
            run_smart(KLO_reg, x0, 1/A_norm1, f'KLO_reg-{n_trial:03d}', xp=x)
            
