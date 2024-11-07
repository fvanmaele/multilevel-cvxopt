#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Jun 15 17:40:00 2024

@author: user
"""

import numpy as np
from sys import stderr

from skimage.data import shepp_logan_phantom
from skimage.transform import resize
from skimage.io import imread

from scipy import optimize, sparse
from scipy.io import mmread
import matplotlib.pyplot as plt

from fcvx import operators, project, bregman, stepsize
from fcvx.paralleltomo import paralleltomo_astra
from fcvx.constrained import ProjectedGradientArmijo


def tomo_problem(image, N, nA):
    P = resize(image, (N, N), anti_aliasing=False)
    A = paralleltomo_astra(N, int(nA*(3/2)), nA)
    print((A.shape, A.nnz / (A.shape[0]*A.shape[1])))
    
    x = P.flatten()
    b = A @ x

    return A, b, x


def tomo_qn_recovery(A, b, x0, eps, tol=1e-10, lmb1=1e-6, lmb2=0):
    P = project.ProjectOrthant(eps)
    bt = P(b)

    KL = bregman.bregman_orthant(A, bt, eps=eps)
    KL_reg = bregman.bregman_orthant_reg(A, bt, eps=eps, lmb1=lmb1, lmb2=lmb2)  # TODO
    
    bounds = optimize.Bounds(lb=eps, ub=np.inf)
    kl_qn = optimize.minimize(KL.obj, x0, method='L-BFGS-B', jac=KL.gradient,
                              tol=tol, bounds=bounds)
    return kl_qn

def recovery_error(x, x_approx):
    return np.linalg.norm(np.subtract(x, x_approx)) / np.linalg.norm(x)


# %%
phantom = shepp_logan_phantom()
vessel = imread('vessel.png', as_gray=True)
#plt.imshow(phantom)
threshold = 1e-8
tol = 1e-10



# %% Level 1
n_fine = 128
nA_fine = 80
#n_fine = 64
#nA_fine = 40
x0_fine = np.ones(n_fine**2)

label = 'phantom'
problem = phantom
A_fine, b_fine, x_fine = tomo_problem(problem, n_fine, nA_fine)


# %%
#kl_qn_fine = tomo_qn_recovery(A_fine, b_fine, x0_fine, threshold, tol)
#kl_qn_fine
#recovery_error(x_fine, kl_qn_fine.x)

# %% Level 2
n_coarse = n_fine // 2
nA_coarse = nA_fine // 2
x0_coarse = np.ones(n_coarse**2)

A_coarse, b_coarse, x_coarse = tomo_problem(problem, n_coarse, nA_coarse)

# %%
kl_qn_coarse = tomo_qn_recovery(A_coarse, b_coarse, x0_coarse, threshold, tol)
kl_qn_coarse
recovery_error(x_coarse, kl_qn_coarse.x)

# %%
# from scipy.io import mmwrite 

# mmwrite(f'A_N{N_fine}_nA{nA_fine}_{label}.mtx', A_fine)
# mmwrite(f'A_N{N_coarse}_nA{nA_coarse}_{label}.mtx', A_coarse)

# mmwrite(f'x_N{N_fine}_{label}.mtx', x_fine.reshape((N_fine, N_fine)))
# mmwrite(f'x_N{N_coarse}_{label}.mtx', x_coarse.reshape((N_coarse, N_coarse)))

# %%
I2D = mmread(f'/Users/fvanmaele/source/mtx/P_{n_fine}_{n_coarse}.mtx')
R2D = mmread(f'/Users/fvanmaele/source/mtx/R_{n_coarse}_{n_fine}.mtx')
# Interpolation2D = operators.LinearInterpolation2D(127, 127)
# I2D = Interpolation2D.I
# R2D = Interpolation2D.adj()
# R2D_grad = 1/4 * R2D

plt.imshow(np.reshape(x_fine, (n_fine, n_fine)), cmap='gray')

# %%
Rxc_fine = R2D @ x_fine
plt.imshow(np.reshape(Rxc_fine, (n_coarse, n_coarse)), cmap='gray')

# %%
plt.imshow(np.reshape(x_coarse, (n_coarse, n_coarse)), cmap='gray')

# %%
#Ixc_coarse = I2D @ x_coarse
#plt.imshow(np.reshape(Ixc_coarse, (N_fine, N_fine)), cmap='gray')

# %%
Proj = project.ProjectOrthant(threshold)

KL_fine   = bregman.bregman_orthant(A_fine, Proj(b_fine), eps=threshold)
KL_coarse = bregman.bregman_orthant(A_coarse, Proj(b_coarse), eps=threshold)


# %% 
from fcvx.condest import condest
import pandas as pd

ATA_coarse = A_coarse.T @ A_coarse
ATA_coarse_quad = R2D @ A_fine.T @ A_fine @ I2D

# %% Condition of geometric model
from contextlib import redirect_stdout

with open(f'condest_ATA_{n_coarse}.txt', 'w') as f:
    with redirect_stdout(f):
        s_max, s_min = condest(ATA_coarse, max_it=2000)

# %% Condition of quadratic model
# TODO: plot result

with open(f'condest_ATA_{n_coarse}_quad.txt', 'w') as f:
    with redirect_stdout(f):
        s_max_quad, s_min_quad = condest(ATA_coarse_quad, max_it=2000)

# %%
# XXX: how to directly compare the starting points?
# smax_quad  = np.empty(100)
# smin_quad  = np.empty(100)
# np.random.seed(21)


# for k in range(0, 100):
#     x1 = np.random.normal(size=n_fine**2)
#     s_max, s_min = condest(ATA_coarse_quad, rhs=x1)

#     smax_quad[k] = s_max
#     smin_quad[k] = s_min

# %%
# print('label', 'quadratic')
# pd.Series(smax_quad / smin_quad).describe()

