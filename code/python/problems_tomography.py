#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Jun 17 13:50:51 2024

@author: user
"""


import numpy as np
from sys import stderr
import json
from contextlib import redirect_stdout
from scipy import sparse, optimize

from skimage.data import shepp_logan_phantom
from skimage.transform import resize
from skimage.io import imread

import matplotlib.pyplot as plt

from fcvx.paralleltomo import paralleltomo_astra
from fcvx import project, bregman
from fcvx import constrained

def tomo_problem(phantom, N, nA):
    P = resize(phantom, (N, N), anti_aliasing=False)
    A = paralleltomo_astra(N, int(nA*(3/2)), nA)
    print((A.shape, A.nnz / (A.shape[0]*A.shape[1])))
    
    x = P.flatten()
    b = A @ x

    return A, b, x

def recovery_error(x, x_approx):
    return np.linalg.norm(np.subtract(x, x_approx)) / np.linalg.norm(x)


# TODO: recovery error in every step
class SaveResultsSP:
    def __init__(self):
        self.xk = []
        self.fk = []

    # XXX: np.copy() not run for minimize.method='L-BFGS-B'?
    def __call__(self, intermediate_result):
        self.xk.append(np.copy(intermediate_result.x))
        self.fk.append(intermediate_result.fun)

class SaveResults:
    def __init__(self):
        self.xk = []
        self.fk = []
    
    def __call__(self, xk: np.ndarray, fk: np.ndarray):
        self.xk.append(xk)
        self.fk.append(fk)


# %%
phantom = shepp_logan_phantom()
#plt.imshow(phantom)
vessel = imread('vessel.png', as_gray=True)
#plt.imshow(vessel)

# %%
threshold = 1e-8
N = 32
nA = 20
x0 = threshold*np.ones(N**2)
P = project.ProjectOrthant(eps=threshold)

A_vs, b_vs, x_vs = tomo_problem(vessel, N, nA)
tau_vs = 1/sparse.linalg.norm(A_vs, ord=1)

A_ph, b_ph, x_ph = tomo_problem(phantom, N, nA)
tau_ph = 1/sparse.linalg.norm(A_ph, ord=1)


# %% XXX: solver parameters are not forwarded to run_orthant() for some reason
def tomo_trial(KL, x0, xp, max_k, P, tau):
    KL.reset()
    cb1  = SaveResultsSP()
    opt1 = constrained.L_BFGS_B(KL.obj, KL.gradient, x0, lb=threshold, max_k=2000, tol=1e-14, callback=cb1)
    
    print(opt1)
    print(" ", recovery_error(xp, opt1[0]))
    print(" ", KL.f_count)
    
    KL.reset()
    cb2  = SaveResults()
    opt2 = constrained.ProjectedGradientArmijo(KL.obj, KL.gradient, x0, P, callback=cb2)
    
    print(opt2)
    print(" ", recovery_error(xp, opt2[0]))
    print(" ", KL.f_count)
        
    KL.reset()
    cb3  = SaveResults()
    opt3 = constrained.SMART(KL.obj, KL.gradient, x0, tau, callback=cb3)
    
    print(opt3)
    print(" ", recovery_error(xp, opt3[0]))
    print(" ", KL.f_count)

    KL.reset()
    cb4  = SaveResults()
    opt4 = constrained.ProjectedGradientFixedStep(KL.obj, KL.gradient, x0, P, 0.005, callback=cb4)
    
    print(opt4)
    print(" ", recovery_error(xp, opt4[0]))
    print(" ", KL.f_count)

    return cb1, cb2, cb3, cb4


# %%
KL_vs = bregman.bregman_orthant(A_vs, P(b_vs), eps=threshold)  # vessel
#KL_vs_tv1 = bregman.bregman_orthant_reg(A_vs, P(b_vs), lmb1=1e-2, TV=1)
#KL_vs_tv2 = bregman.bregman_orthant_reg(A_vs, P(b_vs), lmb1=1e-2, TV=2, theta=0.02)


# TODO: Huber-TV regularizer
KL_ph = bregman.bregman_orthant(A_ph, P(b_ph), eps=threshold)  # phantom
#KL_ph_tv1 = bregman.bregman_orthant_reg(A_ph, P(b_ph), lmb1=1e-2, TV=1)
#KL_ph_tv2 = bregman.bregman_orthant_reg(A_ph, P(b_ph), lmb1=1e-2, TV=2, theta=0.02)

vessel1, vessel2, vessel3, vessel4 = tomo_trial(KL_vs, x0, x_vs, 2000, P, tau_vs)
#vessel1_tv1, vessel2_tv1, vessel3_tv1, vessel4_tv1 = tomo_trial(KL_vs_tv1, x0, x_vs, 2000, P, tau_vs)
#vessel1_tv2, vessel2_tv2, vessel3_tv2, vessel4_tv2 = tomo_trial(KL_vs_tv2, x0, x_vs, 2000, P, tau_vs)

phantom1, phantom2, phantom3, phantom4 = tomo_trial(KL_ph, x0, x_ph, 2000, P, tau_ph)
#phantom1_tv1, phantom2_tv1, phantom3_tv1, phantom4_tv1 = tomo_trial(KL_ph_tv1, x0, x_ph, 2000, P, tau_ph)
#phantom1_tv2, phantom2_tv2, phantom3_tv2, phantom4_tv2 = tomo_trial(KL_ph_tv2, x0, x_ph, 2000, P, tau_ph)


 # %% Plot results (vessel)
plt.yscale("log")
plt.ylabel(r'$\|x^* - x\|$')
plt.xlabel(r'$k$')
plt.title(r'Vessel (N = 32), $x_0 = 1$')

x_vs_norm = np.linalg.norm(x_vs, ord=np.inf)
plt.plot(np.linalg.norm(x_vs - vessel1.xk, ord=np.inf, axis=1) / x_vs_norm, color='b', label='L-BFGS-B')
plt.plot(np.linalg.norm(x_vs - vessel2.xk, ord=np.inf, axis=1) / x_vs_norm, color='r', label='PGDArmijo')
plt.plot(np.linalg.norm(x_vs - vessel3.xk, ord=np.inf, axis=1) / x_vs_norm, color='g', label='SMART')
plt.plot(np.linalg.norm(x_vs - vessel4.xk, ord=np.inf, axis=1) / x_vs_norm, color='c', label='PGD')

plt.legend()
plt.plot()
#plt.savefig('vessel_N32_nA20.png', bbox_inches='tight', dpi=300)


# %% Plot results (phantom)
plt.yscale("log")
plt.ylabel(r'$\|x^* - x\|$')
plt.xlabel(r'$k$')
plt.title(r'Phantom (N = 32), $x_0 = 1$')

x_ph_norm = np.linalg.norm(x_ph, ord=np.inf)
plt.plot(np.linalg.norm(x_ph - phantom1.xk, ord=np.inf, axis=1) / x_ph_norm, color='b', label='L-BFGS-B')
plt.plot(np.linalg.norm(x_ph - phantom2.xk, ord=np.inf, axis=1) / x_ph_norm, color='r', label='PGDArmijo')
plt.plot(np.linalg.norm(x_ph - phantom3.xk, ord=np.inf, axis=1) / x_ph_norm, color='g', label='SMART')
plt.plot(np.linalg.norm(x_ph - phantom4.xk, ord=np.inf, axis=1) / x_ph_norm, color='c', label='PGD')

plt.legend()
plt.plot()
#plt.savefig('phantom_N32_nA20.png', bbox_inches='tight', dpi=300)
