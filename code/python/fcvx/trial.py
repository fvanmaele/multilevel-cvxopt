#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Jun 16 15:31:31 2024

@author: user
"""

import numpy as np

from fcvx import project, unconstrained, constrained

from scipy.optimize import OptimizeResult
import warnings
import time

# from jax.config import config
# config.update("jax_enable_x64", True)

import scipy
from packaging.version import Version

if Version(scipy.__version__) >= Version('1.13.0'):
    scipy.linalg.tri = np.tri
    scipy.linalg.tril = np.tril
    scipy.linalg.triu = np.triu


#from scico import functional, linop, loss
#from scico.optimize.admm import ADMM, MatrixSubproblemSolver
from typing import Optional

class SaveResults:
    def __init__(self):
        self.xk = []
        self.fk = []
    
    def __call__(self, xk: np.ndarray, fk: Optional[np.ndarray] = None):
        self.xk.append(xk)
        if fk is not None:
            self.fk.append(fk)


class SaveResultsScipy:
    def __init__(self):
        self.xk = []
        self.fk = []

    # XXX: np.copy() not run for minimize.method='L-BFGS-B'
    def __call__(self, intermediate_result):
        self.xk.append(np.copy(intermediate_result.x))
        self.fk.append(intermediate_result.fun)


# %%
def run_trial(P, x0: np.ndarray, label: str, fopt_label: str, fopt, *args, 
              is_scipy=False, opt_cond=None, xp=None, **kwargs):
    # Save solutions and function values in each iteration
    callback = SaveResultsScipy() if is_scipy else SaveResults()

    # Reset number of function calls
    P.reset()
    
    # Run optimization method
    elapsed_t = None
    try:
        start_t   = time.process_time_ns() 
        x_opt, f_opt, iter_opt = fopt(P.obj, P.gradient, x0, *args, callback=callback, **kwargs)
        
        stop_t    = time.process_time_ns()
        elapsed_t = (stop_t - start_t) * 1e-9

    except RuntimeError:
        warnings.warn("failed to run algorithm {fopt_label}")
        return {'xk': None, 'fk': None}

    x_opt_diff = None

    # Forward relative error, if exact solution is known    
    if xp is not None:
        x_opt_diff = np.linalg.norm(x_opt - xp, ord=np.inf) / np.linalg.norm(xp, ord=np.inf)
        
    # Print optimality condition (unconstrained by default)
    if opt_cond is None:
        g_opt = np.linalg.norm(P.gradient(x_opt), ord=np.inf)
    else:
        g_opt = opt_cond(P, x_opt)

    # Print last result to standard output
    print('{},{},{},{},{},{},{},{},{},{}'.format(
        label, fopt_label, iter_opt, g_opt, f_opt, x_opt_diff, P.f_count, P.g_count, P.h_count, elapsed_t))
    
    # Return results
    return {'xk': callback.xk, 'fk': callback.fk}


# %%
# TODO: empirical rate of convergence
#       compare to fixed step size for Lipschitz gradient functions with known constants
#       dictionary of solver options
#       select which methods should be run
def run_unconstrained(P, x0, label, max_k_ord1=1000, max_k_ord2=200, xp=None, tau=None, methods=None):
    # FIXME: labels for each method
    Results = {}

    # (L-)BFGS with Wolfe line search
    if methods is None or 'BFGS' in methods:
        Results['BFGS'] = run_trial(P, x0, label, 'BFGS', unconstrained.BFGS, 
                                    is_scipy=True, xp=xp, max_k=max_k_ord2)
    
    if methods is None or 'L-BFGS' in methods:
        Results['L-BFGS'] = run_trial(P, x0, label, 'L-BFGS', unconstrained.LBFGS,
                                      is_scipy=False, xp=xp, max_k=max_k_ord2)


    # Gradient descent with inexact line search
    if methods is None or 'GDArmijo' in methods:
        Results['GDArmijo'] = run_trial(P, x0, label, 'GDArmijo', unconstrained.GradientDescentArmijo,
                                        is_scipy=False, xp=xp, max_k=max_k_ord1)

    if methods is None or 'GDWolfe' in methods:
        Results['GDWolfe'] = run_trial(P, x0, label, 'GDWolfe', unconstrained.GradientDescentWolfe,
                                       is_scipy=False, xp=xp, max_k=max_k_ord1)

    # Gradient descent with fixed step size
    if (methods is None or 'GDFixed' in methods) and tau is not None:
        Results['GDFixed'] = run_trial(P, x0, label, 'GDFixed', unconstrained.GradientDescentFixedStep,
                                       is_scipy=False, xp=xp, max_k=max_k_ord1, h=tau)


    # Non-linear conjugate gradients with Wolfe line search
    if methods is None or 'PR' in methods:
        Results['PR'] = run_trial(P, x0, label, 'PR', unconstrained.PolakRibiere,
                                  is_scipy=True, xp=xp, max_k=max_k_ord1)

        
    # Newton method with inexact line search
    if methods is None or 'NewtonArmijo' in methods:
        try:
            Results['NewtonArmijo'] = run_trial(P, x0, label, 'NewtonArmijo', unconstrained.NewtonArmijo,
                                                P.hess_p, is_scipy=False, xp=xp, max_k=max_k_ord2)
        except np.linalg.LinAlgError:
            warnings.warn(f'Failed to solve Hessian ({label})')

    if methods is None or 'NewtonWolfe' in methods:
        try:
            Results['NewtonWolfe'] = run_trial(P, x0, label, 'NewtonWolfe', unconstrained.NewtonWolfe,
                                               P.hess_p, is_scipy=False, xp=xp, max_k=max_k_ord2)
        except np.linalg.LinAlgError:
            warnings.warn(f'Failed to solve Hessian ({label})')

        
    # Goldstein-Price method with bounded descent angle
    if methods is None or 'PriceArmijo' in methods:
        Results['PriceArmijo'] = run_trial(P, x0, label, 'PriceArmijo', unconstrained.GoldsteinPriceArmijo,
                                            P.hess_p, is_scipy=False, xp=xp, max_k=max_k_ord2, theta=1e-12)

    if methods is None or 'PriceWolfe' in methods:
        Results['PriceWolfe'] = run_trial(P, x0, label, 'PriceWolfe', unconstrained.GoldsteinPriceWolfe,
                                          P.hess_p, is_scipy=False, xp=xp, max_k=max_k_ord2, theta=1e-12)    


    # Hybrid method with Newton and gradient descent steps
    if methods is None or 'HybridArmijo' in methods:
        try:
            Results['HybridArmijo'] = run_trial(P, x0, label, 'HybridArmijo', unconstrained.HybridNewtonArmijo,
                                                P.hess_p, is_scipy=False, xp=xp, max_k=max_k_ord2, gd_steps=20)
        except np.linalg.LinAlgError:
            warnings.warn(f'Failed to solve Hessian ({label})')

    if methods is None or 'HybridWolfe' in methods:
        try:
            Results['HybridWolfe'] = run_trial(P, x0, label, 'HybridWolfe', unconstrained.HybridNewtonWolfe,
                                               P.hess_p, is_scipy=False, xp=xp, max_k=max_k_ord2, gd_steps=20)
        except np.linalg.LinAlgError:
            warnings.warn(f'Failed to solve Hessian ({label})')

    return Results
    

# %%
def run_orthant(P, x0, label, eps=0, max_k_ord1=1000, max_k_ord2=200, xp=None, run_newton=True, tau=None):
    Results = {}
    #print('label,method,k,f_proj_grad_prime,f_prime,x_prime_diff,f_eval,f_grad_eval,f_ihess_eval')
    to_orthant = project.ProjectOrthant(eps=eps)
    # XXX: retrieve this from TerminationStrategy
    opt_cond = lambda P, x: np.linalg.norm(x - to_orthant(x - P.gradient(x)), ord=np.inf)

    # Projected gradient with Armijo along the projection arc
    Results['PGD'] = run_trial(P, x0, label, 'PGD', constrained.ProjectedGradientArmijo, to_orthant,
                              is_scipy=False, opt_cond=opt_cond, xp=xp, max_k=max_k_ord1)
    
    # Projected gradient with fixed step size
    if tau is not None:
        Results['PGDFixed'] = run_trial(P, x0, label, 'PGDFixed', constrained.ProjectedGradientFixedStep, 
                                        to_orthant, tau, is_scipy=False, opt_cond=opt_cond, xp=xp, max_k=max_k_ord1)

    # Active-set Newton with modified line search
    # XXX: pass on threshold for active set indices
    if run_newton:
        try:
            Results['NewtonAS'] = run_trial(P, x0, label, 'NewtonBox', constrained.NewtonPositiveOrthant, P.hess,
                                            is_scipy=False, opt_cond=opt_cond, xp=xp, max_k=max_k_ord2, lb=eps)
        except np.linalg.LinAlgError:
            warnings.warn(f'Failed to solve Hessian ({label})')
        
    # L-BFGS-B with Wolfe line search
    # XXX: broken, arguments passed (like tolerance) are ignored for some reason
    Results['L-BFGS-B'] = run_trial(P, x0, label, 'L-BFGS-B', constrained.L_BFGS_B,
                                    is_scipy=True, opt_cond=opt_cond, xp=xp, max_k=max_k_ord2, lb=eps)
    # XXX: workaround for L_BFGS callback not providing function values at every iteration
    #Results['L-BFGS-B']['fk'] = [P.obj(x) for x in Results['L-BFGS-B']['xk']]

    return Results


# %% Problem-specific methods
def run_admm(A: np.ndarray, b: np.ndarray, x0: np.ndarray, label: str, 
             l1_reg = True, non_neg = False, lmb=0.1, maxiter=100, xp=None):
    m, n = A.shape
    Aop = linop.MatrixOperator(A)
    f = loss.SquaredL2Loss(y=b, A=Aop)
    g_list, C_list, rho_list = [], [], []
    
    if l1_reg:
        g_list.append(lmb * functional.L1Norm())
        C_list.append(linop.Identity((n)))
        rho_list.append(1.0)

    if non_neg:
        g_list.append(functional.NonNegativeIndicator())
        C_list.append(linop.Identity((n)))
        rho_list.append(1.0)

    solver = ADMM(
        f=f,
        g_list=g_list,
        C_list=C_list,
        rho_list=rho_list,
        x0=x0,
        maxiter=maxiter,
        subproblem_solver=MatrixSubproblemSolver(),
        itstat_options={"display": False, "period": 10},
    )
    start_t = time.process_time_ns()
    # XXX: number of function evaluations
    x_admm = solver.solve()
    
    stop_t = time.process_time_ns()
    elapsed_t = (stop_t - start_t) * 1e-9
    res_admm = A@x_admm - b
    f_admm = np.dot(res_admm, res_admm) + lmb*np.linalg.norm(x_admm, ord=1)

    x_opt_diff = None
    if xp is not None:
        x_opt_diff = np.linalg.norm(x_admm - xp, ord=np.inf) / np.linalg.norm(xp, ord=np.inf)

    print('{},{},{},{},{},{},{},{},{},{}'.format(
        label, 'ADMM', maxiter, None, f_admm, x_opt_diff, None, None, None, elapsed_t))
    
    return {'xk': x_admm, 'fk': f_admm}


def run_smart(P, x0: np.ndarray, tau, label: str, max_k=100, xp=None):
    res_smart = SaveResults()

    start_t = time.process_time_ns()
    x_smart, f_smart, iter_smart = constrained.SMART(P.obj, P.gradient, x0, tau, callback=res_smart)
    
    stop_t = time.process_time_ns()
    elapsed_t = (stop_t - start_t) * 1e-9

    to_orthant = project.ProjectOrthant(eps=0)
    g_smart = np.linalg.norm(x_smart - to_orthant(x_smart - P.gradient(x_smart)), ord=np.inf)

    x_opt_diff = None
    if xp is not None:
        x_opt_diff = np.linalg.norm(x_smart - xp, ord=np.inf) / np.linalg.norm(xp, ord=np.inf)

    print('{},{},{},{},{},{},{},{},{},{}'.format(
        label, 'SMART', max_k, g_smart, f_smart, x_opt_diff, P.f_count, P.g_count, None, elapsed_t))
    P.reset()

    return {'xk': res_smart.xk, 'fk': res_smart.fk}