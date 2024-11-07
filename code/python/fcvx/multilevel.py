#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@author: user
"""


from scipy import sparse
from sys import stderr

import numpy as np
from fcvx import stepsize


class fopt:
    def __call__(f, g, x0, Hinv, maxiter):
        pass

def is_vector(*args: np.ndarray):
    for v in args:
        assert v.ndim == 1


# %% XXX: recursive algorithm, currently only implemented for two levels, fix objectives and criticality measure
class mg_opt:
    def __init__(self, f_opt_fine, f_opt_coarse, interpolation_op, restriction_op):
        self.f_opt_fine = f_opt_fine
        self.f_opt_coarse = f_opt_coarse
        self.I = interpolation_op
        self.R = restriction_op
        self.StepSize = stepsize.ArmijoLineSearch()
        #self.Termination = termination

    def __call__(self, f_fine, f_grad_fine, f_coarse, f_grad_coarse, x0_fine: np.ndarray, 
                 k_max_fine: int, k_max_coarse: int, 
                 f_hess_inv_fine = None, f_hess_inv_coarse = None,
                 max_outer = 100, full_multigrid = False, callback = None):
        # Initial guess
        x1 = None
        g1 = None

        # Perform initial computations on coarse grid [Nash, p.16]
        if full_multigrid:
            x1_coarse = self.R @ x0_fine
    
            opt = self.f_opt_coarse(f_coarse, f_grad_coarse, x1_coarse, k_max_coarse)
            x1  = self.I @ opt[0]
        else:
            x1 = x0_fine.copy()
    
        # Outer loop
        for k in range(0, max_outer):
            # 1. Apply N0 iterations of optimization algorithm to fine grid
            # xk, fk, k
            opt = self.f_opt_fine(f_fine, f_grad_fine, x1, f_hess_inv_fine, k_max_fine)
            x1  = opt[0].copy()
    
            # 2. Formulate minimization problem for coarse grid
            x1_coarse = self.R @ x1
            g1        = f_grad_fine(x1)
            g1_coarse = f_grad_coarse(x1_coarse)
            v_coarse  = -g1_coarse + self.R @ g1

            # XXX: callback at the front to ensure x1 <-> g1 match            
            if callback is not None:
                callback(np.copy(x1), np.copy(g1))

            # Sanity check
            is_vector(x1_coarse, g1, g1_coarse, v_coarse)
    
            # 3. Solve coarse problem to high accuracy
            # (problem should be convex or solved accurately to ensure descent direction)
            f_coarse_new      = lambda xb : f_coarse(xb) + np.dot(v_coarse, xb - x1_coarse)
            f_grad_coarse_new = lambda xb : f_grad_coarse(xb) + v_coarse
    
            opt = self.f_opt_coarse(f_coarse_new, f_grad_coarse_new, x1_coarse,
                                    f_hess_inv_coarse, k_max_coarse)
            x2_coarse = opt[0].copy()
    
            # 4. Compute descent direction for f_fine
            e2 = self.I @ (x2_coarse - x1_coarse)
            e2_desc = np.dot(f_grad_fine(x1), e2)
            
            if e2_desc >= 0:
                print(f"error: no descent direction (= {e2_desc}), skipping iteration", file=stderr)
            else:
                # 5. Perform line search to ensure decrease in function value
                ls2 = self.StepSize(x1, e2, f_fine, f_grad_fine)
                
                # Coarse correction step
                x1 = x1 + ls2*e2

        # 1. Apply N0 iterations of optimization algorithm to fine grid
        opt = self.f_opt_fine(f_fine, f_grad_fine, x1, f_hess_inv_fine, k_max_fine)
        x1  = opt[0].copy()
        
        # Solution in last step
        if callback is not None:
            callback(np.copy(x1), np.copy(g1))

        return x1


class CoarseCriterion:
    def __init__(self, kappa, R, Project = None):
        self.kappa = kappa
        self.R = R
        self.Project = Project
    
    def __call__(xk, gk, norm_ord=None):
        pass

# TODO: recursive implementation
class nemo:
    def __init__(self, f_opt_fine, f_opt_coarse, interpolation_op, restriction_op, kappa=0.49, eps=0.1):
        self.f_opt_fine = f_opt_fine
        self.f_opt_coarse = f_opt_coarse
        self.I = interpolation_op
        self.R = restriction_op
        self.StepSize = stepsize.ArmijoLineSearch()   # XXX: line search parameters
        self.kappa = kappa
        self.eps = eps
        #self.Termination = termination

    # TODO: integrate L-BFGS-B into multigrid method [Goldfarb, 4.1.2]
    #       V-cycles into callback (graphing purposes)
    def __call__(self, f_fine, f_grad_fine, f_coarse, f_grad_coarse, x0_fine: np.ndarray,
                 k_max_fine: int, k_max_coarse: int, f_hess_inv_fine = None, f_hess_inv_coarse = None,
                 max_outer = 100, norm_ord = None, callback = None):
        # Initialization
        x1   = x0_fine.copy()
        norm = lambda x : np.linalg.norm(x, ord = norm_ord)
        k    = None
        Dfk  = None
        fk   = None  # line search, termination criterium

        for k in range(0, max_outer):
            # Variables for coarse correction step
            #Dfk_prev = Dfk.copy()
            Dfk  = f_grad_fine(x1)
            RDfk = self.R @ Dfk
            d    = None

            # XXX: callback at the front to ensure x1 <-> g1 match            
            if callback is not None:
                callback(np.copy(x1), np.copy(Dfk))

            # Variables for termination criterium
            # x1_prev = x1.copy()
            # fk_prev = fk.copy()
            # fk = f_fine(x1)
    
            # XXX: should apply to level objective, with linear term
            if norm(RDfk) > self.kappa*norm(Dfk) and norm(RDfk) > self.eps:
                print('coarse', file=stderr)
                # 1. Formulate minimization problem for coarse grid
                # XXX: check equivalence between [Nash] and [NeMO, 2.2]
                x1_coarse = self.R @ x1
                g1        = f_grad_fine(x1)
                g1_coarse = f_grad_coarse(x1_coarse)
                v_coarse  = -g1_coarse + self.R @ g1

                f_coarse_new      = lambda xb : f_coarse(xb) + np.dot(v_coarse, xb - x1_coarse)
                f_grad_coarse_new = lambda xb : f_grad_coarse(xb) + v_coarse
    
                # 2. Solve coarse problem to high accuracy
                # (problem should be convex or solved accurately to ensure descent direction)
                opt_coarse = self.f_opt_coarse(f_coarse_new, f_grad_coarse_new, x1_coarse,
                                               f_hess_inv_coarse, k_max_coarse)
                x2_coarse = opt_coarse[0].copy()
    
                # 3. Compute descent direction for f_fine
                d = self.I @ (x2_coarse - x1_coarse)
    
                # Descent direction
                d_desc = np.dot(f_grad_fine(x1), d)
            
                if d_desc >= 0:
                    raise ValueError(f"error: no descent direction (= {d_desc})")

                    # Fallback to fine correction step(s)
                    #opt = self.f_opt_fine(f_fine, f_grad_fine, x1, f_hess_inv_fine, k_max_fine)   
                    #x1  = opt[0].copy()
                else:
                    # 4. Use Armijo conditions in fine level
                    ls = self.StepSize(x1, d, f_fine, f_grad_fine)

                    # Coarse correction step
                    x1 = x1 + ls*d
            else:
                print('fine', file=stderr)
                # Fine correction step(s)
                opt_fine = self.f_opt_fine(f_fine, f_grad_fine, x1, f_hess_inv_fine, k_max_fine)   
                x1 = opt_fine[0].copy()
        
        # Solution in last step
        Dfk  = f_grad_fine(x1)

        if callback is not None:
            callback(np.copy(x1), np.copy(Dfk))

        return x1


class nemo_quadratic:
    def __init__(self, f_opt_fine, interpolation_op, restriction_op, kappa=0.49, eps=0.1):
        self.f_opt_fine = f_opt_fine
        self.I = interpolation_op
        self.R = restriction_op
        self.StepSize = stepsize.ArmijoLineSearch()   # XXX: line search parameters
        self.kappa = kappa
        self.eps = eps
        #self.Termination = termination
    
    def __call__(self, f_fine, f_grad_fine, f_hess_fine, x0_fine: np.ndarray,
                 k_max_fine: int, f_hess_inv_fine = None, max_outer = 100, 
                 norm_ord = None, callback = None):
        # Initialization
        x1   = x0_fine.copy()
        norm = lambda x : np.linalg.norm(x, ord = norm_ord)
        k    = None
        Dfk  = None
        fk   = None  # line search, termination criterium

        for k in range(0, max_outer):
            # Variables for coarse correction step
            #Dfk_prev = Dfk.copy()
            Dfk  = f_grad_fine(x1)
            RDfk = self.R @ Dfk
            d    = None

            # XXX: callback at the front to ensure x1 <-> g1 match            
            if callback is not None:
                callback(np.copy(x1), np.copy(Dfk))

            # Variables for termination criterium
            # x1_prev = x1.copy()
            # fk_prev = fk.copy()
            # fk = f_fine(x1)

            #print(" ", norm(RDfk), self.kappa*norm(Dfk))
            if norm(RDfk) > self.kappa*norm(Dfk) and norm(RDfk) > self.eps:
                x1_coarse = self.R @ x1
    
                # 3. Compute descent direction for f_fine
                # XXX: extract this as a strategy
                f_hess_coarse = self.R @ f_hess_fine(x1) @ self.I

                if sparse.issparse(f_hess_coarse):
                    d = -self.I @ sparse.linalg.spsolve(f_hess_coarse, x1_coarse)
                else:
                    d = -self.I @ np.linalg.solve(f_hess_coarse, x1_coarse)            
                
                # Descent direction
                d_desc = np.dot(f_grad_fine(x1), d)

                if d_desc >= 0:
                    raise ValueError(f"error: no descent direction (= {d_desc})")

                    # Fallback to fine correction step(s)
                    #opt = self.f_opt_fine(f_fine, f_grad_fine, x1, f_hess_inv_fine, k_max_fine)   
                    #x1  = opt[0].copy()
                else:
                    # 4. Use Armijo conditions in fine level
                    ls = self.StepSize(x1, d, f_fine, f_grad_fine)

                    # Coarse correction step
                    x1 = x1 + ls*d
                
                print(k, "coarse", ls, np.linalg.norm(f_grad_fine(x1), ord=1))
            else:

                # Fine correction step(s)
                opt_fine = self.f_opt_fine(f_fine, f_grad_fine, x1, f_hess_inv_fine, k_max_fine)   
                x1 = opt_fine[0].copy()
                
                print(k, "fine", np.linalg.norm(f_grad_fine(x1), ord=1))
                
        
        # Solution in last step
        Dfk  = f_grad_fine(x1)

        if callback is not None:
            callback(np.copy(x1), np.copy(Dfk))

        return x1

    
def nemo_box_constraints():
    raise NotImplementedError()  # TODO: gratton bound adjustment in coarse level (no line search required after coarse correction)


def nemo_simplex():
    raise NotImplementedError()  # TODO: as box_constraints, with additional equality constraint
