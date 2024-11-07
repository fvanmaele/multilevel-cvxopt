#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Jun 16 15:51:22 2024

@author: user
"""

import os
import sys
import json
from contextlib import redirect_stdout

home = os.environ['HOME']
os.environ['ARCHDEFS']  = home + '/source/cutest/archdefs'
os.environ['SIFDECODE'] = home + '/source/cutest/sifdecode'
os.environ['MASTSIF']   = home + '/source/cutest/mastsif'
os.environ['CUTEST']    = home + '/source/cutest/cutest'
os.environ['MYARCH']    = 'pc64.lnx.gfo'

import pycutest
import numpy as np
from scipy import sparse
from fcvx.trial import run_unconstrained

# %%
# probs = pycutest.find_problems(constraints='unconstrained', degree=[2,2],  userN=True)
# valid_probs = []

# for i, p in enumerate(probs):
#     print(i, p)
    
#     try:
#         problem = pycutest.import_problem(p, sifParams={'N':100})
#         valid_probs.append(p)

#     except RuntimeError:
#         pass
#     except AttributeError:
#         pass
#     except ModuleNotFoundError:
#         pass

# %%
# with open('problems_N100_unconstrained.json', 'w') as f:
#     json.dump(valid_probs, f)

# %%
with open('problems_N100_unconstrained.json', 'r') as f:
    valid_probs = json.load(f)

valid_probs.remove('YATP1LS')
valid_probs.remove('YATP2LS')
valid_probs.remove('YATP1CLS')
valid_probs.remove('YATP2CLS')

# %%
class CUTEProblem:
    def __init__(self, problem, max_f=None, max_g=None, max_h=None):
        self.problem = problem
        self.f_count = 0
        self.g_count = 0
        self.h_count = 0
        self.max_f = max_f
        self.max_g = max_g
        self.max_h = max_h

    def obj(self, x):
        self.f_count += 1
        if self.max_f is not None and self.f_count >= self.max_f:
            raise RuntimeError("maximum function evaluations exceeded")
        
        return self.problem.obj(x)
    
    def gradient(self, x):
        self.g_count += 1
        if self.max_g is not None and self.g_count >= self.max_g:
            raise RuntimeError("maximum gradient evaluations exceeded")
        
        return self.problem.grad(x)
    
    def hess(self, x):
        return self.problem.hess(x)
    
    def hess_p(self, x, y):
        self.h_count += 1
        if self.max_h is not None and self.h_count >= self.max_h:
            raise RuntimeError("maximum hessian solves exceeded")

        # XXX: np.linalg.solve returns an exception that can be caught, but spsolve does not
        Hx = self.problem.hess(x)
        if sparse.issparse(Hx):
            return sparse.spsolve(Hx, y)
        else:
            return np.linalg.solve(Hx, y)

    def reset(self):
        self.f_count = 0
        self.g_count = 0
        self.h_count = 0

# %%
Results = {}

with open('results_cutest.csv', 'w') as f:
    with redirect_stdout(f):
        for label in valid_probs:
            print(label, file=sys.stderr)

            problem = pycutest.import_problem(label, sifParams={'N': 100})
            problem.x0
            P = CUTEProblem(problem)
            
            # TODO: put a maximum on the number of function/gradient evaluations, instead of the max number of steps
            Results[label] = run_unconstrained(P, problem.x0, label, max_k_ord1=2000, max_k_ord2=400)

# %%
class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return json.JSONEncoder

with open(home + '/results_cutest.json', 'w') as f:
    json.dump(Results, f, cls=NumpyEncoder)