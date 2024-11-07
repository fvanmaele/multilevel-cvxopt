#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Jun  7 10:47:54 2024

@author: fvanmaele
"""

import numpy as np
from scipy import optimize
#from sys import stderr
import warnings

class FixedStepSize:
    def __init__(self, h):
        self.h = h
        assert h > 0
    
    def __call__(self, *args):
        return self.h


class LineSearchError(RuntimeError):
    pass


class ArmijoLineSearch:
    def __init__(self, c1=0.01, beta=0.8, amin=1e-8):
        self.c1 = c1
        self.beta = beta
        self.amin = amin

    def __call__(self, xk, pk, func, grad, fk = None, gk = None):
        gk = grad(xk) if gk is None else gk
        fk = func(xk) if fk is None else fk
        k = 1
        
        while True:
            bk = self.beta ** k
            if np.linalg.norm(bk*pk, ord=np.inf) < self.amin:
                warnings.warn('backtrack: exceeded amin')
                return bk

            # Backtracking condition
            if func(xk + bk*pk) - fk <= self.c1 * bk * np.dot(gk, pk):
                return bk
            k += 1


class WolfeLineSearch:
    def __init__(self, c1=0.0001, c2=0.9, amax=50, amin=1e-8, xtol=1e-14):
        self.c1 = c1
        self.c2 = c2
        self.amax = amax
        self.amin = amin
        self.xtol = xtol
    
    def __call__(self, xk, pk, func, grad, fk = None, gk = None):
        gk = grad(xk) if gk is None else gk
        fk = func(xk) if fk is None else fk

        ret = optimize._linesearch.line_search_wolfe1(func, grad, xk, pk, c1=self.c1, c2=self.c2, 
            amax=self.amax, amin=self.amin, xtol=self.xtol)
        
        # Fallback to Armijo line search
        if ret[0] is None:
            return ArmijoLineSearch(c1=self.c1)(xk, pk, func, grad, fk, gk)

        return ret[0]


class ProjectedDirectionLineSearch:
    def __init__(self, Project, c1=0.01, beta=0.8, amin=1e-8, s=1):
        self.Project = Project  # Euclidean projection
        self.c1 = c1
        self.beta = beta
        self.amin = amin
        self.s = 1

    def __call__(self, xk, pk, func, grad, fk = None, gk = None):
        gk = grad(xk) if gk is None else gk
        fk = func(xk) if fk is None else fk
        k  = 1
        
        while True:
            bk = self.beta ** k
            if np.linalg.norm(bk*pk, ord=np.inf) < self.amin:
                warnings.warn('backtrack: exceeded amin')
                return bk
            
            xk_b = self.Project(xk + self.s*pk)  # sk == s
            
            # Feasible direction backtracking condition
            if fk - func(xk + bk*(xk_b - xk)) >= self.c1 * bk * np.dot(gk, xk - xk_b):
                return bk
            k += 1


class ProjectedArcLineSearch:
    def __init__(self, Project, c1=0.01, beta=0.8, amin=1e-8, s=1):
        self.Project = Project
        self.c1 = c1
        self.beta = beta
        self.amin = amin
        self.s = 1

    def __call__(self, xk, pk, func, grad, fk = None, gk = None):
        gk = grad(xk) if gk is None else gk
        fk = func(xk) if fk is None else fk
        k  = 1
        
        while True:
            bk = self.beta ** k  # begins at beta**0 == 1
            if np.linalg.norm(bk*pk, ord=np.inf) < self.amin:
                warnings.warn('backtrack: exceeded amin')
                return self.beta ** k
            
            xk_s = self.Project(xk + bk*self.s*pk)  # sk == decreasing
            
            # Projection arc backtracking condition
            if fk - func(xk_s) >= self.c1 * np.dot(gk, xk - xk_s):
                return bk
            k += 1
