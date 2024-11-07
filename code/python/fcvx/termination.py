#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Jun  7 11:37:40 2024

@author: archie
"""

import numpy as np

EPS1 = 10e-8
EPS2 = 10e-8
EPS3 = 10e-6


# TODO: store last computed norms inside the class for external retrieval (trials)
class UnconstrainedTermination:
    def __init__(self, eps1 = EPS1, eps2 = EPS2, eps3 = EPS3, ord=np.inf):
        self.e1  = eps1
        self.e2  = eps2
        self.e3  = eps3
        self.ord = ord

    def __call__(self, gk, xk, xk_next, fk, fk_next):
        xk_norm = np.linalg.norm(xk, ord=self.ord)
        
        if (xk_norm > self.e2 and np.abs(fk) > self.e2):
            return (np.linalg.norm(gk, ord=self.ord)                        <= self.e3 and
                    np.linalg.norm(xk_next - xk, ord=self.ord) / xk_norm    <= self.e1 and
                    np.abs(fk - fk_next) / np.abs(fk)                       <= self.e1)
        else:
            return (np.linalg.norm(gk, ord=self.ord)                        <= self.e3 and
                    np.linalg.norm(xk_next - xk, ord=self.ord)              <= self.e1 and
                    fk - fk_next                                            <= self.e1)


class SimpleUnconstrainedTermination:
    def __init__(self, eps = EPS1, ord=np.inf):
        self.eps = eps
        self.ord = ord

    def __call__(self, gk, *args):
        return np.linalg.norm(gk, ord=self.ord) <= self.eps


# TODO: store last computed norms inside the class for external retrieval (trials)
class ConstrainedTermination:
    def __init__(self, Project, eps1 = EPS1, eps2 = EPS2, eps3 = EPS3, ord=np.inf):
        self.e1  = eps1
        self.e2  = eps2
        self.e3  = eps3
        self.ord = ord
        self.Project = Project

    def __call__(self, gk, xk, xk_next, fk, fk_next):
        xk_norm = np.linalg.norm(xk, ord=self.ord)

        if (xk_norm > self.e2 and np.abs(fk) > self.e2):
            return (np.linalg.norm(self.Project(xk - gk) - xk, ord=self.ord) <= self.e3 and
                    np.linalg.norm(xk_next - xk, ord=self.ord) / xk_norm     <= self.e1 and
                    np.abs(fk - fk_next) / np.abs(fk)                        <= self.e1)
        else:
            return (np.linalg.norm(self.Project(xk - gk) - xk, ord=self.ord) <= self.e3 and
                    np.linalg.norm(xk_next - xk, ord=self.ord)               <= self.e1 and
                    fk - fk_next                                             <= self.e1)


class SimpleConstrainedTermination:
    def __init__(self, Project, eps1 = EPS1, ord=np.inf):
        self.e1  = eps1
        self.ord = ord
        self.Project = Project

    def __call__(self, gk, xk, *args):
        return np.linalg.norm(self.Project(xk - gk) - xk, ord=self.ord) <= self.e1


class NoneTermination:
    def __init__(self):
        pass
    
    def __call__(self, *args):
        return True