#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Jun 26 16:42:08 2024

@author: user
"""

import numpy as np
from fcvx.util import myexp


class SMART:
    def __init__(self, Objective, Gradient, TerminationStrategy):
        self.f = Objective
        self.g = Gradient
        self.Termination = TerminationStrategy
    
    def __call__(self, x0, tau, max_k, callback=None):
        xk = np.copy(x0)
        fk = self.f(x0)

        for k in range(0, max_k):
            gk = self.g(xk)
            xk_next = xk * myexp(-tau * gk)
            fk_next = self.f(xk_next)

            # Termination criterium
            if self.Termination(gk, xk, xk_next, fk, fk_next):
                break
            fk = fk_next
            xk = xk_next

            # Apply callback to incumbent solution
            if callback is not None:
                callback(np.copy(xk), np.copy(fk))

        return xk, fk, k


class BSMART:
    pass  # TODO


class FSMART:
    pass  # TODO