#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Jul  2 00:04:33 2024

@author: user
"""

import numpy as np

# Safeguarded division for Bregman divergence (x/0 -> 1 -> log(1) = 0)
MIN_EXP = np.exp(-50)
MAX_EXP = np.exp(50)

def mydiv(x, y):
    return np.divide(x, y, out=np.ones_like(x), where=y > 0)

def mylog(x):
    return np.log(np.clip(x, MIN_EXP, MAX_EXP))

def myexp(x: np.ndarray, min_exp = -50, max_exp = 50):
    return np.exp(np.clip(x, min_exp, max_exp))
