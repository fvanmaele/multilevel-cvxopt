#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Jul 16 13:42:31 2024

@author: fvanmaele
"""

import petsc4py
from scipy import sparse

petsc4py.init('-ksp_monitor_singular_value -ksp_type gmres -ksp_gmres_restart 2000 -pc_type none')

from petsc4py import PETSc

#ksp = PETSc.KSP()
#ksp.create(PETSc.COMM_WORLD)
#ksp.setFromOptions()

def csr_to_petsc(csr_mat):
    return PETSc.Mat().createAIJ(size=csr_mat.shape, csr=(csr_mat.indptr, csr_mat.indices, csr_mat.data))

def dense_to_petsc(mat):
    # MatCreateDense(): The dense format is fully compatible with standard Fortran storage by columns.
    return PETSc.Mat().createDense(size=mat.shape, array=mat.flatten(order='F'))

# TODO: matrix-free operator
def condest(mat, max_it=None):
    m, n = mat.shape   
    ksp = PETSc.KSP()
    ksp.create(PETSc.COMM_WORLD)
    ksp.setFromOptions()

    # Right-hand side for condition estimate
    bv = PETSc.Vec().createSeq(m)
 
    for i in range(0, m):
        bv.setValue(i, 1)  # TODO: take rhs vector and convert it to PETSc

    # PETSc matrix
    if sparse.issparse(mat):
        A = csr_to_petsc(mat)
    else:
        A = dense_to_petsc(mat)

    A.assemblyBegin()
    A.assemblyEnd()
    ksp.setOperators(A)
    if max_it is not None:
        ksp.setTolerances(max_it = max_it)
    
    # Krylov method
    xv = PETSc.Vec().createSeq(n)
    ksp.solve(bv, xv)
    
    return ksp.computeExtremeSingularValues()
    