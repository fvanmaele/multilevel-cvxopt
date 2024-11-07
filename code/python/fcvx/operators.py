from scipy import sparse

import numpy as np


# Take a point on a coarse grid v0, v1, .. v{n//2} and interpolate the inner
# values v1, ..., v_{n-1} to the fine grid v'1, ..., v'{n}. The boundary points
# are assumed constant, so v0 = v'0 = a and v{n//2} = v'{n} = b.
def linear_interpolation_1d(n):
    I = np.zeros((n-1, n//2-1))

    # Interpolate inner values
    for k in range(0, n//2-1):
        I[k*2:k*2+3, k] = np.array([1, 2, 1])
    
    # Preserve constant values on boundary
    I = np.pad(I, pad_width = 1)
    I[ 0,  0] = 1
    I[-1, -1] = 1

    return I


class LinearInterpolation1D:
    def __init__(self, n):
        self.I = linear_interpolation_1d(n)

    def adj(self, c=0.5):
        return c*self.I.T
    
    def __iter__(self):
        nnz_i, nnz_j = np.nonzero(self.I)

        for i in nnz_i:
            for j in nnz_j:
                yield (i, j, self.I[i, j])
        
    def linf(self):
        return np.linalg.norm(self.I, ord=np.inf)

    def dim(self):
        return np.shape(self.I)


class LinearInterpolation2D:
    def __init__(self, n, m):
        self.I = sparse.kron(linear_interpolation_1d(n), 
                             linear_interpolation_1d(m), format='coo')

    def adj(self, c=0.5):
        return c**2 * self.I.T
    
    def __iter__(self):
        for i, j, v in zip(self.I.row, self.I.col, self.I.data):
            yield (i, j, v)

    def linf(self):
        return sparse.linalg.norm(self.I, ord=np.inf)

    def dim(self):
        return np.shape(self.I)


# TODO: Cubic interpolation (may contain negative entries)
class CubicInterpolation1D:
    def __init__(self):
        pass
    
    def __call__(self):
        raise NotImplementedError()


class CubicInterpolation2D:
    def __init__(self):
        pass
    
    def __call__(self):
        raise NotImplementedError()


def bounds_adjustment_box(x_fine, x_coarse, P, lh, uh):
    Pinf    = P.linf()
    nh, nH  = P.dim()
    assert len(x_fine) == nh
    assert len(x_coarse) == nH

    lHk = [[]] * nH         # Set of coarse lower bounds at iteration k
    uHk = [[]] * nH         # Set of coarse upper bounds at iteration k

    dlhxk = lh - x_fine    # (lh - xh,k)
    duhxk = x_fine - uh    # (xh,k - uh)

    # Iterate over the non-zero elements of P
    # XXX: inefficient since P is a matrix stencil
    for (i, j, v) in P:
        if v > 0:
            lHk[j].append(dlhxk[i])
            uHk[j].append(-duhxk[i])
        elif v < 0:
            lHk[j].append(duhxk[i])
            uHk[j].append(-dlhxk[i])

    # Take the maximum (lHk) / minimum (uHk) over the rows
    lHk_max = np.zeros(nH)
    for j in range(0, nH):
        lHk_max[j] += max(lHk[j])
    
    uHk_min = np.zeros(nH)
    for j in range(0, nH):
        uHk_min[j] += min(uHk[j])
    
    # Premultiply with interpolation norm and add to restricted solution
    return x_coarse + (1/Pinf)*lHk_max, x_coarse + (1/Pinf)*uHk_min


def bounds_adjustment_orthant(x_fine: np.ndarray, x_coarse: np.ndarray, P, lh):
    Pinf    = P.linf()
    nh, nH  = P.dim()
    assert len(x_fine) == nh, f"{len(x_fine)} != {nh}"
    assert len(x_coarse) == nH

    # Set of coarse lower bounds at iteration k
    lHk = [[]] * nH       
    dlhxk = lh - x_fine    # (lh - xh,k)

    # Iterate over the non-zero elements of P
    # XXX: inefficient since P is a matrix stencil
    for (i, j, v) in P:
        if v > 0:
            lHk[j].append(dlhxk[i])
        elif v < 0:
            raise NotImplementedError()  # Assume P_ij > 0

    # Take the maximum (lHk) / minimum (uHk) over the rows
    lHk_max = np.zeros(nH)
    for j in range(0, nH):
        lHk_max[j] += max(lHk[j])

    # Premultiply with interpolation norm and add to restricted solution
    return x_coarse + (1/Pinf)*lHk_max
