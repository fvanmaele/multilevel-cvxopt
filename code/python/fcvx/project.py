import numpy as np

class ProjectOrthant:
    def __init__(self, l=0):
        self.l = l
    
    def __call__(self, x):
        y = x.copy()
        
        if np.ndim(self.l) == 0:
            y[x < self.l] = self.l
        elif np.ndim(self.l) == 1:
            mask_l = (x < self.l)
            y[mask_l] = self.l[mask_l]
        else:
            raise ValueError()
        
        return y


class ProjectBoxSquare:
    def __init__(self, l, u):
        assert np.ndim(l) == 0
        assert np.ndim(u) == 0
        assert l < u, "bounds not consistent"
        self.l = l
        self.u = u
    
    def __call__(self, x):
        y = x.copy()
        y[x < self.l] = self.l
        y[x > self.u] = self.u

        return y


class ProjectBox:
    def __init__(self, l, u):
        assert np.ndim(l) == 1
        assert np.ndim(u) == 1
        assert l < u, "bounds not consistent"
        self.l = l
        self.u = u
        
    def __call__(self, x):
        y = x.copy()
        mask_l = (x < self.l)
        y[mask_l] = self.l[mask_l]
        mask_u = (x > self.u)
        y[mask_u] = self.u[mask_u]

        return y


class ProjectSimplex:
    def __init__(self, a=1, eps=0):
        self.a = a
        self.eps = eps
    
    def __call__(self, y):
        n  = np.size(y)
        u  = np.flip(np.sort(y))  # sort in decreasing order
        u_sums = np.cumsum(u)
        
        c1 = np.subtract(self.a - u_sums, np.arange(0, n)[::-1] * self.eps)
        c2 = np.divide(c1, np.arange(1, n+1))  # find contributing members after projection
        K  = np.max(np.argwhere(u + c2 > self.eps)) + 1  # find maximum index
        Lb = 1/K * (1 - u_sums[K-1] - (n-K)*self.eps)

        return np.maximum(y + Lb, self.eps)


class ProjectL2Ball:
    def __init__(self, r, c):
        assert np.ndim(r) == 0
        assert r > 0
        self.r = r
        self.c = c
        
    def __call__(self, x):
        assert np.size(x) == np.size(self.c)

        dist = np.linalg.norm(x - self.c)
        if dist > self.r:
            return self.r * (x - self.c) / dist + self.c
        else:
            return x


class ProjectL1Ball:
    def __init__(self, a):
        assert a > 0
        self.a = a
        self.P = ProjectSimplex(a=a)
    
    def __call__(self, x):
        if sum(abs(x)) <= self.a:
            return x
        else:
            np.sign(x) * self.P(abs(x))