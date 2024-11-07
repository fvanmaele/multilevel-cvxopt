import numpy as np

# TODO: 
# Step 1. find active set with projected (fast) gradient 
# Step 2. apply unconstrained method to restricted subspace
# Step 3. use projected line search to maintain feasibility
# Step 4. project new solution
# Step 5. check if active set changed, if so return to 1.

class CombinedActiveSetMethod:
    def __init__(self, Objective, Gradient, Projection, ActiveSetStrategy, UnconstrainedStrategy, StepSizeStrategy, 
                 GradientCorrections = 20, *args):
        self.f = Objective
        self.g = Gradient
        self.P = Projection
        self.NeedsCorrection = True
        self.ActiveSet = []
        self.GradientCorrections = GradientCorrections
    
    def __call__(self, xk):
        raise NotImplementedError()  # TODO


# XXX: for the restricted Hessian, we can either set off-diagonal elements to zero
# for indices in the active set, or consider the Hessian on the subspace of inactive 
# indices. The latter can be implemented in a linear operator forming the Hessian inverse
# product with a vector (doing local inversion).
class TwoMetricBoxConstraints:
    def __init__(self, Objective, Gradient, Hessian, Project, TerminationStrategy,
                 c1, beta, amin=1e-8, eps=1e-6, lb=0, ub=np.inf):
        assert lb < ub

        self.f = Objective
        self.g = Gradient
        self.c1 = c1
        self.beta = beta
        self.eps = eps
        self.amin = amin
        self.lb = lb
        self.ub = ub
        self.isOrthant = (ub == np.inf)
        self.P = Project
        self.Termination = TerminationStrategy
        # TODO: operator which takes the set of active indices as additional argument
        self.H = Hessian

    
    def active_set(self, xk, ek, gk):
        I1 = np.argwhere((self.lb <= xk) & (xk <= ek + self.lb))
        I2 = np.argwhere(gk > 0)
        
        if self.isOrthant:
            return np.intersect1d(I1, I2)
        else:
            I3 = np.argwhere((self.ub - ek <= xk) & (xk <= self.ub))
            I4 = np.argwhere(gk < 0)
            
            return np.union1d(np.intersect1d(I1, I2), np.intersect1d(I3, I4))


    def line_search(self, xk, pk, I_active, I_free, fk = None, gk = None):
        k = 1
        while True:
            bk = self.beta ** k  # begins at beta**0 == 1
            if np.linalg.norm(bk*pk, ord=np.inf) < self.amin:  
                return self.beta ** k

            xk_s = self.P(xk - bk*pk)  # sk == decreasing
            
            # Active set backtracking condition
            ls1 = bk * np.dot(gk[I_free], pk[I_free])
            ls2 = np.dot(gk[I_active], xk[I_active] - xk_s[I_active])
            
            if fk - self.f(xk_s) >= self.c1 * (ls1 + ls2):
                return bk
            k += 1


    def __call__(self, x0, max_k, callback = None, M = None):
        xk = np.copy(x0)
        fk = self.f(xk)

        for k in range(0, max_k):
            gk = self.g(xk)
    
            if M is None:
                wk = np.linalg.norm(xk - self.P(xk - gk))
            else:
                wk = np.linalg.norm(xk - self.P(xk - M @ gk))
            
            ek = min(wk, self.eps)
            I_active = self.active_set(xk, ek, gk)
            I_free = np.setdiff1d(np.arange(0, len(xk)), I_active)
    
            # XXX: inefficient modification of H, only for test purposes
            Hxk = self.H(xk)
            H_mod = np.zeros_like(Hxk)
            H_mod[np.ix_(I_free, I_free)] = Hxk[np.ix_(I_free, I_free)]
            H_mod[np.ix_(I_active, I_active)] = np.diag(np.diag(Hxk[np.ix_(I_active, I_active)]))

            # XXX: only do matrix inversion on the restricted subset
            pk = np.linalg.solve(H_mod, gk)
            fk = self.f(xk)
            tk = self.line_search(xk, pk, I_active, I_free, fk, gk)
        
            xk_next = self.P(xk - tk*pk)
            fk_next = self.f(xk_next)
            
            if self.Termination(gk, xk, xk_next, fk, fk_next):
                break
            fk = fk_next
            xk = xk_next
            
            if callback is not None:
                callback(np.copy(xk), np.copy(fk))

        return xk, fk, k


# TODO: implement equality constraint
class TwoMetricSimplex:
    def __init__(self):
        pass
    
    def __call__(self, xk):
        pass