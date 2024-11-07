import numpy as np


# TODO: scipy optimization result
class SimpleDescentMethod:
    def __init__(self, Objective, DescentStrategy, TerminationStrategy, Project = None):
        self.Descent = DescentStrategy
        self.f = Objective      # for termination criteria (XXX: may differ from DescentStrategy.f)
        self.Termination = TerminationStrategy
        self.Project = Project

    def __call__(self, x0, max_k, callback = None, **kwargs):
        xk = np.copy(x0)
        fk = self.f(x0)

        for k in range(0, max_k):
            # All first- and second-order methods compute the gradient at the current point
            tk, pk, gk = self.Descent(xk, fk)

            # XXX: redundant evaluation for fk when using line search
            if self.Project is None:
                xk_next = xk + tk*pk
            else:
                xk_next = self.Project(xk + tk*pk)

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


class AcceleratedDescentMethod:
    def __init__(self, Objective, DescentStrategy, TerminationStrategy, DecreaseConstant, 
                 StrongConvexity = 0, Project = None):
        assert StrongConvexity >= 0
        assert DecreaseConstant > 0

        self.Descent = DescentStrategy
        self.f = Objective      # for termination criteria (XXX: may differ from DescentStrategy.f)
        self.Termination = TerminationStrategy
        self.Omega = DecreaseConstant
        self.Mu = StrongConvexity
        self.Project = Project


    def solve_quadratic(self, a, b, c):
        D = b*b - 4*a*c
        if D < 0:
            raise ValueError("equation has complex solution")

        x1 = -b/(2*a) + np.sqrt(D)/(2*a);
        x2 = -b/(2*a) - np.sqrt(D)/(2*a);
        
        return x1 if x1 > 0 else x2

    def __call__(self, x0, g0, max_k, callback = None, **kwargs):
        Gk = g0
        xk = np.copy(x0)
        vk = np.copy(x0)
        fk = self.f(x0)
        
        for k in range(0, max_k):
            # Extrapolation step
            # XXX: when the Lipschitz constant is not known, we can do a backtracking line search
            #      and recompute the values of y_k, x_{k+1}, a_k
            alpha_k = self.solve_quadratic(1/self.Omega, Gk - self.Mu, -Gk)
            Gk_next = (1 - alpha_k)*Gk + alpha_k*self.Mu
            yk      = (alpha_k*Gk*vk + Gk_next*xk) / (Gk + alpha_k*self.Mu)
            
            # All first- and second-order methods compute the gradient at the current point
            tyk, pyk, gyk = self.Descent(yk, None)

            # Update auxiliary sequence
            xk_next = xk + tyk*pyk
            vk = ((1 - alpha_k)*Gk*vk + alpha_k*self.Mu*yk - alpha_k*gyk) / Gk_next
            Gk = Gk_next

            # Termination criterium
            fk_next = self.f(xk_next)
            if self.Termination(gyk, xk, xk_next, fk, fk_next):
                break
            fk = fk_next
            
            # Euclidean projection
            if self.Project is None:
                xk = xk_next
            else:
                xk = self.Project(xk_next)
            
            # Apply callback to incumbent solution
            if callback is not None:
                callback(np.copy(xk), np.copy(fk))

        return xk, fk, k


class GradientDescent:
    def __init__(self, Objective, Gradient, StepSizeStrategy, *args):
        self.f = Objective      # for line search
        self.g = Gradient       # for line search and search direction
        self.StepSize = StepSizeStrategy
    
    def __call__(self, xk, fk=None):
        gk =  self.g(xk)
        pk = -gk
        tk =  self.StepSize(xk, pk, self.f, self.g, fk, gk)
        return tk, pk, gk


class Newton:
    def __init__(self, Objective, Gradient, HessianInverse, StepSizeStrategy, *args):
        self.f = Objective      # for line search
        self.g = Gradient       # for line search and descent direction
        self.H = HessianInverse # for descent direction
        self.StepSize = StepSizeStrategy

    def __call__(self, xk, fk=None):
        gk =  self.g(xk)
        pk = -self.H(xk, gk)
        tk =  self.StepSize(xk, pk, self.f, self.g, fk, gk)
        return tk, pk, gk


# XXX: better criterion on when to start newton steps (do Newton step periodically, 
# check if Armijo search accepts unit step size as a result)
class HybridNewton:
    def __init__(self, Objective, Gradient, HessianInverse, StepSizeStrategy, 
                 StepSizeStrategy_gd, gd_steps, step_threshold):
        self.f = Objective
        self.g = Gradient
        self.H = HessianInverse
        self.StepSizeNewton = StepSizeStrategy
        self.StepSizeGD = StepSizeStrategy_gd
        self.k = 0
        self.gd_steps = gd_steps
        self.local_convergence_region = False
        self.step_threshold = step_threshold

    def __call__(self, xk, fk=None):
        gk = self.g(xk)
        
        if self.k < self.gd_steps and not self.local_convergence_region:
            # Gradient descent phase
            pk = -gk
            tk = self.StepSizeGD(xk, pk, self.f, self.g, fk, gk)

        else:
            # Newton phase
            try:
                pk = -self.H(xk, gk)
                tk =  self.StepSizeNewton(xk, pk, self.f, self.g, fk, gk)

                if tk >= self.step_threshold:
                    self.local_convergence_region = True  # step size of unit length (or close by)
                else:
                    self.k = 0  # continue trying with gradient descent

            except np.linalg.LinAlgError:   # XXX: use more generic exception (defined by HessianInverse operator?)
                if self.local_convergence_region:
                    raise np.linalg.LinAlgError     # Hessian assumed positive definite around (strict) local minimum

                pk = -gk
                tk = self.StepSizeGD(xk, pk, self.f, self.g, fk, gk)
                self.k = 0  # continue trying with gradient descent

        self.k += 1
        return tk, pk, gk


class GoldsteinPrice:
    def __init__(self, Objective, Gradient, HessianInverse, StepSizeStrategy, theta, *args):
        self.f = Objective      # for line search
        self.g = Gradient       # for line search and descent direction
        self.H = HessianInverse # for descent direction
        self.StepSize = StepSizeStrategy
        self.Theta = theta

    def __call__(self, xk, fk=None):
        gk =  self.g(xk)
        try:
            pk = -self.H(xk, gk)    
            # Check if Hessian step is nearly orthogonal to negative gradient
            if np.dot(pk, -gk) < self.Theta:
                pk = -gk
        
        except np.linalg.LinAlgError:   # XXX: use more generic exception (defined by HessianInverse operator?)
            pk = -gk

        tk = self.StepSize(xk, pk, self.f, self.g, fk, gk)
        return tk, pk, gk
