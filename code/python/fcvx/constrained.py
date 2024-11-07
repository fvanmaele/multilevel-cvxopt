from fcvx import descent, project, stepsize, termination, activeset, smart

from scipy import optimize

ARMIJO_RHO = 1e-4
ARMIJO_BETA = 0.1
ARMIJO_MIN_STEP = 1e-6
WOLFE_DEF = 0.9  # XXX: propagate to L_BFGS_B
MAX_K_LINESEARCH = 20
MAX_K_ORD1 = 2000
MAX_K_ORD2 = 500


def ProjectedGradientArmijo(f, g, x0, P, c1=ARMIJO_RHO, amin=ARMIJO_MIN_STEP, 
                            beta=ARMIJO_BETA, max_k=MAX_K_ORD1, callback=None):
    StepSize    = stepsize.ProjectedArcLineSearch(Project=P, c1=c1, amin=amin, beta=beta)
    Descent     = descent.GradientDescent(f, g, StepSize)
    Termination = termination.ConstrainedTermination(Project=P)
    Method      = descent.SimpleDescentMethod(f, Descent, Termination, Project=P)

    return Method(x0, max_k=max_k, callback=callback)


def ProjectedGradientFixedStep(f, g, x0, P, h, max_k=MAX_K_ORD1, callback=None):
    StepSize    = stepsize.FixedStepSize(h)
    Descent     = descent.GradientDescent(f, g, StepSize)
    Termination = termination.ConstrainedTermination(Project=P)
    Method      = descent.SimpleDescentMethod(f, Descent, Termination, Project=P)

    return Method(x0, max_k=max_k, callback=callback)


# TODO: version with Armijo line search
def ProjectedFastGradient(f, g, x0, P, g0, L, Mu=0, max_k=MAX_K_ORD1, callback=None):
    StepSize    = stepsize.FixedStepSize(1/L)
    Descent     = descent.GradientDescent(f, g, StepSize)
    Termination = termination.ConstrainedTermination(Project=P)
    Method      = descent.AcceleratedDescentMethod(f, Descent, Termination, 1/L, StrongConvexity=Mu, Project=P)
    
    return Method(x0, g0, max_k=max_k, callback=callback)


# TODO: unlike the other Newton methods, this requires access to the full Hessian 
# (to constrain on the active set)
def NewtonPositiveOrthant(f, g, x0, hess, c1=ARMIJO_RHO, amin=ARMIJO_MIN_STEP, 
                          beta=ARMIJO_BETA, max_k=MAX_K_ORD2, lb=0, eps_as=1e-6, callback=None):
    Project     = project.ProjectOrthant(eps=lb)
    Termination = termination.ConstrainedTermination(Project=Project)
    Method      = activeset.TwoMetricBoxConstraints(f, g, hess, Project, Termination, 
                                                     c1=c1, beta=beta, amin=amin, eps=eps_as, lb=lb)
    
    return Method(x0, max_k=max_k, callback=callback)


# TODO: unlike the other Newton methods, this requires access to the full Hessian 
# (to constrain on the active set)
def NewtonBoxConstraints(f, g, x0, hess, lb, ub, c1=ARMIJO_RHO, amin=ARMIJO_MIN_STEP, 
                          beta=ARMIJO_BETA, max_k=MAX_K_ORD2, eps_as=1e-6, callback=None):
    Project     = project.ProjectBoxSquare(lb=lb, ub=ub)
    Termination = termination.ConstrainedTermination(Project=Project)
    Method      = activeset.TwoMetricBoxConstraints(f, g, hess, Project, Termination, 
                                                    c1=c1, beta=beta, amin=amin, eps=eps_as, lb=lb, ub=ub)
    
    return Method(x0, max_k=max_k, callback=callback)


def NewtonSimplex():
    raise NotImplementedError()  # TODO


# XXX: termination and line search criteria (ftol, gtol)
def L_BFGS_B(f, g, x0, lb=None, ub=None, maxls=20, m=10, max_k=MAX_K_ORD2, callback=None, tol=1e-10):
    bounds = [(lb, ub) for i in range(0, len(x0))]

    opt = optimize.minimize(f, x0, jac=g, method='L-BFGS-B', bounds=bounds, tol=tol,
                            options={'maxiter': max_k, 'maxls': maxls, 'maxcor': m},
                            callback=callback)
    return opt.x, opt.fun, opt.nit


def SMART(f, g, x0, tau, max_k=MAX_K_ORD1, callback=None):
    Project     = project.ProjectOrthant(eps=0)
    Termination = termination.ConstrainedTermination(Project=Project)
    Method      = smart.SMART(f, g, Termination)

    return Method(x0, tau, max_k, callback=callback)


def BoundedSMART(f, g, x0, tau, lb, ub, max_k=MAX_K_ORD1, callback=None):
    raise NotImplementedError()  # TODO


def FastSMART(f, g, x0, tau, max_k=MAX_K_ORD1, callback=None):
    raise NotImplementedError()  # TODO


def FrankWolfe():
    raise NotImplementedError()  # TODO
