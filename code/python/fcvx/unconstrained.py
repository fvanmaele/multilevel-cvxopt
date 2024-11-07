from fcvx import descent, stepsize, termination

from scipy import optimize

# XXX: allow changing these parameters (as well as termination critia)
ARMIJO_DEF = 1e-4
ARMIJO_BETA = 0.8
ARMIJO_MIN_STEP = 1e-8
WOLFE_DEF = 0.9
MAX_K_ORD1 = 2000
MAX_K_ORD2 = 500
ANGLE_DEF = 1e-4


# TODO: allow passing termination criterion (with default UnconstrainedTermination())
def GradientDescentWolfe(f, g, x0, c1=ARMIJO_DEF, c2=WOLFE_DEF, max_k=MAX_K_ORD1, callback=None):
    StepSize    = stepsize.WolfeLineSearch(c1=c1, c2=c2)
    Descent     = descent.GradientDescent(f, g, StepSize)
    Termination = termination.UnconstrainedTermination()
    Method      = descent.SimpleDescentMethod(f, Descent, Termination)
    
    return Method(x0, max_k=max_k, callback=callback)


def GradientDescentArmijo(f, g, x0, c1=ARMIJO_DEF, amin=ARMIJO_MIN_STEP, 
                          beta=ARMIJO_BETA, max_k=MAX_K_ORD1, callback=None):
    StepSize    = stepsize.ArmijoLineSearch(c1=c1, amin=amin, beta=beta)
    Descent     = descent.GradientDescent(f, g, StepSize)
    Termination = termination.UnconstrainedTermination()
    Method      = descent.SimpleDescentMethod(f, Descent, Termination)
    
    return Method(x0, max_k=max_k, callback=callback)


def GradientDescentFixedStep(f, g, x0, h, max_k=MAX_K_ORD1, callback=None):
    StepSize    = stepsize.FixedStepSize(h)
    Descent     = descent.GradientDescent(f, g, StepSize)
    Termination = termination.UnconstrainedTermination()
    Method      = descent.SimpleDescentMethod(f, Descent, Termination)
    
    return Method(x0, max_k=max_k, callback=callback)


def FastGradientDescent(f, g, x0, g0, L, Mu=0, max_k=MAX_K_ORD1, callback=None):
    StepSize    = stepsize.FixedStepSize(1/L)
    Descent     = descent.GradientDescent(f, g, StepSize)
    Termination = termination.UnconstrainedTermination()
    Method      = descent.AcceleratedDescentMethod(f, Descent, Termination, 1/L, StrongConvexity=Mu)
    
    return Method(x0, g0, max_k=max_k, callback=callback)


def NewtonWolfe(f, g, x0, fhess_p, c1=ARMIJO_DEF, c2=WOLFE_DEF, max_k=MAX_K_ORD2, callback=None):
    StepSize    = stepsize.WolfeLineSearch(c1=c1, c2=c2)
    Descent     = descent.Newton(f, g, fhess_p, StepSize)
    Termination = termination.UnconstrainedTermination()
    Method      = descent.SimpleDescentMethod(f, Descent, Termination)
    
    return Method(x0, max_k=max_k, callback=callback)


def NewtonArmijo(f, g, x0, fhess_p, c1=ARMIJO_DEF, amin=ARMIJO_MIN_STEP, 
                 beta=ARMIJO_BETA, max_k=MAX_K_ORD2, callback=None):
    StepSize    = stepsize.ArmijoLineSearch(c1=c1, amin=amin, beta=beta)
    Descent     = descent.Newton(f, g, fhess_p, StepSize)
    Termination = termination.UnconstrainedTermination()
    Method      = descent.SimpleDescentMethod(f, Descent, Termination)

    return Method(x0, max_k=max_k, callback=callback)


def NewtonFixedStep(f, g, x0, fhess_p, h, max_k=MAX_K_ORD2, callback=None):
    StepSize    = stepsize.FixedStepSize(h)
    Descent     = descent.Newton(f, g, fhess_p, StepSize)
    Termination = termination.UnconstrainedTermination()
    Method      = descent.SimpleDescentMethod(f, Descent, Termination)
    
    return Method(x0, max_k=max_k, callback=callback)


def HybridNewtonArmijo(f, g, x0, fhess_p, c1=ARMIJO_DEF, amin=ARMIJO_MIN_STEP,
                       beta=ARMIJO_BETA, max_k=MAX_K_ORD2, 
                       gd_steps=50, step_threshold=ARMIJO_BETA, callback=None):
    StepSize    = stepsize.ArmijoLineSearch(c1=c1, amin=amin, beta=beta)
    Descent     = descent.HybridNewton(f, g, fhess_p, StepSize, StepSize, 
                                       gd_steps=gd_steps, step_threshold=step_threshold)
    Termination = termination.UnconstrainedTermination()
    Method      = descent.SimpleDescentMethod(f, Descent, Termination)
    
    return Method(x0, max_k=max_k, callback=callback)


def HybridNewtonWolfe(f, g, x0, fhess_p, c1=ARMIJO_DEF, c2=WOLFE_DEF, 
                      max_k=MAX_K_ORD2, gd_steps=50, step_threshold=ARMIJO_BETA, callback=None):
    StepSize    = stepsize.WolfeLineSearch(c1=c1, c2=c2)
    Descent     = descent.HybridNewton(f, g, fhess_p, StepSize, StepSize, 
                                       gd_steps=gd_steps, step_threshold=step_threshold)
    Termination = termination.UnconstrainedTermination()
    Method      = descent.SimpleDescentMethod(f, Descent, Termination)
    
    return Method(x0, max_k=max_k, callback=callback)
    

def GoldsteinPriceWolfe(f, g, x0, fhess_p, c1=ARMIJO_DEF, c2=WOLFE_DEF, 
                        max_k=MAX_K_ORD2, theta=ANGLE_DEF, callback=None):
    StepSize    = stepsize.WolfeLineSearch(c1=c1, c2=c2)
    Descent     = descent.GoldsteinPrice(f, g, fhess_p, StepSize, theta=theta)
    Termination = termination.UnconstrainedTermination()
    Method      = descent.SimpleDescentMethod(f, Descent, Termination)
    
    return Method(x0, max_k=max_k, callback=callback)


def GoldsteinPriceArmijo(f, g, x0, fhess_p, c1=ARMIJO_DEF, amin=ARMIJO_MIN_STEP,
                         beta=ARMIJO_BETA, max_k=MAX_K_ORD2, theta=ANGLE_DEF, callback=None):
    StepSize    = stepsize.ArmijoLineSearch(c1=c1, amin=amin, beta=beta)
    Descent     = descent.GoldsteinPrice(f, g, fhess_p, StepSize, theta=theta)
    Termination = termination.UnconstrainedTermination()
    Method      = descent.SimpleDescentMethod(f, Descent, Termination)
    
    return Method(x0, max_k=max_k, callback=callback)


def GoldsteinPriceFixedStep(f, g, x0, fhess_p, h, max_k=MAX_K_ORD2, 
                            theta=ANGLE_DEF, callback=None):
    StepSize    = stepsize.FixedStepSize(h)
    Descent     = descent.GoldsteinPrice(f, g, fhess_p, StepSize, theta=theta)
    Termination = termination.UnconstrainedTermination()
    Method      = descent.SimpleDescentMethod(f, Descent, Termination)

    return Method(x0, max_k=max_k, callback=callback)


# XXX: termination criteria
def PolakRibiere(f, g, x0, c1=ARMIJO_DEF, c2=WOLFE_DEF, max_k=MAX_K_ORD1, callback=None):
    opt = optimize.minimize(f, x0, jac=g, method='CG', 
                            options={'maxiter': max_k, 'c1': c1, 'c2': c2, 'gtol': 1e-6},
                            callback=callback)
    return opt.x, opt.fun, opt.nit


# XXX: termination criteria
def BFGS(f, g, x0, hess_inv0 = None, c1=ARMIJO_DEF, c2=WOLFE_DEF, max_k=MAX_K_ORD2, callback=None):
    opt = optimize.minimize(f, x0, jac=g, method='BFGS', 
                            options={'maxiter': max_k, 'c1': c1, 'c2': c2, 'hess_inv0': hess_inv0},
                            callback=callback)
    return opt.x, opt.fun, opt.nit


# XXX: termination and line search criteria
def LBFGS(f, g, x0, maxls=20, m=10, max_k=MAX_K_ORD2, callback=None, factr=100, tol=1e-14):
    opt = optimize.minimize(f, x0, jac=g, method='L-BFGS-B', bounds=None, tol=tol,
                            options={'maxiter': max_k, 'maxls': maxls, 'maxcor': m},
                            callback=callback)
    return opt.x, opt.fun, opt.nit