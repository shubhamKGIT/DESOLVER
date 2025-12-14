import numpy as np
from models import compute_accelerations


############# ODE SOLVER ##################
def dydt(t, y, params, differential_rhs = compute_accelerations):
    """
    Returns the first order derivatives of system:
    y = [x1,...,xn, v1,...,vn]
    returns dy/dt = [v1,...,vn, f1,...,fn]
    """
    n = params['n']
    x = y[:n]
    v = y[n:]

    # compute accelerations a = f(t, x, v, params)
    a = differential_rhs(t, x, v, params)

    # build derivative vector: [dx/dt, dv/dt]
    dydt = np.concatenate([v, a])
    return dydt


######## PDE SOLVER #####################



