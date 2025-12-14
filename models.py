
import numpy as np
from config import RDParams, Grid1D

def dummy_model(t, x, v, params):
    "right hand side of the differential"
    return np.dot(params, [x, v])

####### SAMPLE MODE ###########
def compute_accelerations(t, x, v, params):
    "placeholder rhs eqn for acceleration"
    # placeholder: implement your physics / equations here
    # e.g. for a simple mass-spring:
    # a = -k/m * x - c/m * v
    k = params.get('k', 1.0)
    m = params.get('m', 1.0)
    c = params.get('c', 0.0)
    return (-k * x - c * v) / m



####### ZFK MODEL #############
def omega(theta: np.ndarray, beta: float) -> np.ndarray:
    """
    ZFK-type source term:
        omega = (beta^2/2) * theta*(1-theta)*exp(-beta*(1-theta))
    theta expected in [0,1] (we optionally clip in rhs()).
    """
    return 0.5 * (beta**2) * theta * (1.0 - theta) * np.exp(-beta * (1.0 - theta))


def laplacian_dirichlet(theta: np.ndarray, dx: float, bc_left: float, bc_right: float) -> np.ndarray:
    """
    1D Laplacian with Dirichlet boundary values imposed.
    Uses 2nd-order central differences on interior points.
    """
    N = theta.size
    # copy and impose boundary conditions
    th = theta.copy()
    th[0] = bc_left
    th[-1] = bc_right

    d2 = np.zeros_like(th)
    j = np.arange(1, N - 1)
    d2[j] = (th[j + 1] - 2.0 * th[j] + th[j - 1]) / (dx * dx)

    # boundary time derivatives are set to zero (Dirichlet enforced)
    d2[0] = 0.0
    d2[-1] = 0.0
    return d2


def zfk_rhs(t: float, theta: np.ndarray, p: RDParams, g: Grid1D) -> np.ndarray:
    """
    Method-of-lines RHS:
        dtheta/dt = theta_xx + omega(theta)
    """
    th = theta
    if p.clip_theta:
        # keep kinetics numerically well-behaved for large beta / solver overshoots
        th = np.clip(th, 0.0, 1.0)

    d2 = laplacian_dirichlet(th, g.dx, p.bc_left, p.bc_right)
    w = omega(th, p.beta)

    dthdt = d2 + w

    # enforce BC strongly: boundary derivatives zero
    dthdt[0] = 0.0
    dthdt[-1] = 0.0
    return dthdt

def initial_condition(g: Grid1D, p: RDParams, kind: str = "front") -> np.ndarray:
    """
    Useful ICs for ignition / front problems.
    - 'front': smooth step from 1 (left) to 0 (right)
    - 'gaussian': localized hot spot
    """
    x = g.x
    if kind == "front":
        # Smooth front centered at x0 with thickness eps
        x0 = 0.25 * p.L
        eps = 0.02 * p.L
        th0 = 0.5 * (1.0 - np.tanh((x - x0) / eps))
        # matches left~1, right~0 roughly; then enforce exact BCs:
    elif kind == "gaussian":
        x0 = 0.30 * p.L
        sigma = 0.04 * p.L
        th0 = 0.1 + 0.9 * np.exp(-((x - x0) / sigma) ** 2)
    else:
        raise ValueError(f"Unknown initial condition kind='{kind}'")

    th0[0] = p.bc_left
    th0[-1] = p.bc_right
    return np.clip(th0, 0.0, 1.0) if p.clip_theta else th0