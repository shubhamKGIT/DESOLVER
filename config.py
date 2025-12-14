
from dataclasses import dataclass
import numpy as np

@dataclass
class Params:
    n: int
    k: float
    m: float
    c: float
    # add more as needed

@dataclass(frozen=True)
class RDParams:
    """
    Parameters for 1D reaction-diffusion model in nondimensional form:
        theta_t = theta_xx + omega(theta)
    """
    beta: float          # Zeldovich number (beta >> 1 => stiff)
    L: float = 1.0       # domain length
    N: int = 400         # number of grid points
    bc_left: float = 1.0 # Dirichlet boundary at x=0
    bc_right: float = 0.0# Dirichlet boundary at x=L
    clip_theta: bool = True  # clip theta into [0,1] during RHS eval

@dataclass(frozen=True)
class Grid1D:
    x: np.ndarray
    dx: float