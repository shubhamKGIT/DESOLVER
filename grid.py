import scipy
import numpy as np
from config import Grid1D, RDParams
from dataclasses import dataclass

def build_second_derivative_matrix(N, dx):
    # simple finite-difference Laplacian with Dirichlet BCs
    diag = -2.0 * np.ones(N)
    off  = 1.0 * np.ones(N-1)
    A = scipy.sparse.diags([off, diag, off], [-1, 0, 1]) / dx**2
    return A



def build_grid(p: RDParams) -> Grid1D:
    x = np.linspace(0.0, p.L, p.N)
    dx = x[1] - x[0]
    return Grid1D(x=x, dx=dx)