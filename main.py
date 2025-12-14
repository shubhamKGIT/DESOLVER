
import numpy as np
from solvers import solve_system, solve_rd, SolveConfig
from plotters import plot_solution
from config import Params, RDParams, Grid1D
from models import compute_accelerations
from plotters import plot_snapshots, plot_spacetime
from hyperParams import param_sampler

def main_ode():
    #params = {'n': 2, 'k': 1.0, 'm': 1.0, 'c': 0.1} # ma + kx + cv = 0
    params = param_sampler()["params"]
    t_span = (0.0, 2.0)
    t_eval = np.linspace(*t_span, 1000)

    # initial conditions: x1, x2, v1, v2
    y0 = np.array([1.0, 0.0, 0.0, 0.0])

    sol = solve_system(params, t_span, y0, model = compute_accelerations, t_eval=t_eval, method='RK45')
    plot_solution(sol, params)

def main_zfk():
    
    p = RDParams(beta=18.0, L=1.0, N=400, bc_left=1.0, bc_right=0.0, clip_theta=True)
    cfg = SolveConfig(t0=0.0, tf=0.5, n_output=1001, method="BDF", rtol=1e-6, atol=1e-9)

    sol, g = solve_rd(p, cfg, ic_kind="front")
    if sol.status != 0:
        raise RuntimeError(sol.message)

    plot_snapshots(sol, g, title=f"ZFK RD solution (beta={p.beta}, method={cfg.method})")
    plot_spacetime(sol, g, title="theta(x,t) spacetime")

if __name__ == "__main__":
    #main_ode()
    main_zfk()
