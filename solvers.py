from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
from differential import dydt
import numpy as np
from config import Grid1D, RDParams
from dataclasses import dataclass
from grid import build_grid
from models import zfk_rhs, initial_condition

####### ODE SOLVER ###############
def solve_system(params, t_span, y0, model, t_eval=None, method='RK45'):
    "runs the main solver, solve_ivp or custom loops"
    sol = solve_ivp(
        fun=lambda t, y: dydt(t, y, params, model),
        t_span=t_span,         # (t0, tf)
        y0=y0,
        method=method,
        t_eval=t_eval,         # np.linspace(t0, tf, N) for clean plots
        dense_output=False
    )
    return sol


##### PDE SOLVER ##########

@dataclass(frozen=True)
class SolveConfig:
    t0: float = 0.0
    tf: float = 1.0
    n_output: int = 201
    method: str = "BDF"   # 'BDF' or 'Radau' recommended for stiff beta>>1
    rtol: float = 1e-6
    atol: float = 1e-9
    max_step: float | None = None  # optionally cap timestep


def solve_rd(p: RDParams, cfg: SolveConfig, ic_kind: str = "front"):
    """
    Solve the PDE (after MOL discretization) as an ODE IVP.
    Returns: sol, grid
    """
    g = build_grid(p)
    th0 = initial_condition(g, p, kind=ic_kind)

    t_eval = np.linspace(cfg.t0, cfg.tf, cfg.n_output)

    def f(t, y):
        return zfk_rhs(t, y, p, g)

    """sol = solve_ivp(
        fun=f,
        t_span=(cfg.t0, cfg.tf),
        y0=th0,
        method=cfg.method,
        t_eval=t_eval,
        rtol=cfg.rtol,
        atol=cfg.atol,
        max_step=cfg.max_step
    )"""
    kwargs = dict(
    fun=f,
    t_span=(cfg.t0, cfg.tf),
    y0=th0,
    method=cfg.method,
    t_eval=t_eval,
    rtol=cfg.rtol,
    atol=cfg.atol,
    )

    if cfg.max_step is not None:
        kwargs["max_step"] = float(cfg.max_step)  # ensure numeric

    sol = solve_ivp(**kwargs)

    return sol, g


def quick_stiffness_check(p: RDParams, cfg: SolveConfig, ic_kind: str = "front"):
    """
    Simple behavior-based stiffness check: compare RK45 vs BDF on the same problem.
    Prints a brief summary; returns both solutions.
    """
    g = build_grid(p)
    th0 = initial_condition(g, p, kind=ic_kind)

    t_eval = np.linspace(cfg.t0, cfg.tf, cfg.n_output)

    def f(t, y):
        return zfk_rhs(t, y, p, g)

    sols = {}
    for method in ("RK45", "BDF"):
        sol = solve_ivp(
            fun=f,
            t_span=(cfg.t0, cfg.tf),
            y0=th0,
            method=method,
            t_eval=t_eval,
            rtol=cfg.rtol,
            atol=cfg.atol
        )
        sols[method] = sol

    rk, bdf = sols["RK45"], sols["BDF"]
    print("=== Stiffness check (behavior-based) ===")
    print(f"RK45: status={rk.status}, nfev={rk.nfev}, message={rk.message}")
    print(f"BDF : status={bdf.status}, nfev={bdf.nfev}, njev={getattr(bdf,'njev',None)}, nlu={getattr(bdf,'nlu',None)}, message={bdf.message}")

    if rk.status != 0 and bdf.status == 0:
        print("→ RK45 fails while BDF succeeds: strong sign of stiffness.")
    elif rk.nfev > 20 * max(1, bdf.nfev):
        print("→ RK45 needs far more evaluations: likely stiff.")
    else:
        print("→ No dramatic difference here (stiffness may still exist depending on beta/tolerances).")

    return sols, g