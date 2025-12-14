import matplotlib.pyplot as plt
import numpy as np

###### ODE PLOTTER ############
def plot_solution(sol, params):
    "plots ode solution in t vs y, y has both state (position) and first order derivative (velocity)"
    n = params['n']
    t = sol.t
    y = sol.y

    x = y[:n, :]       # shape (n, len(t))
    v = y[n:, :]

    fig, axes = plt.subplots(2, 1, sharex=True)
    for i in range(n):
        axes[0].plot(t, x[i], label=f'x_{i+1}')
        axes[1].plot(t, v[i], label=f'v_{i+1}')

    axes[0].set_ylabel('Position')
    axes[1].set_ylabel('Velocity')
    axes[1].set_xlabel('t')
    axes[0].legend()
    axes[1].legend()
    plt.tight_layout()
    plt.show()

def plot_pde_solution(t, x, U):
    # U.shape = (len(x), len(t))
    plt.figure()
    plt.imshow(U, aspect='auto', origin='lower',
               extent=[t[0], t[-1], x[0], x[-1]])
    plt.xlabel('time')
    plt.ylabel('x')
    plt.colorbar(label='u(x,t)')
    plt.show()


###### PDE PLOTTER ############



def plot_snapshots(sol, grid, title: str = "", times: list[float] | None = None):
    """
    Plot theta(x) at a few time snapshots.
    sol.y has shape (N, nt), sol.t has shape (nt,)
    """
    x = grid.x
    t = sol.t
    Y = sol.y

    if times is None:
        fracs = [0.0, 0.01, 0.03, 0.1, 0.3, 0.7, 1.0]
        idxs = [int(f * (len(t) - 1)) for f in fracs]
    else:
        # choose nearest indices to requested times
        idxs = [int(np.argmin(np.abs(t - tt))) for tt in times]

    plt.figure()
    for k in idxs:
        plt.plot(x, Y[:, k], label=f"t={t[k]:.4g}")
    plt.xlabel("x")
    plt.ylabel(r"$\theta(x,t)$")
    plt.title(title)
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_spacetime(sol, grid, title: str = ""):
    """
    Spacetime heatmap of theta(x,t).
    """
    x = grid.x
    t = sol.t
    Y = sol.y  # (N, nt)

    plt.figure()
    plt.imshow(
        Y,
        aspect="auto",
        origin="lower",
        extent=[t[0], t[-1], x[0], x[-1]],
    )
    plt.xlabel("t")
    plt.ylabel("x")
    plt.title(title)
    plt.colorbar(label=r"$\theta$")
    plt.tight_layout()
    plt.show()


def plot_centerline(sol, grid, x_loc: float | None = None, title: str = ""):
    """
    Plot theta(t) at a selected spatial location (default: center).
    """
    x = grid.x
    t = sol.t
    Y = sol.y

    if x_loc is None:
        idx = len(x) // 2
        label = f"x≈{x[idx]:.3g} (center)"
    else:
        idx = int(np.argmin(np.abs(x - x_loc)))
        label = f"x≈{x[idx]:.3g}"

    plt.figure()
    plt.plot(t, Y[idx, :], label=label)
    plt.xlabel("t")
    plt.ylabel(r"$\theta$")
    plt.title(title)
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()
