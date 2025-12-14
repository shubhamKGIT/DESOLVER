import numpy as np
from models import dummy_model

def rk4_step(f, t, y, dt, params):
    k1 = f(t, y, params)
    k2 = f(t + 0.5*dt, y + 0.5*dt*k1, params)
    k3 = f(t + 0.5*dt, y + 0.5*dt*k2, params)
    k4 = f(t + dt,     y + dt*k3,     params)
    return y + dt*(k1 + 2*k2 + 2*k3 + k4)/6

def march_solution(params, t0, tf, y0, n_steps, model=dummy_model):
    t_values = np.linspace(t0, tf, n_steps+1)
    dt = t_values[1] - t_values[0]

    y_values = np.zeros((len(y0), n_steps+1))
    y_values[:, 0] = y0
    y = y0.copy()

    for k in range(n_steps):
        t = t_values[k]
        y = rk4_step(model, t, y, dt, params)
        y_values[:, k+1] = y

    return t_values, y_values
