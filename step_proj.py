import numpy as np

from projection import *
from seventytwo import solve_ab


def step_proj(u, v, p, h, dt, nu, rho, f):
    """Performs a single time step of the projection method."""
    u_star = (
        u
        + dt * conv_terms(u, v, h)
        - dt / rho * grad_p(p, h)
        + nu * dt * laplace(u, v, h)
        + dt * f
    )
    v_star = (
        v
        + dt * conv_terms(u, v, h)
        - dt / rho * grad_p(p, h)
        + nu * dt * laplace(u, v, h)
        + dt * f
    )
    phi = solve_ab(u, v, h, dt, rho)
    u_np = u_star - dt / rho * grad_p(phi, h)
    v_np = v_star - dt / rho * grad_p(phi, h)
    p_np = p + phi
    return u_np, v_np, p_np
