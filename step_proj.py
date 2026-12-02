import numpy as np

from projection import *
from seventytwo import solve_ab


def step_proj(u, v, p, h, dt, nu, rho, f, apply_bc, **bc_kwargs):
    """Performs a single time step of the projection method."""
    u_star = u.copy()
    u_star[1:-1, 1:-1] = (
        u[1:-1, 1:-1]
        - dt * conv_terms(u, v, h)[0]
        - dt / rho * grad_p(p, h)[0][1:-1, 1:-1]
        + nu * dt * laplace(u, v, h)[0]
        + dt * f[0]
    )
    v_star = v.copy()
    v_star[1:-1, 1:-1] = (
        v[1:-1, 1:-1]
        - dt * conv_terms(u, v, h)[1]
        - dt / rho * grad_p(p, h)[1][1:-1, 1:-1]
        + nu * dt * laplace(u, v, h)[1]
        + dt * f[1]
    )
    u_star, v_star = apply_bc(u_star, v_star, **bc_kwargs)
    phi = solve_ab(u_star, v_star, h, dt, rho)
    u_np = u_star.copy()
    v_np = v_star.copy()
    u_np[1:-1, 1:-1] -= dt / rho * grad_p(phi, h)[0]
    v_np[1:-1, 1:-1] -= dt / rho * grad_p(phi, h)[1]
    p_np = p.copy()
    p_np[1:-1,1:-1] += phi
    return u_np, v_np, p_np
