import numpy as np
from step_proj import *
from projection import *
import matplotlib.pyplot as plt

h = 0.02
dt = 0.01

def uv():
    nu = 0.004
    f = (0,0)
    rho = 1
    N = round(1 / h)
    u, v, p, _, *_ = init_lid_cavity(h)
    steps = 0

    for i in range(10000): 
        u_np, v_np, p_np = step_proj(u, v, p, h, dt, nu, rho, f, apply_bc_lid_cavity, U_lid=1)
        if max(np.abs(u_np - u).max(), np.abs(v_np - v).max()) / dt < 10**-5:
            steps = i
            break
        u, v, p = u_np, v_np, p_np

    print(steps)
    x_c = (np.arange(N) + 0.5) * h
    y_c = (np.arange(N) + 0.5) * h

    uc = 0.5 * (u_np[:-1, 1:-1] + u_np[1:, 1:-1])
    vc = 0.5 * (v_np[1:-1, :-1] + v_np[1:-1, 1:])
    return u,v,p,x_c,y_c, uc,vc,h,N