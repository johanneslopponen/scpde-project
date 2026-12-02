import numpy as np
from projection import *

def step_proj(u, v, p, h, dt, nu, rho,f):
    u_star = u + dt*conv_terms(u,v,h) - dt/rho*grad_p(p,h) + nu*dt*laplace(u,v,h) + dt*f
