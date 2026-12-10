import numpy as np
from scipy.sparse.linalg import LinearOperator, cg
from projection import *
from seventytwo import solve_ab
from step_proj import step_proj

nu, rho, f, h, dt = 0.004, 1, (0, 0), 0.1, 0.01
N = round(1 / h)

u, v, p, h, *_ = init_lid_cavity(h)
for i in range(10):
    u, v, p = step_proj(u, v, p, h, dt, nu, rho, f, apply_bc_lid_cavity, U_lid=1)

us, vs = u.copy(), v.copy()
us[1:-1, 1:-1] += dt * (-conv_terms(u, v, h)[0] - grad_p(p, h)[0][1:-1, 1:-1] / rho + nu * laplace(u, v, h)[0])
vs[1:-1, 1:-1] += dt * (-conv_terms(u, v, h)[1] - grad_p(p, h)[1][1:-1, 1:-1] / rho + nu * laplace(u, v, h)[1])
us, vs = apply_bc_lid_cavity(us, vs)
b = rho / dt * div(us, vs, h)
print(f"max|div u*| = {np.abs(div(us, vs, h)).max()}")


def lap(phi):
    g = np.pad(phi, 1, mode="edge")
    return (g[2:, 1:-1] + g[:-2, 1:-1] + g[1:-1, 2:] + g[1:-1, :-2] - 4 * phi) / h**2


def check(name, phi):
    un, vn = us.copy(), vs.copy()
    un[1:-1, 1:-1] -= dt / rho * grad_p(phi, h)[0]
    vn[1:-1, 1:-1] -= dt / rho * grad_p(phi, h)[1]
    print(f"{name}: residual = {np.abs(lap(phi) - b).max():.2e}, max|div u^(n+1)| = {np.abs(div(un, vn, h)).max()}")


check("direct", solve_ab(us, vs, h, dt, rho))

A = LinearOperator((N * N, N * N), matvec=lambda x: lap(x.reshape(N, N)).ravel())
for k in [1, 5, 10, 20, 40]:
    check(f"CG k={k}", cg(A, b.ravel(), rtol=1e-14, maxiter=k)[0].reshape(N, N))
