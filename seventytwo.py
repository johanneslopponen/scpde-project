import numpy as np
from scipy.sparse import diags, eye, kron
from scipy.sparse.linalg import splu

from projection import *


def poisson_A(N1, N2, outlet=False):
    dx = -2 * np.ones(N1)
    dx[0] = -1
    dx[-1] = -1
    if outlet:
        dx[-1] = -3

    Tx = diags([np.ones(N1 - 1), dx, np.ones(N1 - 1)], [-1, 0, 1], format="csc")

    dy = -2 * np.ones(N2)
    dy[0] = -1
    dy[-1] = -1
    Ty = diags([np.ones(N2 - 1), dy, np.ones(N2 - 1)], [-1, 0, 1], format="csc")

    A = kron(eye(N2), Tx) + kron(Ty, eye(N1))

    if not outlet:
        A = A.tolil()
        A[0, :] = 0
        A[0, 0] = 1

    return A.tocsc()


def poisson_b(us, vs, rho, h, dt, phib=None):
    b = rho * h**2 * 1 / dt * div(us, vs, h)
    if phib is not None:
        b[-1, :] -= 2 * phib

    return b


def solve_ab(u, v, h, dt, rho, phib=None):
    outlet = phib is not None
    b = poisson_b(u, v, rho, h, dt, phib)
    N1, N2 = b.shape
    A = poisson_A(N1, N2, outlet=outlet)
    lu = splu(A)
    b_vec = b.ravel(order="F")
    if not outlet:
        b_vec[0] = 0.0
    phi_vec = lu.solve(b_vec)
    phi = phi_vec.reshape((N1, N2), order="F")
    return phi
