import numpy as np


# Setup MAC Grid
def setup_mac(L, H, N1, N2):
    h1 = L / N1
    h2 = H / N2
    # Constructing the cell centers and cell faces for the MAC grid.
    # Padding x_c and y_c now. That makes the x and y arrays the same size. The padded points become the ghost points.
    x_c = (np.arange(N1 + 2) - 0.5) * h1  # Cell center in x direction
    y_c = (np.arange(N2 + 2) - 0.5) * h2  # Cell center in y direction
    x_f = (np.arange(N1) + 1) * h1  # Cell face in x direction
    y_f = (np.arange(N2) + 1) * h2  # Cell face in y direction

    # Creating mesh grids for cell centers and faces
    Xp, Yp = np.meshgrid(x_c, y_c, indexing="ij")
    Xu, Yu = np.meshgrid(x_f, y_c, indexing="ij")
    Xv, Yv = np.meshgrid(x_c, y_f, indexing="ij")
    return h1, h2, (Xp, Yp), (Xu, Yu), (Xv, Yv)


# Formula 38 in the report. Steps of 1/2 -> steps of 1 in the code.
def div(u, v, h1, h2):
    return (u[1:, :] - u[:-1, :]) / h1 + (v[:, 1:] - v[:, :-1]) / h2


# Formulas 21 and 22 in the report.
def grad_p(p, h1, h2):
    dp_dx = (p[1:, :] - p[:-1, :]) / h1
    dp_dy = (p[:, 1:] - p[:, :-1]) / h2
    return dp_dx, dp_dy


# Equations 27 and 28 in the report.
def laplace(u, v, h1, h2):
    uxx = (u[2:, :] - 2 * u[1:-1, :] + u[:-2, :]) / h1**2
    uyy = (u[:, 2:] - 2 * u[:, 1:-1] + u[:, :-2]) / h2**2
    vxx = (v[2:, :] - 2 * v[1:-1, :] + v[:-2, :]) / h1**2
    vyy = (v[:, 2:] - 2 * v[:, 1:-1] + v[:, :-2]) / h2**2
    return (uxx + uyy, vxx + vyy)


def conv_terms(u, v, h1, h2):
    v = v[1:-1]
    u = u[1:-1]
    v_avg = 0.25 * (v[1:, 1:] + v[:-1, 1:] + v[1:, :-1] + v[:-1, :-1])
    u_avg = 0.25 * (u[1:, 1:] + u[:-1, 1:] + u[1:, :-1] + u[:-1, :-1])
    conv_u = u[1:,1:]*()+v_avg
    return "conv"
