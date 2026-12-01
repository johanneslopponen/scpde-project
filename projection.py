import numpy as np

""" Set up the MAC Grid based on it's dimensions and number of cells in each direction. """


def setup_mac(L, H, N1, N2):
    h1 = L / N1
    h2 = H / N2
    # Constructing the cell centers and cell faces for the MAC grid.
    # Padding x_c and y_c now. That makes the x and y arrays the same size. The padded points become the ghost points.
    x_c = (np.arange(N1 + 2) - 0.5) * h1  # Cell center in x direction
    y_c = (np.arange(N2 + 2) - 0.5) * h2  # Cell center in y direction
    x_f = (np.arange(N1 + 1)) * h1  # Cell face in x direction
    y_f = (np.arange(N2 + 1)) * h2  # Cell face in y direction

    # Creating mesh grids for cell centers and faces
    Xp, Yp = np.meshgrid(x_c, y_c, indexing="ij")
    Xu, Yu = np.meshgrid(x_f, y_c, indexing="ij")
    Xv, Yv = np.meshgrid(x_c, y_f, indexing="ij")
    return h1, h2, (Xp, Yp), (Xu, Yu), (Xv, Yv)


# Formula 38 in the report. Steps of 1/2 -> steps of 1 in the code.
def div(u, v, h1, h2):
    u = u[:, 1:-1]  # Remove ghost cells
    v = v[1:-1, :]  # Remove ghost cells
    return (u[1:, :] - u[:-1, :]) / h1 + (v[:, 1:] - v[:, :-1]) / h2


# Formulas 21 and 22 in the report.
def grad_p(p, h1, h2):
    dp_dx = (p[1:, :] - p[:-1, :]) / h1
    dp_dy = (p[:, 1:] - p[:, :-1]) / h2
    return dp_dx, dp_dy


# Equations 27 and 28 in the report.
def laplace(u, v, h1, h2):
    uxx = (u[2:, 1:-1] - 2 * u[1:-1, 1:-1] + u[:-2, 1:-1]) / h1**2
    uyy = (u[1:-1, 2:] - 2 * u[1:-1, 1:-1] + u[1:-1, :-2]) / h2**2
    vxx = (v[2:, 1:-1] - 2 * v[1:-1, 1:-1] + v[:-2, 1:-1]) / h1**2
    vyy = (v[1:-1, 2:] - 2 * v[1:-1, 1:-1] + v[1:-1, :-2]) / h2**2
    return uxx + uyy, vxx + vyy


# Equations 29–36 in the report.
def conv_terms(u, v, h1, h2):
    # 4-point averages at interior u-nodes (N1 - 1, N2) and interior v-nodes (N1, N2 - 1)
    v_avg = 0.25 * (v[1:-2, :-1] + v[2:-1, :-1] + v[1:-2, 1:] + v[2:-1, 1:])
    u_avg = 0.25 * (u[:-1, 1:-2] + u[1:, 1:-2] + u[:-1, 2:-1] + u[1:, 2:-1])

    du_dx = (u[2:, 1:-1] - u[:-2, 1:-1]) / (2 * h1)
    du_dy = (u[1:-1, 2:] - u[1:-1, :-2]) / (2 * h2)
    conv_u = u[1:-1, 1:-1] * du_dx + v_avg * du_dy

    dv_dx = (v[2:, 1:-1] - v[:-2, 1:-1]) / (2 * h1)
    dv_dy = (v[1:-1, 2:] - v[1:-1, :-2]) / (2 * h2)
    conv_v = u_avg * dv_dx + v[1:-1, 1:-1] * dv_dy

    return conv_u, conv_v


def apply_bc_lid_cavity(u, v, U_lid=1.0):
    # --- Normal components (directly on the boundary faces) ---
    u[0, :] = 0.0  # Left wall  (x = 0)
    u[-1, :] = 0.0  # Right wall (x = 1)
    v[:, 0] = 0.0  # Bottom wall (y = 0)
    v[:, -1] = 0.0  # Top lid     (y = 1)

    # --- Tangential components (ghost cells, average at wall = g) ---
    u[1:-1, 0] = -u[1:-1, 1]  # Bottom wall: u = 0
    u[1:-1, -1] = 2.0 * U_lid - u[1:-1, -2]  # Top lid:     u = U_lid
    v[0, 1:-1] = -v[1, 1:-1]  # Left wall:   v = 0
    v[-1, 1:-1] = -v[-2, 1:-1]  # Right wall:  v = 0
    return u, v


def init_lid_cavity(N1, N2, U_lid=1.0):
    h1, h2, (Xp, Yp), (Xu, Yu), (Xv, Yv) = setup_mac(1.0, 1.0, N1, N2)

    u = np.zeros_like(Xu)  # shape (N1 + 1, N2 + 2)
    v = np.zeros_like(Xv)  # shape (N1 + 2, N2 + 1)
    p = np.zeros_like(Xp)  # shape (N1 + 2, N2 + 2)

    apply_bc_lid_cavity(u, v, U_lid)
    return u, v, p, h1, h2, (Xp, Yp), (Xu, Yu), (Xv, Yv)


lid = init_lid_cavity(100, 100)
print(div(lid[0], lid[1], lid[3], lid[4]))
print(laplace(lid[0], lid[1], lid[3], lid[4]))
print(grad_p(lid[2], lid[3], lid[4]))
print(conv_terms(lid[0], lid[1], lid[3], lid[4]))
