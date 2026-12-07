import numpy as np


def setup_mac(L, H, h):
    """Set up the MAC Grid based on it's dimensions and number of cells in each direction."""
    N1 = round(L / h)
    N2 = round(H / h)
    if not (np.isclose(N1 * h, L) and np.isclose(N2 * h, H)):
        raise ValueError(f"L={L} and H={H} must be integer multiples of h={h}.")
    # Constructing the cell centers and cell faces for the MAC grid.
    # Padding x_c and y_c now. That makes the x and y arrays the same size. The padded points become the ghost points.
    x_c = (np.arange(N1 + 2) - 0.5) * h  # Cell center in x direction
    y_c = (np.arange(N2 + 2) - 0.5) * h  # Cell center in y direction
    x_f = (np.arange(N1 + 1)) * h  # Cell face in x direction
    y_f = (np.arange(N2 + 1)) * h  # Cell face in y direction

    # Creating mesh grids for cell centers and faces
    Xp, Yp = np.meshgrid(x_c, y_c, indexing="ij")
    Xu, Yu = np.meshgrid(x_f, y_c, indexing="ij")
    Xv, Yv = np.meshgrid(x_c, y_f, indexing="ij")
    return h, (Xp, Yp), (Xu, Yu), (Xv, Yv)


# Formula 38 in the report. Steps of 1/2 -> steps of 1 in the code.
def div(u, v, h):
    """Take the discrete divergence of the velocity vector U on the MAC grid."""
    u = u[:, 1:-1]  # Remove ghost cells
    v = v[1:-1, :]  # Remove ghost cells
    return (u[1:, :] - u[:-1, :]) / h + (v[:, 1:] - v[:, :-1]) / h


# Formulas 21 and 22 in the report.
def grad_p(p, h):
    dp_dx = (p[1:, :] - p[:-1, :]) / h
    dp_dy = (p[:, 1:] - p[:, :-1]) / h
    return dp_dx, dp_dy


# Equations 27 and 28 in the report.
def laplace(u, v, h):
    uxx = (u[2:, 1:-1] - 2 * u[1:-1, 1:-1] + u[:-2, 1:-1]) / h**2
    uyy = (u[1:-1, 2:] - 2 * u[1:-1, 1:-1] + u[1:-1, :-2]) / h**2
    vxx = (v[2:, 1:-1] - 2 * v[1:-1, 1:-1] + v[:-2, 1:-1]) / h**2
    vyy = (v[1:-1, 2:] - 2 * v[1:-1, 1:-1] + v[1:-1, :-2]) / h**2
    return uxx + uyy, vxx + vyy


# Equations 29–36 in the report.
def conv_terms(u, v, h):
    # 4-point averages at interior u-nodes (N1 - 1, N2) and interior v-nodes (N1, N2 - 1)
    v_avg = 0.25 * (v[1:-2, :-1] + v[2:-1, :-1] + v[1:-2, 1:] + v[2:-1, 1:])
    u_avg = 0.25 * (u[:-1, 1:-2] + u[1:, 1:-2] + u[:-1, 2:-1] + u[1:, 2:-1])

    du_dx = (u[2:, 1:-1] - u[:-2, 1:-1]) / (2 * h)
    du_dy = (u[1:-1, 2:] - u[1:-1, :-2]) / (2 * h)
    conv_u = u[1:-1, 1:-1] * du_dx + v_avg * du_dy

    dv_dx = (v[2:, 1:-1] - v[:-2, 1:-1]) / (2 * h)
    dv_dy = (v[1:-1, 2:] - v[1:-1, :-2]) / (2 * h)
    conv_v = u_avg * dv_dx + v[1:-1, 1:-1] * dv_dy

    return conv_u, conv_v


def apply_bc_lid_cavity(u, v, U_lid=1.0):
    """Applies the boundary conditions for a lid-driven cavity."""
    u[0, :] = 0.0  # Left wall  (x = 0)
    u[-1, :] = 0.0  # Right wall (x = 1)
    v[:, 0] = 0.0  # Bottom wall (y = 0)
    v[:, -1] = 0.0  # Top lid     (y = 1)

    # Ghost cells
    u[1:-1, 0] = -u[1:-1, 1]  # Bottom wall: u = 0
    u[1:-1, -1] = 2.0 * U_lid - u[1:-1, -2]  # Top lid:     u = U_lid
    v[0, 1:-1] = -v[1, 1:-1]  # Left wall:   v = 0
    v[-1, 1:-1] = -v[-2, 1:-1]  # Right wall:  v = 0
    return u, v


def init_lid_cavity(h=0.01, U_lid=1.0):
    """Initializes the benchmark problem consisting of a lid-driven cavity."""
    h, (Xp, Yp), (Xu, Yu), (Xv, Yv) = setup_mac(1.0, 1.0, h)

    # Here we write the function we want to use to initialize the velocity and pressure fields.
    u = np.zeros_like(Xu)  # shape (N1 + 1, N2 + 2)
    v = np.zeros_like(Xv)  # shape (N1 + 2, N2 + 1)
    p = np.zeros_like(Xp)  # shape (N1 + 2, N2 + 2)

    apply_bc_lid_cavity(u, v, U_lid)
    return u, v, p, h, (Xp, Yp), (Xu, Yu), (Xv, Yv)


def channel_bc(u, v, Yu, H, U_max=1.0, apply_outlet_u=True):
    """Applies the boundary conditions for a straight channel with a parabolic flow profile."""
    y_in = Yu[0, 1:-1]
    u[0, 1:-1] = 4.0 * U_max * (y_in / H) * (1.0 - y_in / H)
    if apply_outlet_u:
        u[-1, 1:-1] = u[-2, 1:-1]
    v[:, 0] = 0.0
    v[:, -1] = 0.0
    # Ghost cells
    u[1:-1, 0] = -u[1:-1, 1]
    u[1:-1, -1] = -u[1:-1, -2]
    v[0, 1:-1] = -v[1, 1:-1]
    v[-1, 1:-1] = v[-2, 1:-1]
    return u, v


def init_channel(L, H, h=0.01, p_out=0.0, U_max=1.0):
    """Initializes the benchmark problem consiting of a straight channel with a parabolic flow profile."""
    h, (Xp, Yp), (Xu, Yu), (Xv, Yv) = setup_mac(L, H, h)
    u = np.zeros_like(Xu)
    v = np.zeros_like(Xv)
    p = np.full_like(Xp, p_out, dtype=float)
    channel_bc(u, v, Yu, H, U_max, apply_outlet_u=True)
    return u, v, p, h, (Xp, Yp), (Xu, Yu), (Xv, Yv)


def bw_bc(u, v, Yu, H, Hs, nx_s, ny_s, U_max=1.0, apply_outlet_u=True):
    """Applies the boundary conditions for a backward facing step."""
    y_in = Yu[0, 1:-1]
    H_in = H - Hs
    eta = (y_in - Hs) / H_in
    u[0, 1:-1] = np.where(y_in > Hs, 4.0 * U_max * eta * (1.0 - eta), 0.0)

    if apply_outlet_u:
        u[-1, 1:-1] = u[-2, 1:-1]  # Outlet velocity
    v[:, 0] = 0.0  # Bottom wall
    v[:, -1] = 0.0  # Top wall
    # Ghost cells
    u[1:-1, 0] = -u[1:-1, 1]
    u[1:-1, -1] = -u[1:-1, -2]
    v[0, 1:-1] = -v[1, 1:-1]
    v[-1, 1:-1] = v[-2, 1:-1]

    # Treat the step
    u[: nx_s + 1, : ny_s + 1] = 0.0
    v[: nx_s + 1, : ny_s + 1] = 0.0
    u[1:nx_s, ny_s] = -u[1:nx_s, ny_s + 1]  # Step top
    v[nx_s, 1:ny_s] = -v[nx_s + 1, 1:ny_s]  # Step face
    return u, v


def init_bw_step(L, H, Ls, Hs, h=0.01, p_out=0.0, U_max=1.0):
    """Initializes the benchmark problem consisting of a backward facing step."""
    if not (np.isclose(round(Ls / h) * h, Ls) and np.isclose(round(Hs / h) * h, Hs)):
        raise ValueError(f"Ls={Ls} and Hs={Hs} must be integer multiples of h={h}.")
    h, (Xp, Yp), (Xu, Yu), (Xv, Yv) = setup_mac(L, H, h)
    u = np.zeros_like(Xu)
    v = np.zeros_like(Xv)
    p = np.full_like(Xp, p_out, dtype=float)
    nx_s = round(Ls / h)
    ny_s = round(Hs / h)
    bw_bc(u, v, Yu, H, Hs, nx_s=nx_s, ny_s=ny_s, U_max=U_max)
    return u, v, p, h, (Xp, Yp), (Xu, Yu), (Xv, Yv)
