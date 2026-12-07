"""Benchmark III: flow over a backward-facing step (Task 7 D).

Domain  Omega = (0, L) x (0, H) minus the solid block [0, Ls] x [0, Hs].
Grid    MAC grid from projection.setup_mac, with one ghost layer around u, v, p.

Index conventions for the padded arrays (N1 = L/h, N2 = H/h):
    p[i, j]  cell centre   ((i - 1/2) h, (j - 1/2) h)   real cells: i = 1..N1, j = 1..N2
    u[i, j]  vertical face (i h,         (j - 1/2) h)   i = 0 is the inlet, i = N1 the outlet
    v[i, j]  horiz. face   ((i - 1/2) h, j h)           j = 0 bottom wall, j = N2 top wall
The solid step occupies the pressure cells p[1..nx_s, 1..ny_s], nx_s = Ls/h, ny_s = Hs/h.

Arrays WITHOUT ghost layer (div, phi, fluid mask) have shape (N1, N2) and are
0-based, so their solid part is [:nx_s, :ny_s].
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu

from projection import bw_bc, conv_terms, div, grad_p, init_bw_step, laplace


# ---------------------------------------------------------------------------
# Pressure-correction Poisson problem on the fluid cells only
# ---------------------------------------------------------------------------
def fluid_mask(N1, N2, nx_s, ny_s):
    """Boolean array of shape (N1, N2): True for fluid cells, False inside the step."""
    fluid = np.ones((N1, N2), dtype=bool)
    fluid[:nx_s, :ny_s] = False
    return fluid


def poisson_bw(fluid):
    """Assemble h^2 * (discrete Laplacian of phi) using only the fluid cells.

    For each fluid cell we look at its four neighbours (W, E, S, N):
      * neighbour is a fluid cell  -> normal 5-point coupling:
            +1 in the neighbour's column, -1 on the diagonal.
      * neighbour is a wall, the step, or the inlet -> homogeneous Neumann
            dphi/dn = 0. With a ghost value phi_ghost = phi this term is
            (phi - phi) = 0, so we simply add nothing.
      * neighbour lies east of the last column (the outlet x = L) -> Dirichlet
            phi = phi_b at the face. Ghost value phi_ghost = 2 phi_b - phi gives
            (phi_ghost - phi) = 2 phi_b - 2 phi: -2 on the diagonal, and
            -2 phi_b moves to the right-hand side (done in poisson_rhs_bw).

    Because of the Dirichlet outlet the matrix is non-singular (no need to fix
    a reference value as for the cavity). The matrix does not depend on dt, so
    we LU-factorise it once here and reuse it every time step.

    Returns (lu, idx) where idx[i, j] is the unknown number of cell (i, j),
    or -1 for solid cells.
    """
    N1, N2 = fluid.shape

    # Number the fluid cells 0, 1, ..., n_fluid - 1. Solid cells get -1.
    idx = -np.ones((N1, N2), dtype=int)
    idx[fluid] = np.arange(fluid.sum())

    # (I, J) = grid indices of all fluid cells, k = their row in the matrix.
    I, J = np.nonzero(fluid)
    k = idx[I, J]

    rows, cols, vals = [], [], []  # off-diagonal entries (COO format)
    diag = np.zeros(k.size)  # diagonal entries, built up neighbour by neighbour

    for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1)):  # W, E, S, N
        In, Jn = I + di, J + dj  # neighbour indices

        # Is the neighbour inside the rectangle AND a fluid cell?
        inside = (In >= 0) & (In < N1) & (Jn >= 0) & (Jn < N2)
        nb_fluid = np.zeros_like(inside)
        nb_fluid[inside] = fluid[In[inside], Jn[inside]]

        # Fluid neighbour: +1 off-diagonal, -1 on the diagonal.
        rows.append(k[nb_fluid])
        cols.append(idx[In[nb_fluid], Jn[nb_fluid]])
        vals.append(np.ones(nb_fluid.sum()))
        diag[nb_fluid] -= 1.0

        # East neighbour outside the domain = outlet: Dirichlet, -2 on the diagonal.
        if di == 1:
            diag[In == N1] -= 2.0

        # All remaining cases (walls, step, inlet) are Neumann: nothing to add.

    # Put the diagonal in as well and build the sparse matrix.
    rows.append(k)
    cols.append(k)
    vals.append(diag)
    n = k.size
    A = coo_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n, n),
    ).tocsc()
    return splu(A), idx


def poisson_rhs_bw(u_star, v_star, h, dt, rho, fluid, phib):
    """Right-hand side of  h^2 lap(phi) = h^2 rho/dt div(u*)  for the fluid cells.

    phib (length N2) is the Dirichlet value of phi at the outlet face; its
    ghost-point contribution 2*phib is moved over to the right-hand side.
    Solid cells are dropped by indexing with the fluid mask.
    """
    b = rho * h**2 / dt * div(u_star, v_star, h)  # shape (N1, N2)
    b[-1, :] -= 2.0 * phib  # last column = cells next to the outlet
    return b[fluid]  # same ordering as idx in poisson_bw


# ---------------------------------------------------------------------------
# One time step of the projection method
# ---------------------------------------------------------------------------
def step_bw(u, v, p, h, dt, nu, rho, geom, lu, fluid, p_out=0.0):
    """Advance (u, v, p) one time step: predict, solve for phi, correct, update p.

    geom holds the data bw_bc needs (Yu, H, Hs, nx_s, ny_s, U_max).
    Also returns (u_star, v_star) so the divergence before projection can be reported.
    """
    bc = dict(Yu=geom["Yu"], H=geom["H"], Hs=geom["Hs"], nx_s=geom["nx_s"],
              ny_s=geom["ny_s"], U_max=geom["U_max"])

    # ---- 1. Prediction, eq. (4.3) with f = 0 -------------------------------
    # u* = u^n - dt (u.grad)u - dt/rho grad p^n + nu dt lap u, on interior faces.
    cu, cv = conv_terms(u, v, h)  # convective terms
    lap_u, lap_v = laplace(u, v, h)  # viscous terms
    px, py = grad_p(p, h)  # old pressure gradient (uses only real cells)
    u_star = u.copy()
    v_star = v.copy()
    u_star[1:-1, 1:-1] = u[1:-1, 1:-1] + dt * (-cu - px[1:-1, 1:-1] / rho + nu * lap_u)
    v_star[1:-1, 1:-1] = v[1:-1, 1:-1] + dt * (-cv - py[1:-1, 1:-1] / rho + nu * lap_v)

    # Impose the velocity BCs on u*: inlet profile, no-slip walls and step,
    # and the approximate outlet condition du/dx = 0 (u*[N1] = u*[N1-1]).
    # Faces inside / on the step are set to 0, so the Poisson problem can use
    # Neumann conditions there.
    bw_bc(u_star, v_star, apply_outlet_u=True, **bc)

    # ---- 2. Pressure correction, eq. (4.5) ---------------------------------
    # The pressure at the outlet face is the mean of the last cell and its ghost.
    # Choosing phi_b = p_out - p^n_b makes p^{n+1} = p_out at x = L.
    # (Since we keep the ghost updated below, phi_b stays ~0 if p starts at p_out.)
    p_b = 0.5 * (p[-2, 1:-1] + p[-1, 1:-1])
    phib = p_out - p_b
    phi = np.zeros(fluid.shape)  # phi = 0 in the solid cells
    phi[fluid] = lu.solve(poisson_rhs_bw(u_star, v_star, h, dt, rho, fluid, phib))

    # ---- 3. Velocity correction, eq. (4.4) ---------------------------------
    # u^{n+1} = u* - dt/rho grad(phi) on all interior faces.
    phix, phiy = grad_p(phi, h)  # shapes (N1-1, N2) and (N1, N2-1)
    u_new = u_star.copy()
    v_new = v_star.copy()
    u_new[1:-1, 1:-1] -= dt / rho * phix
    v_new[1:-1, 1:-1] -= dt / rho * phiy

    # The outlet face must also be corrected: the normal outflow velocity is
    # free to adjust. dphi/dx at x = L uses the ghost 2 phi_b - phi:
    #   (phi_ghost - phi_last) / h = (2 phi_b - 2 phi_last) / h
    u_new[-1, 1:-1] -= dt / rho * (2.0 * phib - 2.0 * phi[-1, :]) / h

    # Faces between fluid and solid picked up a gradient from phi = 0 in the
    # solid; re-applying the BCs resets them to 0 and refreshes the ghost
    # values for the next predictor. apply_outlet_u=False: do NOT overwrite the
    # corrected outlet velocity with du/dx = 0 again.
    bw_bc(u_new, v_new, apply_outlet_u=False, **bc)

    # ---- 4. Pressure update, eq. (4.2) -------------------------------------
    p_new = p.copy()
    p_new[1:-1, 1:-1] += phi
    p_new[1:-1, 1:-1][~fluid] = 0.0  # no pressure inside the step
    # Outlet ghost chosen so that the face value (mean of ghost and last cell) is p_out.
    p_new[-1, 1:-1] = 2.0 * p_out - p_new[-2, 1:-1]

    return u_new, v_new, p_new, u_star, v_star


def time_step(u, v, h, nu, C=0.5):
    """Stable time step, eq. (8.3) plus the forward-Euler/central-convection limit.

    dt = C * min( h/|u|max, h/|v|max, h^2/(4 nu), 2 nu/(|u|max^2 + |v|max^2) )
    Terms with zero velocity are skipped (they would be infinite).
    """
    umax, vmax = np.abs(u).max(), np.abs(v).max()
    cands = [h**2 / (4 * nu)]  # diffusive limit
    if umax > 0:
        cands.append(h / umax)  # convective CFL, x
    if vmax > 0:
        cands.append(h / vmax)  # convective CFL, y
    if umax**2 + vmax**2 > 0:
        cands.append(2 * nu / (umax**2 + vmax**2))  # FE + central differences
    return C * min(cands)


# ---------------------------------------------------------------------------
# Diagnostics (Task D.3)
# ---------------------------------------------------------------------------
def fluxes(u, h):
    """Volume flux per unit depth: Q = sum over the face of u * h, at inlet and outlet."""
    return h * u[0, 1:-1].sum(), h * u[-1, 1:-1].sum()


def max_div(u, v, h, fluid):
    """Maximum absolute discrete divergence over the fluid cells."""
    return np.abs(div(u, v, h)[fluid]).max()


def reattachment_length(u, h, nx_s):
    """Distance from the step (x = Ls) to the reattachment point.

    Uses the near-wall velocity u[:, 1] (first row of cells, y = h/2). Behind the
    step this is negative in the recirculation zone; the reattachment point is
    where it changes sign from - to +, located by linear interpolation.
    Returns None if no negative near-wall velocity (no recirculation) is found.
    """
    x = np.arange(u.shape[0]) * h  # x-coordinates of the u-faces
    uw = u[nx_s + 1 : -1, 1]  # near-wall u downstream of the step
    xw = x[nx_s + 1 : -1]
    neg = np.nonzero(uw < 0)[0]
    if neg.size == 0:
        return None
    # Walk from the first negative value to the first - -> + change.
    for k in range(neg[0], uw.size - 1):
        if uw[k] < 0 <= uw[k + 1]:
            x0 = xw[k] - uw[k] * (xw[k + 1] - xw[k]) / (uw[k + 1] - uw[k])
            return x0 - nx_s * h  # measured from the step face
    return None


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
def bw_solver(L=6.0, H=1.0, Ls=1.0, Hs=0.5, h=0.02, Re=100.0, U_max=1.0, rho=1.0,
              p_out=0.0, t_end=40.0, C=0.5, steady_tol=1e-5, report_every=500,
              verbose=True):
    """Run the backward-facing-step benchmark.

    Reynolds number: Re = U_max * Hs / nu
        U_ref = U_max (inlet centre-line velocity), L_ref = Hs (step height).
    Starts from rest (plus inlet BC) and steps until t_end, or until the solution
    is steady: max|u^{n+1} - u^n| / dt < steady_tol.
    Returns a dict with the final fields and diagnostics.
    """
    nu = U_max * Hs / Re

    # Grid, initial fields (u = v = 0, p = p_out) and BCs from projection.py.
    u, v, p, h, (Xp, Yp), (Xu, Yu), (Xv, Yv) = init_bw_step(
        L, H, Ls, Hs, h=h, p_out=p_out, U_max=U_max
    )
    N1, N2 = round(L / h), round(H / h)  # number of cells in x and y
    nx_s, ny_s = round(Ls / h), round(Hs / h)  # number of cells in the step
    geom = dict(Yu=Yu, H=H, Hs=Hs, nx_s=nx_s, ny_s=ny_s, U_max=U_max)

    # Fluid mask and the (once-factorised) Poisson matrix.
    fluid = fluid_mask(N1, N2, nx_s, ny_s)
    lu, _ = poisson_bw(fluid)

    t, n = 0.0, 0
    history = []
    while t < t_end:
        dt = min(time_step(u, v, h, nu, C), t_end - t)  # don't step past t_end
        u_new, v_new, p, u_star, v_star = step_bw(u, v, p, h, dt, nu, rho, geom, lu, fluid, p_out)

        # Steady-state measure: largest rate of change of the velocity.
        change = max(np.abs(u_new - u).max(), np.abs(v_new - v).max()) / dt
        u, v = u_new, v_new
        t += dt
        n += 1

        # Log every report_every steps (and at the end).
        if n % report_every == 0 or change < steady_tol:
            q_in, q_out = fluxes(u, h)
            rec = dict(n=n, t=t, dt=dt, change=change, q_in=q_in, q_out=q_out,
                       div_star=max_div(u_star, v_star, h, fluid),  # before projection
                       div=max_div(u, v, h, fluid))  # after projection
            history.append(rec)
            if verbose:
                print(f"n={n:6d} t={t:7.3f} dt={dt:.2e} |du/dt|={change:.2e} "
                      f"Qin={q_in:.5f} Qout={q_out:.5f} "
                      f"div*={rec['div_star']:.2e} div={rec['div']:.2e}")
        if change < steady_tol:
            if verbose:
                print(f"Steady state reached at t = {t:.3f} after {n} steps.")
            break

    # Final diagnostics.
    q_in, q_out = fluxes(u, h)
    result = dict(u=u, v=v, p=p, h=h, nu=nu, Re=Re, t=t, steps=n, fluid=fluid,
                  geom=dict(L=L, H=H, Ls=Ls, Hs=Hs, nx_s=nx_s, ny_s=ny_s),
                  q_in=q_in, q_out=q_out, max_div=max_div(u, v, h, fluid),
                  x_r=reattachment_length(u, h, nx_s), history=history)
    if verbose:
        xr = result["x_r"]
        print(f"Re = {Re}, nu = {nu:.4g}, h = {h}")
        print(f"Q_in = {q_in:.6f}, Q_out = {q_out:.6f}, rel. diff = {abs(q_in - q_out) / q_in:.2e}")
        print(f"max |div u| = {result['max_div']:.2e}")
        print("Reattachment length: " + (f"{xr:.3f} ({xr / Hs:.2f} step heights)" if xr else "none"))
    return result


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
def cell_centre_velocity(u, v, fluid):
    """Average the staggered u, v to cell centres; mask the solid cells."""
    uc = 0.5 * (u[:-1, 1:-1] + u[1:, 1:-1])  # mean of west and east face
    vc = 0.5 * (v[1:-1, :-1] + v[1:-1, 1:])  # mean of south and north face
    uc = np.ma.masked_where(~fluid, uc)
    vc = np.ma.masked_where(~fluid, vc)
    return uc, vc


def plot_bw(res, quiver_stride=4, save_prefix=None):
    """Two figures: streamlines, and speed colour map with velocity arrows.

    The dashed vertical line marks the estimated reattachment point.
    If save_prefix is given, saves <prefix>_stream.png and <prefix>_speed.png.
    """
    u, v, h, fluid, g = res["u"], res["v"], res["h"], res["fluid"], res["geom"]
    uc, vc = cell_centre_velocity(u, v, fluid)
    speed = np.ma.sqrt(uc**2 + vc**2)
    N1, N2 = fluid.shape
    xc = (np.arange(N1) + 0.5) * h  # cell-centre coordinates
    yc = (np.arange(N2) + 0.5) * h
    title = f"Backward-facing step, Re = {res['Re']:g}, h = {h:g}"

    def add_step(ax):
        # Grey block for the step, reattachment line, axis setup.
        ax.add_patch(Rectangle((0, 0), g["Ls"], g["Hs"], color="0.6", zorder=3))
        if res["x_r"]:
            ax.axvline(g["Ls"] + res["x_r"], color="k", ls="--", lw=0.8)
        ax.set_xlim(0, g["L"])
        ax.set_ylim(0, g["H"])
        ax.set_aspect("equal")
        ax.set_xlabel("x")
        ax.set_ylabel("y")

    figs = []

    # Streamlines (streamplot wants arrays shaped (ny, nx), hence the transpose).
    fig, ax = plt.subplots(figsize=(12, 2.8))
    ax.streamplot(xc, yc, uc.T, vc.T, density=(4, 1.5), linewidth=0.7, color="C0")
    add_step(ax)
    ax.set_title(title + " - streamlines")
    fig.tight_layout()
    figs.append(fig)

    # Speed |u| as a colour map with every quiver_stride-th arrow on top.
    fig, ax = plt.subplots(figsize=(12, 2.8))
    pc = ax.pcolormesh(xc, yc, speed.T, shading="auto", cmap="viridis")
    s = quiver_stride
    ax.quiver(xc[::s], yc[::s], uc[::s, ::s].T, vc[::s, ::s].T, color="w", scale=25, width=0.0015)
    fig.colorbar(pc, ax=ax, label="|u|")
    add_step(ax)
    ax.set_title(title + " - speed and velocity")
    fig.tight_layout()
    figs.append(fig)

    if save_prefix:
        for name, f in zip(("stream", "speed"), figs):
            f.savefig(f"{save_prefix}_{name}.png", dpi=150)
    return figs


if __name__ == "__main__":
    # Two Reynolds numbers, as asked for in Task D.2.
    for Re in (50, 150):
        res = bw_solver(Re=Re, h=0.02, t_end=60.0)
        plot_bw(res, save_prefix=f"bw_Re{Re}")
    plt.show()
