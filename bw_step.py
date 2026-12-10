import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu

from projection import bw_bc, conv_terms, div, grad_p, init_bw_step, laplace


def fluid_mask(N1, N2, nx_s, ny_s):
    fluid = np.ones((N1, N2), dtype=bool)
    fluid[:nx_s, :ny_s] = False
    return fluid


def poisson_bw(fluid):
    N1, N2 = fluid.shape

    idx = -np.ones((N1, N2), dtype=int)
    idx[fluid] = np.arange(fluid.sum())

    I, J = np.nonzero(fluid)
    k = idx[I, J]

    rows, cols, vals = [], [], []
    diag = np.zeros(k.size)

    for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        In, Jn = I + di, J + dj

        inside = (In >= 0) & (In < N1) & (Jn >= 0) & (Jn < N2)
        nb_fluid = np.zeros_like(inside)
        nb_fluid[inside] = fluid[In[inside], Jn[inside]]

        rows.append(k[nb_fluid])
        cols.append(idx[In[nb_fluid], Jn[nb_fluid]])
        vals.append(np.ones(nb_fluid.sum()))
        diag[nb_fluid] -= 1.0

        if di == 1:
            diag[In == N1] -= 2.0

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
    b = rho * h**2 / dt * div(u_star, v_star, h)
    b[-1, :] -= 2.0 * phib
    return b[fluid]


def step_bw(u, v, p, h, dt, nu, rho, geom, lu, fluid, p_out=0.0):
    bc = {
        "Yu": geom["Yu"],
        "H": geom["H"],
        "Hs": geom["Hs"],
        "nx_s": geom["nx_s"],
        "ny_s": geom["ny_s"],
        "U_max": geom["U_max"],
    }

    cu, cv = conv_terms(u, v, h)
    lap_u, lap_v = laplace(u, v, h)
    px, py = grad_p(p, h)
    u_star = u.copy()
    v_star = v.copy()
    u_star[1:-1, 1:-1] = u[1:-1, 1:-1] + dt * (-cu - px[1:-1, 1:-1] / rho + nu * lap_u)
    v_star[1:-1, 1:-1] = v[1:-1, 1:-1] + dt * (-cv - py[1:-1, 1:-1] / rho + nu * lap_v)

    bw_bc(u_star, v_star, apply_outlet_u=True, **bc)

    p_b = 0.5 * (p[-2, 1:-1] + p[-1, 1:-1])
    phib = p_out - p_b
    phi = np.zeros(fluid.shape)
    phi[fluid] = lu.solve(poisson_rhs_bw(u_star, v_star, h, dt, rho, fluid, phib))

    phix, phiy = grad_p(phi, h)
    u_new = u_star.copy()
    v_new = v_star.copy()
    u_new[1:-1, 1:-1] -= dt / rho * phix
    v_new[1:-1, 1:-1] -= dt / rho * phiy

    u_new[-1, 1:-1] -= dt / rho * (2.0 * phib - 2.0 * phi[-1, :]) / h

    bw_bc(u_new, v_new, apply_outlet_u=False, **bc)

    p_new = p.copy()
    p_new[1:-1, 1:-1] += phi
    p_new[1:-1, 1:-1][~fluid] = 0.0
    p_new[-1, 1:-1] = 2.0 * p_out - p_new[-2, 1:-1]

    return u_new, v_new, p_new, u_star, v_star


def time_step(u, v, h, nu, C=0.5):
    umax, vmax = np.abs(u).max(), np.abs(v).max()
    cands = [h**2 / (4 * nu)]
    if umax > 0:
        cands.append(h / umax)
    if vmax > 0:
        cands.append(h / vmax)
    if umax**2 + vmax**2 > 0:
        cands.append(2 * nu / (umax**2 + vmax**2))
    return C * min(cands)


def fluxes(u, h):
    return h * u[0, 1:-1].sum(), h * u[-1, 1:-1].sum()


def max_div(u, v, h, fluid):
    return np.abs(div(u, v, h)[fluid]).max()


def reattachment_length(u, h, nx_s):
    x = np.arange(u.shape[0]) * h
    uw = u[nx_s + 1 : -1, 1]
    xw = x[nx_s + 1 : -1]
    neg = np.nonzero(uw < 0)[0]
    if neg.size == 0:
        return None
    for k in range(neg[0], uw.size - 1):
        if uw[k] < 0 <= uw[k + 1]:
            x0 = xw[k] - uw[k] * (xw[k + 1] - xw[k]) / (uw[k + 1] - uw[k])
            return x0 - nx_s * h
    return None


def bw_solver(
    L=6.0,
    H=1.0,
    Ls=1.0,
    Hs=0.5,
    h=0.02,
    Re=100.0,
    U_max=1.0,
    rho=1.0,
    p_out=0.0,
    t_end=40.0,
    C=0.5,
    steady_tol=1e-5,
    report_every=500,
    verbose=True,
):
    nu = U_max * Hs / Re

    u, v, p, h, (_Xp, _Yp), (_Xu, Yu), (_Xv, _Yv) = init_bw_step(
        L, H, Ls, Hs, h=h, p_out=p_out, U_max=U_max
    )
    N1, N2 = round(L / h), round(H / h)
    nx_s, ny_s = round(Ls / h), round(Hs / h)
    geom = {"Yu": Yu, "H": H, "Hs": Hs, "nx_s": nx_s, "ny_s": ny_s, "U_max": U_max}

    fluid = fluid_mask(N1, N2, nx_s, ny_s)
    lu, _ = poisson_bw(fluid)

    t, n = 0.0, 0
    history = []
    while t < t_end:
        dt = min(time_step(u, v, h, nu, C), t_end - t)
        u_new, v_new, p, u_star, v_star = step_bw(
            u, v, p, h, dt, nu, rho, geom, lu, fluid, p_out
        )

        change = max(np.abs(u_new - u).max(), np.abs(v_new - v).max()) / dt
        u, v = u_new, v_new
        t += dt
        n += 1

        if n % report_every == 0 or change < steady_tol:
            q_in, q_out = fluxes(u, h)
            rec = {
                "n": n,
                "t": t,
                "dt": dt,
                "change": change,
                "q_in": q_in,
                "q_out": q_out,
                "div_star": max_div(u_star, v_star, h, fluid),
                "div": max_div(u, v, h, fluid),
            }
            history.append(rec)
            if verbose:
                print(
                    f"n={n:6d} t={t:7.3f} dt={dt:.2e} |du/dt|={change:.2e} "
                    f"Qin={q_in:.5f} Qout={q_out:.5f} "
                    f"div*={rec['div_star']:.2e} div={rec['div']:.2e}"
                )
        if change < steady_tol:
            if verbose:
                print(f"Steady state reached at t = {t:.3f} after {n} steps.")
            break

    q_in, q_out = fluxes(u, h)
    result = {
        "u": u,
        "v": v,
        "p": p,
        "h": h,
        "nu": nu,
        "Re": Re,
        "t": t,
        "steps": n,
        "fluid": fluid,
        "geom": {"L": L, "H": H, "Ls": Ls, "Hs": Hs, "nx_s": nx_s, "ny_s": ny_s},
        "q_in": q_in,
        "q_out": q_out,
        "max_div": max_div(u, v, h, fluid),
        "x_r": reattachment_length(u, h, nx_s),
        "history": history,
    }
    if verbose:
        xr = result["x_r"]
        print(f"Re = {Re}, nu = {nu:.4g}, h = {h}")
        print(
            f"Q_in = {q_in:.6f}, Q_out = {q_out:.6f}, rel. diff = {abs(q_in - q_out) / q_in:.2e}"
        )
        print(f"max |div u| = {result['max_div']:.2e}")
        print(
            "Reattachment length: "
            + (f"{xr:.3f} ({xr / Hs:.2f} step heights)" if xr else "none")
        )
    return result


def cell_centre_velocity(u, v, fluid):
    uc = 0.5 * (u[:-1, 1:-1] + u[1:, 1:-1])
    vc = 0.5 * (v[1:-1, :-1] + v[1:-1, 1:])
    uc = np.ma.masked_where(~fluid, uc)
    vc = np.ma.masked_where(~fluid, vc)
    return uc, vc


def plot_bw(res, quiver_stride=4, save_prefix=None):
    u, v, h, fluid, g = res["u"], res["v"], res["h"], res["fluid"], res["geom"]
    uc, vc = cell_centre_velocity(u, v, fluid)
    speed = np.ma.sqrt(uc**2 + vc**2)
    N1, N2 = fluid.shape
    xc = (np.arange(N1) + 0.5) * h
    yc = (np.arange(N2) + 0.5) * h
    title = f"Backward-facing step, Re = {res['Re']:g}, h = {h:g}"

    def add_step(ax):
        ax.add_patch(Rectangle((0, 0), g["Ls"], g["Hs"], color="0.6", zorder=3))
        if res["x_r"]:
            ax.axvline(g["Ls"] + res["x_r"], color="k", ls="--", lw=0.8)
        ax.set_xlim(0, g["L"])
        ax.set_ylim(0, g["H"])
        ax.set_aspect("equal")
        ax.set_xlabel("x")
        ax.set_ylabel("y")

    figs = []

    fig, ax = plt.subplots(figsize=(12, 2.8))
    ax.streamplot(xc, yc, uc.T, vc.T, density=(4, 1.5), linewidth=0.7, color="C0")
    add_step(ax)
    ax.set_title(title + " - streamlines")
    fig.tight_layout()
    figs.append(fig)

    fig, ax = plt.subplots(figsize=(12, 2.8))
    pc = ax.pcolormesh(xc, yc, speed.T, shading="auto", cmap="viridis")
    s = quiver_stride
    ax.quiver(
        xc[::s],
        yc[::s],
        uc[::s, ::s].T,
        vc[::s, ::s].T,
        color="w",
        scale=25,
        width=0.0015,
    )
    fig.colorbar(pc, ax=ax, label="|u|")
    add_step(ax)
    ax.set_title(title + " - speed and velocity")
    fig.tight_layout()
    figs.append(fig)

    if save_prefix:
        for name, f in zip(("stream", "speed"), figs):
            f.savefig(f"{save_prefix}_{name}.png", dpi=300)
    return figs


if __name__ == "__main__":
    for Re in (50, 150, 200):
        res = bw_solver(Re=Re, h=0.02, t_end=60.0)
        plot_bw(res, save_prefix=f"bw_Re{Re}")
    plt.show()
