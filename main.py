import numpy as np
from scipy.sparse import lil_matrix, linalg
import matplotlib.pyplot as plt

def MAC_grid(L, H, N1, N2):
    
    # Mesh sizes
    h1 = L / N1
    h2 = H / N2

    # Cell-face coordinates
    xf = np.linspace(0, L, N1 + 1)
    yf = np.linspace(0, H, N2 + 1)

    # Cell-center coordinates
    xc = (xf[:-1] + xf[1:]) / 2
    yc = (yf[:-1] + yf[1:]) / 2

    # Pressure grid (cell centers)
    Xp, Yp = np.meshgrid(xc, yc, indexing='ij')

    # Horizontal velocity grid (vertical faces)
    Xu, Yu = np.meshgrid(xf, yc, indexing='ij')

    # Vertical velocity grid (horizontal faces)
    Xv, Yv = np.meshgrid(xc, yf, indexing='ij')

    return h1, h2, Xp, Yp, Xu, Yu, Xv, Yv

def pressure_gradient(p, h1, h2):
    
    px = (p[1:, :] - p[:-1, :]) / h1
    py = (p[:, 1:] - p[:, :-1]) / h2
    
    return px, py

def laplacian(u, v, ug, vg, h1, h2):
    
    # Horizontal velocity
    uxx = (u[2:, :] - 2*u[1:-1, :] + u[:-2, :]) / h1**2
    uyy = (ug[1:-1, 2:] - 2*ug[1:-1, 1:-1] + ug[1:-1, :-2]) / h2**2

    # Vertical velocity
    vxx = (vg[2:, 1:-1] - 2*vg[1:-1, 1:-1] + vg[:-2, 1:-1]) / h1**2
    vyy = (v[:, 2:] - 2*v[:, 1:-1] + v[:, :-2]) / h2**2

    return uxx + uyy, vxx + vyy

def convection(u, v, ug, vg, h1, h2):
    
    # Derivatives of u at interior u-locations
    ux = (u[2:, :] - u[:-2, :]) / (2*h1)
    uy = (ug[1:-1, 2:] - ug[1:-1, :-2]) / (2*h2)

    # Interpolate v to u-locations
    v_at_uloc = 0.25 * (v[:-1, :-1] + v[:-1, 1:] + v[1:, :-1] + v[1:, 1:])
    Cu = u[1:-1, :] * ux + v_at_uloc * uy
    
    # Derivatives of v at interior v-locations
    vx = (vg[2:, 1:-1] - vg[:-2, 1:-1]) / (2*h1)
    vy = (v[:, 2:] - v[:, :-2]) / (2*h2)
    
    # Interpolate u to v-locations
    u_at_vloc = 0.25 * (u[:-1, :-1] + u[1:, :-1] + u[:-1, 1:] + u[1:, 1:])
    Cv = u_at_vloc * vx + v[:, 1:-1] * vy

    return Cu, Cv

def divergence(u, v, h1, h2):

    ux = (u[1:, :] - u[:-1, :]) / h1
    vy = (v[:, 1:] - v[:, :-1]) / h2

    return ux + vy    

def velocity_BC(u, v, H, U, problem, predictor = False):
    
    N2 = u.shape[1]

    # Normal velocity at bottom and top walls
    v[:, 0] = 0.0
    v[:, -1] = 0.0

    if problem == 'cavity':

        # Stationary left and right walls
        u[0, :] = 0.0
        u[-1, :] = 0.0

    elif problem == 'channel':
        
        # Parabolic inlet velocity
        y = (np.arange(N2) + 0.5) * H / N2
        u[0, :] = 4 * U * (y / H) * (1 - y / H)

        # Approximate outlet condition, imposed only during prediction
        if predictor:
            u[-1, :] = u[-2, :]


def ghost_values(u, v, U, problem):
    
    N1 = v.shape[0]
    N2 = u.shape[1]
    
    # Add ghost layers in the y-direction for u
    ug = np.zeros((N1 + 1, N2 + 2))
    ug[:, 1:-1] = u
    
    # Add ghost layers in the x-direction for v
    vg = np.zeros((N1 + 2, N2 + 1))
    vg[1:-1, :] = v
    
    # Bottom wall: u = 0
    ug[:, 0] = -u[:, 0]
    
    # Left wall or inlet: v = 0
    vg[0, :] = -v[0, :]
    
    if problem == 'cavity':
    
        # Moving top wall: u = U
        ug[:, -1] = 2 * U - u[:, -1]
        
        # Stationary right wall: v = 0
        vg[-1, :] = -v[-1, :]
    
    elif problem == 'channel':
    
        # Stationary top wall: u = 0
        ug[:, -1] = -u[:, -1]
        
        # Outlet: dv/dx = 0
        vg[-1, :] = v[-1, :]
    
    return ug, vg

def prediction_step(u, v, p, h1, h2, H, U, rho, nu, dt, problem):

    N1, N2 = p.shape

    # -------------------------------------------------
    # Step 1: Evaluate spatial differential operators
    # -------------------------------------------------

    ug, vg = ghost_values(u, v, U, problem)
    Cu, Cv = convection(u, v, ug, vg, h1, h2)
    Lu, Lv = laplacian(u, v, ug, vg, h1, h2)
    px, py = pressure_gradient(p, h1, h2)

    # -------------------------------------------------
    # Step 2: Prediction
    # -------------------------------------------------
    
    us = u.copy()
    vs = v.copy()

    us[1:-1, :] = u[1:-1, :] + dt * (-Cu - px/rho + nu*Lu)
    vs[:, 1:-1] = v[:, 1:-1] + dt * (-Cv - py/rho + nu*Lv)

    # Impose boundary conditions on predicted velocities
    velocity_BC(us, vs, H, U, problem, predictor = True)

    return us, vs

def Poisson_matrix(N1, N2, h1, h2, problem):

    N = N1 * N2
    
    # Sparse format for A
    A = lil_matrix((N, N))
    
    ax = 1 / h1**2
    ay = 1 / h2**2
    
    for j in range(N2):
        for i in range(N1):
            k = i + N1*j
            # West neighbor
            if i > 0:
                A[k, k-1] = ax
                A[k, k] -= ax
            # East neighbor
            if i < N1-1:
                A[k, k+1] = ax
                A[k, k] -= ax
            elif problem == 'channel':
                # Dirichlet condition: phi = 0 at outlet
                A[k, k] -= 2*ax
            # South neighbor
            if j > 0:
                A[k, k-N1] = ay
                A[k, k] -= ay
            # North neighbor
            if j < N2-1:
                A[k, k+N1] = ay
                A[k, k] -= ay
    
    # Remove the constant null space for the cavity
    if problem == 'cavity':
        A[0, :] = 0.0
        A[0, 0] = 1.0
    
    # convert A to csc format and return it
    return A.tocsc()

def projection_step(us, vs, p, h1, h2, H, U, rho, nu, dt, A, problem):
    
    N1, N2 = p.shape
    
    # Divergence before projection
    div_star = divergence(us, vs, h1, h2)
    
    # -------------------------------------------------
    # Solving Poisson equation
    # -------------------------------------------------
    
    b = (rho/dt) * div_star
    
    # Convert the 2D array to a vector
    rhs = b.flatten(order='F')
    
    # Pressure reference for pure Neumann conditions
    if problem == 'cavity':
        rhs[0] = 0.0
    
    # Solve the Poisson equation
    phi = linalg.spsolve(A,rhs)
    
    # Convert the solution back to a 2D array
    phi = phi.reshape((N1, N2), order='F')
    
    # -------------------------------------------------
    # Velocity correction
    # -------------------------------------------------
    
    phix, phiy = pressure_gradient(phi, h1, h2)
    un = us.copy()
    vn = vs.copy()
    un[1:-1, :] = us[1:-1, :] - (dt/rho)*phix
    vn[:, 1:-1] = vs[:, 1:-1] - (dt/rho)*phiy
    
    # Correct the outlet normal velocity
    if problem == 'channel':
        un[-1, :] = us[-1, :] + (2*dt/(rho*h1)) * phi[-1, :]
    
    # Preserve prescribed normal velocities
    velocity_BC(un, vn, H, U, problem, predictor = False)
    
    # -------------------------------------------------
    # Pressure update
    # -------------------------------------------------
    pout = 1
    pn = p + phi
    if problem == 'channel':
        pn[-1,:] = pout
    
    # Divergence after projection
    div_new = divergence(un, vn, h1, h2)
    
    return un, vn, pn, div_star, div_new

def time_step(u, v, h1, h2, nu, C = 0.5):
    
    umax = np.max(np.abs(u))
    vmax = np.max(np.abs(v))
    
    # Convective restriction
    speed = umax/h1 + vmax/h2
    
    dt_conv = 1/speed if speed > 0 else np.inf
    
    # Diffusive restriction
    dt_diff = 1 / (2*nu*(1/h1**2 + 1/h2**2))
    
    # Additional convection-diffusion restriction
    speed2 = umax**2 + vmax**2
    
    dt_cd = 2*nu/speed2 if speed2 > 0 else np.inf
    
    dt = C * min(dt_conv, dt_diff, dt_cd)
    return dt    
# ### C. Benchmark II: Channel flow

# L = 4
# H = 1
# Umax = 5
# nu = 0.01
# N1 = 50
# N2 = 50
# pout = 1
# rho = 1

# (h1, h2, Xp, Yp, Xu, Yu, Xv, Yv) = MAC_grid(L, H, N1, N2)
# u = np.zeros((N1+1,N2))
# v = np.zeros((N1,N2+1))
# p = np.zeros((N1,N2))
# p[:,-1] = pout

# def solve_poisson(rhs, A):
#     return linalg.spsolve(A,rhs)
# def steady_state(u, un, v, vn, dt, Umax, H):
#     return H/(dt*Umax**2)*max(np.max(np.abs(un-u)), np.max(np.abs(vn-v)))
    

# velocity_BC(u,v,H,Umax,'channel')
# A = Poisson_matrix(N1,N2,h1,h2,'channel')
# t = 0
# E = 1

# while E > 0.3:
#     dt = time_step(u,v,h1,h2,nu) # 1. Time step
#     (us, vs) = prediction_step(u,v,p,h1,h2,H,Umax,rho,nu,dt,'channel') # 2. Prediction
#     (un, vn, pn, div_star, div_new) = projection_step(us,vs,p,h1,h2,H,Umax,rho,nu,dt,A,solve_poisson,'channel') # 3. and 4. 

#     # Verification
#     e_star = np.max(np.abs(div_star))
#     e_new = np.max(np.abs(div_new))
#     Qin = h2*np.sum(u[0, :])
#     Qout = h2*np.sum(u[-1, :])

#     u_interpolated = 1/2*(un[:-1,:] + un[1:,:])
#     v_interpolated = 1/2*(vn[:,:-1] + vn[:,1:])
    
#     E = steady_state(u, un, v, vn, dt, Umax, H)

#     u = un
#     v = vn
#     p = pn
#     t += dt
# plt.figure(1)
# plt.streamplot(Xp.T, Yp.T, u_interpolated.T, v_interpolated.T)
# u_mag = np.hypot(u_interpolated.T, v_interpolated.T)
# plt.savefig("plot1.png", dpi=300, bbox_inches="tight")

# plt.figure(2, figsize=(10, 4))
# contour = plt.contourf(Xp, Yp, u_mag,levels=20,cmap="viridis")
# plt.quiver(Xp, Yp, u_interpolated, v_interpolated, color="white")
# plt.colorbar(contour, label="Velocity magnitude")
# plt.xlabel("x")
# plt.ylabel("y")
# plt.title("Velocity magnitude and velocity field")
# plt.axis("equal")
# plt.savefig("plot2.png", dpi=300, bbox_inches="tight")

    




