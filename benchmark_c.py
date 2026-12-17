import numpy as np
from main import MAC_grid, velocity_BC, prediction_step, projection_step, Poisson_matrix, time_step  
from scipy.sparse import linalg
import matplotlib.pyplot as plt


def steady_state(u, un, v, vn, dt, Umax, L):
    return L/(dt*Umax**2)*max(np.max(np.abs(un-u)), np.max(np.abs(vn-v)))

def plot_stream(Xp, Yp, u_interpolated, v_interpolated):
    plt.figure(figsize=(12, 3))
    plt.streamplot(Xp.T, Yp.T, u_interpolated.T, v_interpolated.T, density=1, minlength=0.1)
    plt.xlabel("x")
    plt.ylabel("y")
    plt.title("Streamplot")
    plt.savefig("c_streamplot.png", dpi=400, bbox_inches="tight")

def plot_mag_field(Xp, Yp, u_interpolated, v_interpolated):
    plt.figure(figsize=(12, 3))
    u_mag = np.hypot(u_interpolated.T, v_interpolated.T)
    contour = plt.contourf(Xp.T, Yp.T, u_mag,levels=20,cmap="viridis")
    plt.quiver(Xp.T, Yp.T, u_interpolated.T, v_interpolated.T, color="white")
    plt.colorbar(contour, label="Velocity magnitude")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.title("Velocity magnitude and velocity field")
    plt.savefig("c_velmag.png", dpi=400, bbox_inches="tight")

def poiseuille_flow(x, Umax, H):
    ### Analytical Pouseville flow
    return 4*Umax*x/H*(1-x/H)

def plot_pressure_map(Xp, Yp, p):
    plt.figure(figsize=(12, 3))
    contour = plt.contourf(Xp.T,Yp.T,p.T, levels=40,cmap='viridis')
    plt.colorbar(contour, label='Pressure')
    plt.xlabel("x")
    plt.ylabel("y")
    plt.title("Pressure map")
    plt.savefig("c_pressure_map.png", dpi=400, bbox_inches="tight")

def max_error(numerical, analytical):
    return np.max(np.abs(numerical - analytical))
    
def compare_ana_vs_num_cross(Xp, Yp, u_interpolated, v_interpolated, N1, compare_plot=False):
    x = int(np.floor(N1/2))
    y = Yp[x, :]
    u_analytical = poiseuille_flow(y, Umax, H)
    u_numerical = u_interpolated.T[:, x]

    if compare_plot:
        plt.figure(figsize=(6, 4))
        plt.plot(u_analytical, y, label="Analytical")
        plt.plot(u_numerical, y, "--", label="Numerical")

        plt.xlabel(r"$ |\mathbf{u}|$")
        plt.ylabel("$y$")
        plt.title(f"Velocity profile at crossection $x={N1/x}$")
        plt.legend()
        plt.savefig("c_num_vs_analytical.png", dpi=300, bbox_inches="tight")
    
    return max_error(u_numerical,u_analytical)

def solve_navier_stokes(L, H, Umax, nu, pout, rho, N1,N2,e=10e-5):
    # MAC Grid
    (h1, h2, Xp, Yp, Xu, Yu, Xv, Yv) = MAC_grid(L, H, N1, N2)

    # Initializing u0, v0 and p0
    u = 0.5*np.ones((N1+1,N2))
    v = np.zeros((N1,N2+1))
    p = np.zeros((N1,N2))
    p[-1:,] = pout
    velocity_BC(u,v,H,Umax,'channel')
    A = Poisson_matrix(N1,N2,h1,h2,'channel')
    t = 0
    E = 1
    div_star_error = []
    div_new_error = []
    flux_in = []
    flux_out = []
    while E > e:
        dt = time_step(u,v,h1,h2,nu) # 1. Time step
        (us, vs) = prediction_step(u,v,p,h1,h2,H,Umax,rho,nu,dt,'channel') # 2. Prediction
        (un, vn, pn, div_star, div_new) = projection_step(us,vs,p,pout,h1,h2,H,Umax,rho,nu,dt,lambda rhs: linalg.spsolve(A,rhs),'channel') # 3. and 4. 

        # 5. Verification 
        e_star = np.max(np.abs(div_star))
        div_star_error.append(e_star)
        e_new = np.max(np.abs(div_new))
        div_new_error.append(e_new)
        Qin = h2*np.sum(u[0, :])
        Qout = h2*np.sum(u[-1, :])
        flux_in.append(Qin)
        flux_out.append(Qout)
        
        E = steady_state(u, un, v, vn, dt, Umax, L)

        # 6. Advance in time
        u = un
        v = vn
        p = pn
        t += dt
    return un, vn, pn, Xp, Yp, div_star_error, div_new_error, flux_in, flux_out

def interpolate_vel(un,vn):
    u_interpolated = 1/2*(un[:-1,:] + un[1:,:])
    v_interpolated = 1/2*(vn[:,:-1] + vn[:,1:])
    return u_interpolated, v_interpolated

# Given in assignment
L = 4
H = 1
Umax = 1
nu = 0.01

N1 = 20
N2 = 20
pout = 1
rho = 1

(un, vn, pn, Xp, Yp, div_star_error, div_new_error, flux_in, flux_out) = solve_navier_stokes(L, H, Umax, nu, pout, rho, N1,N2)
(u_interpolated, v_interpolated) = interpolate_vel(un,vn)

### Plot streamlines
plot_stream(Xp, Yp, u_interpolated, v_interpolated)
### Plot velocity magniude field
plot_mag_field(Xp, Yp, u_interpolated, v_interpolated)
### Plot pressure map
plot_pressure_map(Xp,Yp,pn)
### 2. Test different grid resolutions
N = [5,10,20,30,40,50,60]
error = np.zeros(len(N))
for i, n in enumerate(N):
    (un, vn, pn, Xp, Yp, div_star_error, div_new_error, flux_in, flux_out) = solve_navier_stokes(L, H, Umax, nu, pout, rho, n, n)
    (u_interpolated, v_interpolated) = interpolate_vel(un,vn)
    error[i] = compare_ana_vs_num_cross(Xp, Yp, u_interpolated, v_interpolated, n)
plt.figure(figsize=(6,4))
plt.plot(N,error)
plt.xlabel(r'$N_1=N_2=N$')
plt.ylabel(r"Max error")
plt.title("Maximum error of numerical solution")
plt.savefig("c_max_error.png", dpi=300, bbox_inches="tight")

## Discrete incompressibility (ignoring first 10 values for visibility)
plt.figure(figsize=(6,4))
n = np.arange(len(div_star_error))
plt.plot(n[10:],div_star_error[10:], label=r'$\nabla_h \cdot \mathbf{u}^*$')
plt.plot(n[10:],div_new_error[10:], label=r'$\nabla_h \cdot \mathbf{u}^{n+1}$')
plt.xlabel("Time step n")
plt.ylabel("Incompressibility error")
plt.legend()
plt.savefig("c_incomp_error.png", dpi=300, bbox_inches="tight")
### 
plt.figure(figsize=(6,4))
n = np.arange(len(flux_in))
plt.plot(n[10:],flux_in[10:], label=r'$Q_{\text{in}}$')
plt.plot(n[10:],flux_out[10:], '--',label=r'$Q_{\text{out}}$')
plt.xlabel("Time step n")
plt.ylabel("Flux")
plt.legend()
plt.savefig("c_flux.png", dpi=300, bbox_inches="tight")
### Compare analytical vs numerical solution
compare_ana_vs_num_cross(Xp, Yp, u_interpolated, v_interpolated, N1, compare_plot=True)