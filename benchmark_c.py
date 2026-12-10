import numpy as np
from main import MAC_grid, velocity_BC, prediction_step, projection_step, Poisson_matrix, time_step  
from scipy.sparse import linalg
import matplotlib.pyplot as plt

# Given in assignment
L = 4
H = 1
Umax = 1
nu = 0.01

#
N1 = 20
N2 = 20
pout = 1
rho = 1

# MAC Grid
(h1, h2, Xp, Yp, Xu, Yu, Xv, Yv) = MAC_grid(L, H, N1, N2)

# Initializing u0, v0 and p0
u = 0.5*np.ones((N1+1,N2))
v = np.zeros((N1,N2+1))
p = np.zeros((N1,N2))
p[-1:,] = pout
velocity_BC(u,v,H,Umax,'channel')

def solve_poisson(rhs, A):
    return linalg.spsolve(A,rhs)

def steady_state(u, un, v, vn, dt, Umax, L):
    return L/(dt*Umax**2)*max(np.max(np.abs(un-u)), np.max(np.abs(vn-v)))
    

A = Poisson_matrix(N1,N2,h1,h2,'channel')
t = 0
E = 1

while E > 10e-5:
    dt = time_step(u,v,h1,h2,nu) # 1. Time step
    (us, vs) = prediction_step(u,v,p,h1,h2,H,Umax,rho,nu,dt,'channel') # 2. Prediction
    (un, vn, pn, div_star, div_new) = projection_step(us,vs,p,h1,h2,H,Umax,rho,nu,dt,A,'channel') # 3. and 4. 

    # 5. Verification 
    e_star = np.max(np.abs(div_star))
    e_new = np.max(np.abs(div_new))
    Qin = h2*np.sum(u[0, :])
    Qout = h2*np.sum(u[-1, :])
    Emass = np.abs(Qout - Qin)/np.abs(Qin)
    
    E = steady_state(u, un, v, vn, dt, Umax, L)

    # 6. Advance in time
    u = un
    v = vn
    p = pn
    t += dt

u_interpolated = 1/2*(un[:-1,:] + un[1:,:])
v_interpolated = 1/2*(vn[:,:-1] + vn[:,1:])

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

plot_stream(Xp, Yp, u_interpolated, v_interpolated)
plot_mag_field(Xp, Yp, u_interpolated, v_interpolated)

### Analytical Pouseville flow
def poiseuille_flow(x, Umax, H):
    return 4*Umax*x/H*(1-x/H)

x = int(np.floor(N1/2))
y = Yp[x, :]
u_analytical = poiseuille_flow(y, Umax, H)
u_mag = np.hypot(u_interpolated.T, v_interpolated.T)
u_numerical = u_mag[:, x]

plt.figure(figsize=(6, 4))
plt.plot(u_analytical, y, label="Analytical")
plt.plot(u_numerical, y, "--", label="Numerical")

plt.xlabel(r"$ |\mathbf{u}|$")
plt.ylabel("$y$")
plt.title(f"Velocity profile at crossection $x={N1/x}$")
plt.legend()
print(p.T)
plt.savefig("c_num_vs_analytical.png", dpi=300, bbox_inches="tight")

def plot_pressure_map(Xp, Yp, p):
    plt.figure(figsize=(12, 3))
    contour = plt.contourf(Xp.T,Yp.T,p.T, levels=40,cmap='viridis')
    plt.colorbar(contour, label='Pressure')
    plt.xlabel("x")
    plt.ylabel("y")
    plt.title("Pressure map")
    plt.savefig("pressure_map.png", dpi=400, bbox_inches="tight")    

plot_pressure_map(Xp,Yp,p)