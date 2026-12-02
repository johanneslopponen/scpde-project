import numpy as np
from scipy.sparse import diags, eye, kron
from projection import *
from scipy.sparse.linalg import splu


def poisson_A(N1, N2, outlet):
    dx = -2*np.ones(N1)    
    dx[0] = -1            
    dx[-1] = -1     
    if outlet:
        dx[-1] = -3
          
    Tx = diags([np.ones(N1-1), dx, np.ones(N1-1)], [-1, 0, 1], format='csc')
    
    dy = -2*np.ones(N2)
    dy[0] = -1
    dy[-1] = -1
    Ty = diags([np.ones(N2-1), dy, np.ones(N2-1)], [-1, 0, 1], format='csc')

    A = kron(eye(N2), Tx) + kron(Ty, eye(N1))

    if not outlet:        
        A = A.tolil()
        A[0, :] = 0
        A[0, 0] = 1



    return A.tocsc()


def poisson_b(us, vs, rho, h, dt,phib):
    b = rho*h**2 * 1/dt * div(us, vs, h)
    if phib is not None:
        b[-1, :] -= 2*phib

    return b
    



u, v, p, h, *_ = init_lid_cavity()
u[2, 1] = 1.0
b = poisson_b(u, v, 1.0, h, 0.01, None)

N1, N2 = b.shape
A = poisson_A(N1, N2, False)
lu = splu(A)

b_vec = b.ravel(order='F')
b_vec[0] = 0.0  

phi_vec = lu.solve(b_vec)         
phi = phi_vec.reshape((N1, N2), order='F')
