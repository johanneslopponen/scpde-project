import numpy as np
from lid_driven import *
import matplotlib.pyplot as plt


u,v,p,x_c,y_c, uc,vc,h,N = uv()

speed = np.sqrt(uc**2 + vc**2)
x_f = np.arange(N + 1) * h      
x_c = (np.arange(N) + 0.5) * h

fig, ax = plt.subplots(figsize=(6, 5))
pc = ax.pcolormesh(x_f, x_f, speed.T)
fig.colorbar(pc)
ax.quiver(x_c, x_c, uc.T, vc.T, color= "white")

plt.show()