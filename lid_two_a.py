import numpy as np
from lid_driven import *
import matplotlib.pyplot as plt



u,v,p,x_c,y_c, uc,vc,h,N = uv()

plt.subplots(figsize=(7, 7))
plt.streamplot(x_c, y_c, uc.T, vc.T,density=1.5)
plt.show()

