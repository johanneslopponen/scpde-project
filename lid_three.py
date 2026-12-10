import numpy as np
import matplotlib.pyplot as plt
from lid_driven import *

u, v, p, x_c, y_c, uc, vc, h, N = uv()

y = np.concatenate(([0], (np.arange(N) + 0.5) * h, [1]))
u_mid = np.concatenate(([0], u[N // 2, 1:-1], [1]))
v_mid = np.concatenate(([0], v[1:-1, N // 2], [0]))

print(f"h={h}, dt={dt}")
print(f"  max|div| = {np.abs(div(u, v, h)).max()}")
print(f"  min u(0.5,y) = {u_mid.min()}, max v(x,0.5) = {v_mid.max()}, min v(x,0.5) = {v_mid.min()}")

plt.plot(u_mid, y, label=f"h={h}, dt={dt}")
plt.xlabel("u(0.5, y)")
plt.ylabel("y")
plt.legend()
plt.show()

plt.plot(y, v_mid, label=f"h={h}, dt={dt}")
plt.xlabel("x")
plt.ylabel("v(x, 0.5)")
plt.legend()

plt.show()
