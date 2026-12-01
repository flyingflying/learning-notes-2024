
# %% 二项分布图像

import numpy as np 
import matplotlib.pyplot as plt 
from scipy.special import comb 

def draw_binomial_dist(n: int, p: float):
    x = np.arange(n+1, dtype=np.float64)
    y = comb(n, x) * np.power(p, x) * np.power(1 - p, n - x)
    plt.scatter(x, y)

plt.figure(figsize=(20, 5))
plt.subplot(1, 3, 1)
plt.title("binomial dist (n=30, p=0.3)")
draw_binomial_dist(30, 0.3)
plt.subplot(1, 3, 2)
plt.title("binomial dist (n=30, p=0.5)")
draw_binomial_dist(30, 0.5)
plt.subplot(1, 3, 3)
plt.title("binomial dist (n=30, p=0.7)")
draw_binomial_dist(30, 0.7)

# %%
