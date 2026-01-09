import numpy as np
import matplotlib.pyplot as plt
from numpy.linalg import det

def poly_fit(x, y, degree):
    m = degree + 1
    A = np.zeros((m, m))
    B = np.zeros(m)
    for i in range(m):
        B[i] = np.sum(x**i * y)
        for j in range(m):
            A[i, j] = np.sum(x**(i + j))
    D = det(A)
    if np.isclose(D, 0):
        print("Singular matrix – cannot solve via Cramer's rule.")
    coeffs = np.zeros(m)
    for i in range(m):
        Ai = A.copy()
        Ai[:, i] = B
        coeffs[i] = det(Ai) / D
    return coeffs

x = np.array([0.0, 0.7, 1.3, 2.8, 3.1, 4.0, 5.0])
y = np.array([1.2, 0.8, 2.5, 1.9, 4.7, 3.2, 6.0])

degree = 4
coeffs = poly_fit(x, y, degree)
a0, a1, a2, a3, a4 = coeffs
x_vals = np.linspace(x.min(), x.max(), 300)
y_vals = a0 + a1*x_vals + a2*x_vals**2 + a3*x_vals**3 + a4*x_vals**4
fig, ax = plt.subplots(figsize=(8, 5), facecolor='white')
ax.scatter(x, y, color='#d62728', s=100, edgecolor='black', label='Data Points', zorder=5)
ax.plot(
    x_vals, y_vals, 'b.-', linewidth=1.5,
    label=rf'$y = {a0:.3f}{a1:+.3f}x{a2:+.3f}x^2{a3:+.3f}x^3{a4:+.3f}x^4$'
)
ax.set_title("4th‑Degree Polynomial Least Squares Fit / 48", fontsize=18, weight='bold', pad=15)
ax.set_xlabel("x", fontsize=14)
ax.set_ylabel("y", fontsize=14)
ax.grid(True, linestyle='--', alpha=0.4)
for spine in ax.spines.values():
    spine.set_linewidth(1.1)
ax.legend(fontsize=12, frameon=True, edgecolor='gray')
plt.tight_layout()
plt.show()
