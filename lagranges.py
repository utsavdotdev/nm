import numpy as np
import matplotlib.pyplot as plt

x = np.array([0, 2, 5, 6])
y = np.array([3, 6, 1, 4])

xp = 3.5
yp = 0

def lagrange(x, y, x_point):
    n = len(x)
    result = 0
    for i in range(n):
        term = y[i]
        for j in range(n):
            if i != j:
                term *= (x_point - x[j]) / (x[i] - x[j])
        result += term
    return result

yp = lagrange(x, y, xp)
print('Interpolated value at %.3f is %.3f.' % (xp, yp))

x_smooth = np.linspace(min(x), max(x), 300)
y_smooth = [lagrange(x, y, xi) for xi in x_smooth]

plt.scatter(x, y, color='blue', label='Data Points')
plt.plot(x_smooth, y_smooth, color='red', label='Lagrange Polynomial')
plt.scatter(xp, yp, color='green', label='Interpolated Point (%.2f, %.2f)' % (xp, yp))

plt.title("Lagrange Interpolation - Utsav: 48")
plt.xlabel("x")
plt.ylabel("y")
plt.legend()
plt.grid(True)
plt.show()
