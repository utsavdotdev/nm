import numpy as np
import matplotlib.pyplot as plt
x = np.array([-3, 0, 2, 5])
y = np.array([7, -1, 4, 0])
xp = 3.5
yp = 0

n = len(x)
coeff = np.zeros((n, n))
coeff[:, 0] = y
for j in range(1, n):
    for i in range(n - j):
        coeff[i][j] = (coeff[i + 1][j - 1] - coeff[i][j - 1]) / (x[i + j] - x[i])

print("Divided Difference Table:")
for i in range(n):
    row = []
    for j in range(n - i):
        row.append(f"{coeff[i][j]:.6f}")
    print("\t".join(row))

def newton_divided_difference(x, y, x_point):
    n = len(x)
    coeff = np.zeros((n, n))
    coeff[:, 0] = y
    for j in range(1, n):
        for i in range(n - j):
            coeff[i][j] = (coeff[i + 1][j - 1] - coeff[i][j - 1]) / (x[i + j] - x[i])
    result = coeff[0][0]
    product_term = 1.0
    for j in range(1, n):
        product_term *= (x_point - x[j - 1])
        result += coeff[0][j] * product_term
    return result

yp = newton_divided_difference(x, y, xp)
print('Interpolated value at %.3f is %.3f.' % (xp, yp))
x_smooth = np.linspace(min(x), max(x), 300)
y_smooth = [newton_divided_difference(x, y, xi) for xi in x_smooth]
plt.scatter(x, y, color='blue', label='Data Points')
plt.plot(x_smooth, y_smooth, color='red', label='Newton Polynomial')
plt.scatter(xp, yp, color='green', label='Interpolated Point (%.2f, %.2f)' % (xp, yp))
plt.title("Newton Divided Difference Interpolationv - Utsav: 48")
plt.xlabel("x")
plt.ylabel("y")
plt.legend()
plt.grid(True)
plt.show()
