import numpy as np
import matplotlib.pyplot as plt

def euler(f, x0, y0, h, xn):
    x, y = [x0], [y0]
    for i in range(int((xn - x0) / h)):
        xi, yi = x[i], y[i]
        y.append(yi + h * f(xi, yi))
        x.append(xi + h)
    return x, y

def rk2(f, x0, y0, h, xn):
    x, y = [x0], [y0]
    for i in range(int((xn - x0) / h)):
        xi, yi = x[i], y[i]
        k1 = h * f(xi, yi)
        k2 = h * f(xi + h, yi + k1)
        y.append(yi + 0.5 * (k1 + k2))
        x.append(xi + h)
    return x, y

def rk4(f, x0, y0, h, xn):
    x, y = [x0], [y0]
    for i in range(int((xn - x0) / h)):
        xi, yi = x[i], y[i]
        k1 = h * f(xi, yi)
        k2 = h * f(xi + (h/2), yi + (k1/2))
        k3 = h * f(xi + (h/2), yi + (k2/2))
        k4 = h * f(xi + h, yi + k3)
        y.append(yi + ((1/6)*(k1+(2*k2)+(2*k3)+k4)))
        x.append(xi + h)
    return x, y

def f(x, y):
    return x - y

def g(x):
    return x + 3 * np.exp(-x) - 1

x0 = 0
y0 = 2
h = 0.1
xn = 2

x_euler, y_euler = euler(f, x0, y0, h, xn)
x_rk2, y_rk2 = rk2(f, x0, y0, h, xn)
x_rk4, y_rk4 = rk4(f, x0, y0, h, xn)

x_exact = np.linspace(x0, xn, 400)
y_exact = g(x_exact)

plt.figure(figsize=(10, 6))
plt.plot(x_euler, y_euler, 'b--', label="Euler's Method")
plt.plot(x_rk2, y_rk2, 'g-.', label="RK2 Method")
plt.plot(x_rk4, y_rk4, 'k-.', label="RK4 Method")
plt.plot(x_exact, y_exact, 'r-', label="Exact Solution")
plt.scatter(x_euler, y_euler, c='blue')
plt.scatter(x_rk2, y_rk2, c='green')
plt.scatter(x_rk4, y_rk4, c='black')
plt.title("Numerical Solution vs Exact Solution")
plt.xlabel("x")
plt.ylabel("y")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
