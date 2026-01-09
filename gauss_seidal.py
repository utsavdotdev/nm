import numpy as np
import matplotlib.pyplot as plt

def gauss_seidel_numpy(A, b, x_init, iterations=15, tol=1e-6):
    n = len(b)
    A = np.array(A, dtype=float)
    b = np.array(b, dtype=float)
    x = x_init
    
    history = [x.copy()]

    for _ in range(iterations):
        x_old = x.copy()
        for i in range(n):
            sum_ = np.dot(A[i, :i], x[:i]) + np.dot(A[i, i+1:], x_old[i+1:])
            x[i] = (b[i] - sum_) / A[i, i]
        history.append(x.copy())
        
        if np.all(np.abs(x - x_old) < tol):
            break
    
    return x, history

A = [[4, 1, 1],
     [1, 3, 1],
     [1, 1, 5]]
b = [7, -8, 6]

x0 = np.array([0, 0, 0], dtype=float)

solution, convergence = gauss_seidel_numpy(A, b, x0, iterations=15)

print("Final solution:")
for i, val in enumerate(solution):
    print(f"x{i+1} = {val:.6f}")

convergence = np.array(convergence)
iterations = np.arange(len(convergence))

plt.plot(iterations, convergence[:, 0], marker='o', label='x1')
plt.plot(iterations, convergence[:, 1], marker='o', label='x2')
plt.plot(iterations, convergence[:, 2], marker='o', label='x3')
plt.xlabel("Iteration")
plt.ylabel("Variable Value")
plt.title("Gauss-Seidel / 48")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()