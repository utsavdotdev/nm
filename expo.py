import numpy as np
import matplotlib.pyplot as plt

x_data = np.array([0.0, 0.8, 1.5, 2.3, 3.7, 4.1, 5.6, 6.0], dtype=float)
y_data = np.array([2.0, 2.4, 3.1, 4.9, 7.0, 8.2, 12.0, 13.5], dtype=float)

log_y = np.log(y_data)

data_points = len(x_data)
x_sum = np.sum(x_data)
log_y_sum = np.sum(log_y)
x_log_y_sum = np.sum(x_data * log_y)
x_squared_sum = np.sum(x_data * x_data)

coefficient_B = (data_points * x_log_y_sum - x_sum * log_y_sum) / (data_points * x_squared_sum - x_sum ** 2)
log_coefficient_A = (log_y_sum - coefficient_B * x_sum) / data_points
coefficient_A = np.exp(log_coefficient_A)

print(f"Exponential model: y = {coefficient_A:.4f} * exp({coefficient_B:.4f} * x)")

y_predicted = coefficient_A * np.exp(coefficient_B * x_data)

x_smooth = np.linspace(x_data.min(), x_data.max(), 200)
y_smooth = coefficient_A * np.exp(coefficient_B * x_smooth)

plt.figure(figsize=(8, 5), facecolor='white')
plt.scatter(x_data, y_data, s=80, edgecolor='k', label='Data Points', zorder=5)
plt.plot(x_smooth, y_smooth, linewidth=2.5, label=rf'$y = {coefficient_A:.3f}e^{{{coefficient_B:.3f}x}}$')
plt.title("Exponential Curve Fitting: $y = Ae^{Bx}$ / 48", fontsize=16, weight='bold', pad=12)
plt.xlabel("x", fontsize=14)
plt.ylabel("y", fontsize=14)
plt.grid(True, linestyle='--', alpha=0.6)
plt.legend(fontsize=12, frameon=True, edgecolor='gray')
plt.show()
