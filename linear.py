import numpy as np 
import matplotlib.pyplot as plt 

def linear_regression(x, y): 
    m = (np.sum(x * y) - len(x) * np.mean(x) * np.mean(y)) / \
        (np.sum(x**2) - len(x) * np.mean(x)**2) 
    c = np.mean(y) - m * np.mean(x) 
    return m, c 

x_values = np.array([1, 2, 3, 4, 5, 6])
y_values_linear = np.array([40, 45, 49, 53, 57, 61])

m, c = linear_regression(x_values, y_values_linear) 
print(f"Linear Regression: y = {m}x + {c}") 

plt.scatter(x_values, y_values_linear, color='red', label='Data Points') 
plt.plot(x_values, m * x_values + c, color='blue', label='Linear Fit') 
plt.title('Linear Regression') 
plt.legend() 