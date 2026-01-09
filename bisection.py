import numpy as np
import matplotlib.pyplot as plt

f=lambda x: x**3-(2*x)+3

fig, ax = plt.subplots()
x=np.linspace(-20,20,1600)
y=f(x)
ax.plot(x,y,label="f(x)=x^3-2x+3")

a=-2
b=-1
error=0.00001
while (abs(b-a)>error):
    c=(a+b)/2
    if(f(c) > 0):
        b=c
    else:
        a=c

print("Real root:",c)
ax.set_title("Bisection Method (Roll no 48)")
ax.set_xlabel('x')
ax.set_ylabel('f(x)')
ax.scatter(c,0,color='red',marker='x', label=f"Approx Root={c}")
plt.legend()
ax.grid()
plt.show()