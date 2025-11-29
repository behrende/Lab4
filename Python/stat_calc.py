import matplotlib.pyplot as plt
import numpy as np
import math


#ARCLENGTH CALC~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#Setup Vars from Desmos 
A = 0.16
B = 0.5
a = 1 
b = 2

#Time vars
T = 2*math.pi
t = T/500 
N = int(T/t)
#L calc
t_val = np.linspace(0,T,N)
x = A * np.sin(a * t_val)
y = B * np.sin(b * t_val)
L = 0
for k in range(len(x)-1): 
    L += np.sqrt((x[k+1]-x[k])**2+(y[k+1]-y[k])**2)


steps = len(t_val)

#AVERAGE VELOCITY CALC~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
c=L/T
#Calculate alpha using Forward-Euler
alpha = np.zeros(steps)
for k in range(steps - 1):
    alpha[k+1] = alpha[k] + t*c/np.sqrt((A*a*np.cos(a*alpha[k]))**2 + (B*b*np.cos(b*alpha[k]))**2)




#OUTPUT RESULTS~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
print("Arclength: ",L)
print("Average Velocity: ",c)
#print("Final Alpha Value: ",alpha)

plt.plot(t_val, alpha)
plt.grid(True)
plt.xlabel('t (s)')
plt.ylabel('alpha vs. time')
plt.savefig('Python/alpha_plt.png', dpi=150)
print('Saved Python/alpha_plt.png')



#Part c 


v = np.zeros(steps)
alpha_new = np.zeros(steps)
for k in range(steps - 1):
    v[k] = np.sqrt((x[k]-x[k-1])**2/t+(y[k]-y[k-1])**2/t)
    alpha_new[k+1] = alpha_new[k] + t*(v[k])/np.sqrt((A*a*np.cos(a*alpha_new[k]))**2 + (B*b*np.cos(b*alpha_new[k]))**2)




print(alpha_new)


