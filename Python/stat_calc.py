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
x = A * np.sin(a * np.arange(0, T, t))
y = B * np.sin(a * np.arange(0,T,t))
L = 0
for k in range(N): 
    L += np.sqrt((x[k+1]-x[k])**2+(y[k+1]-y[k])**2)

print("Arclength: " + str(L))
