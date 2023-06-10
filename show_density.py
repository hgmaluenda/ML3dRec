import numpy as np
import matplotlib.pyplot as plt
import os 
from Displayer import Displayer


space_x_resolution = [-20,20,160]
space_y_resolution = [-15,15,120]
space_z_resolution = [0,35,140]
xAxis = np.linspace(space_x_resolution[0], space_x_resolution[1], space_x_resolution[2])
yAxis = np.linspace(space_y_resolution[0], space_y_resolution[1], space_y_resolution[2])
zAxis = np.linspace(space_z_resolution[0], space_z_resolution[1], space_z_resolution[2])
y,x,z = np.meshgrid(yAxis, xAxis, zAxis)
x = x.flatten()
y = y.flatten()
z = z.flatten()


direction = 2 # Modifie la selection 


disp = Displayer('/home/bl268739/Documents/ML3dRec/matrice_reconstitue/Matrice_3.npy', x, y, z, direction)

disp.projections()




# Sum all

m_sum = None
for i in range(100):
    print(i)
    m = np.load('/home/bl268739/Documents/ML3dRec/matrice_reconstitue/Matrice_'+str(i)+'.npy')
    if m_sum is None:
        m_sum = m
    else:
        m_sum += m


np.save('/home/bl268739/Documents/ML3dRec/matrice_reconstitue/matrice_sum.npy', m_sum/100)
disp = Displayer('/home/bl268739/Documents/ML3dRec/matrice_reconstitue/matrice_sum.npy', x, y, z, direction)

disp.projections()
