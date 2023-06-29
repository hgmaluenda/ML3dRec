import numpy as np
import matplotlib.pyplot as plt
import os
from Displayer import Displayer


space_x_resolution = [-20, 20, 160]
space_y_resolution = [-15, 15, 120]
space_z_resolution = [0, 35, 140]
xAxis = np.linspace(
    space_x_resolution[0], space_x_resolution[1], space_x_resolution[2])
yAxis = np.linspace(
    space_y_resolution[0], space_y_resolution[1], space_y_resolution[2])
zAxis = np.linspace(
    space_z_resolution[0], space_z_resolution[1], space_z_resolution[2])
y, x, z = np.meshgrid(yAxis, xAxis, zAxis)
x = x.flatten()
y = y.flatten()
z = z.flatten()
direction = 2  # Modifie la selection

path = '/home/jv275250/Code_Git/ML3dRec/'



matrix=np.load("/home/jv275250/Code_Git/ML3dRec_broken/input_nn/sart_default _100_ite.npy",allow_pickle=True)[0]
matrice=Displayer(matrix, x, y, z)
matrice.projections()
matrice.slicer_animate()



matrix6=np.load("/home/jv275250/Code_Git/ML3dRec/input_nn/data_training_nn_7_.npy",allow_pickle=True)[3]
matrice6=Displayer(matrix6, x, y, z)
matrice6.projections()
matrice.slicer_animate()


matrix6=np.load("/home/jv275250/Code_Git/ML3dRec/input_nn/data_training_nn_8_.npy",allow_pickle=True)[3]
matrice6=Displayer(matrix6, x, y, z)
matrice6.projections()
matrice.slicer_animate()


matrix6=np.load("/home/jv275250/Code_Git/ML3dRec/input_nn/data_training_nn_9_.npy",allow_pickle=True)[3]
matrice6=Displayer(matrix6, x, y, z)
matrice6.projections()
matrice6.slicer_animate()