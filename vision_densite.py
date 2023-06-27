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


matrice = Displayer(
    path+'output_sart_rn/Output_3_Matrice_131.npy', x, y, z, direction)
matrice.slicer()
matrice.projections()

matrice = Displayer(
   '/home/jv275250/Code_Git/ML3dRec/opacities/tomography_23_matrix_1_.npy', x, y, z, direction)
matrice.projections()

matrice = Displayer(
    '/home/jv275250/Code_Git/ML3dRec/new_matrix/matrice_1.npy', x, y, z, direction)
matrice.projections()




# Matrice avant

#direction = 1
Matrice = Displayer(
    path+'new_matrix/Matrice_999.npy', x, y, z, direction)
# Matrice.slicer()
direction = 2
Matrice.slicer()
Matrice.projections()


# Matrice après modif du 13/06

#direction = 1
Matrice = Displayer(
    path+'new_matrix/matrice_1001.npy', x, y, z, direction)
# Matrice.slicer()
direction = 2
Matrice.slicer()
Matrice.projections()


ext = ('.npy',)
plt.ioff()
for files in os.listdir(path+"composant_separes/"):
    matrice_elem = np.load(path+'composant_separes/'+files)
    fig = plt.figure()
    x, y, z = matrice_elem.nonzero()
    ax = fig.add_subplot(projection='3d')
    plt.rcParams["figure.figsize"] = [7.00, 3.50]
    plt.rcParams["figure.autolayout"] = True
    ax.scatter3D(x, y, z, color="c", marker='s')
    ax.axes.set_xlim3d(left=0, right=160)
    ax.axes.set_ylim3d(bottom=0, top=120)
    ax.axes.set_zlim3d(bottom=0, top=140)
    plt.savefig(
        path+'images/Composant images/'+str(files)+'.png')
    plt.close()
plt.ion()
