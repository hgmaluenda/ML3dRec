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



matrix=np.load("/home/jv275250/Code_Git/ML3dRec/Matrice_originale.npy",allow_pickle=True)

for x in range(74,92):
                for y in range(54,61):
                    for z in range(63,71):
                         matrix[x][y][z]=0
                         
np.save("matrice_trou_graph3",matrix)
display3 = Displayer(str(0), matrix, x, y, z, direction)
display3.projections()
display3.seb_slices()




matrix=np.load("/home/jv275250/Code_Git/ML3dRec/Vraie_mat1205_.npy",allow_pickle=True)[3]
display3 = Displayer(str(0), matrix, x, y, z, direction)
display3.projections()
display3.seb_slices()



def vision_opacite(nom_fichier):
    
    
    path='/home/jv275250/Code_Git/ML3dRec/opacities/' # absolute
    file=str(path)+str(nom_fichier)+str('.root')
    Array=file.reshape(100,100) # Passage 1,1,10000 à 100 100 
    plt.matshow(Array)
    plt.show()
    
    
vision_opacite("opacity_it0_proj0")
vision_opacite("opacity_it0_proj1")
vision_opacite("opacity_it0_proj2")



matrix=np.load("/home/jv275250/Code_Git/ML3dRec/input_nn/data_training_nn_1209_.npy",allow_pickle=True)[3]
matrice=Displayer(matrix, x, y, z)
matrice.projections()



matrix6=np.load("/home/jv275250/Code_Git/ML3dRec/prez_sart3.npy",allow_pickle=True)[3]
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