import numpy as np
import os
import matplotlib.pyplot as plt
import random as rd
import copy as copy
from pyTomomu_Sart import Sart_py


path_min = "/home/jv275250/Code_Git/ML3dRec/"


# List tomographies


nvx, nvy, nvz = 160, 120, 140
nv_xyz_desc = 'nv_'+str(nvx)+'_'+str(nvy)+'_'+str(nvz)
tomographies = []
tomo_folder = path_min+'tomographies/'
liste_folder = os.listdir(tomo_folder)
rd.shuffle(liste_folder)
indice = 0
ite = 0
dossier_ray = path_min + 'list_tomo_ray3D'
liste_tomo = os.listdir(dossier_ray)
lim_tomography = 6


for file in liste_folder:

    if len(tomographies) < lim_tomography:  # 6 par securite ppour la RAM

        if not '.png' in file and nv_xyz_desc in file:
            tomographies.append(tomo_folder+file)
    if len(tomographies) == lim_tomography:  # Once the limit has been reached
        for name in liste_tomo:

            if int(name.split("_")[1][0]) >= indice:
                indice = int(name.split("_")[1])+1

copy_tomo = copy.deepcopy(tomographies)
# Load the map


path_density = path_min + 'new_matrix/'
liste_density = os.listdir(path_density)
density_picked = rd.choice(liste_density)
matrix_used = density_picked.split("_")[1][:3]


# Changer le nom de la matrice pour changer la densite de chaque element
model_density = np.load(path_density + density_picked)
model_density = model_density.flatten(order='F')


# Create Sart object

sart = Sart_py()

sart.tomographies = tomographies
sart.nvx = nvx
sart.nvy = nvy
sart.nvz = nvz
sart.nxr = [1] * len(tomographies)
sart.nyr = [1] * len(tomographies)
sart.nttr = [100] * len(tomographies)
sart.ntpr = [100] * len(tomographies)
sart.count_coefficient()
sart.read_files()
sart.project()


sart.density = model_density

sart.project()


plt.matshow(sart.opacity_projected.reshape(
    (-1, 10000)).reshape((-1, 100, 100), order='F').reshape((-1, 100)))


np.save(path_min+"opacities/"+'tomography_'+str(indice)+"_matrix_" +
        str(matrix_used)+'_.npy', sart.opacity_projected)

np.savetxt(path_min+"list_tomo_ray3D/tomography_"+str(indice)+"_matrice_"+str(matrix_used)+"_telescope.txt",
           np.array(copy_tomo), fmt='%s')  # Sauvegarde dans l'ordre, les telescopes utilises


plt.matshow(sart.opacity_projected.reshape(
    (-1, 10000)).reshape((-1, 100, 100), order='F').reshape((-1, 100)))

print("Matrix index was", matrix_used)


mat = np.load(path_min+"opacities/"+'tomography_'+str(indice)+"_matrix_" +
              str(matrix_used)+'_.npy')
plt.matshow(mat.reshape(
    (-1, 10000)).reshape((-1, 100, 100), order='F').reshape((-1, 100)))
