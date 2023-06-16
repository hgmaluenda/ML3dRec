import numpy as np
import os
import matplotlib.pyplot as plt
import random as rd
import copy as copy
from pyTomomu_Sart import Sart_py


path_min = "/home/jv275250/Code_Git/ML3dRec/"


# List tomographies


class Sart_1ite:

    def __init__(self):

        self.nvx, self.nvy, self.nvz = 160, 120, 140
        self.nv_xyz_desc = 'nv_'+str(self.nvx) + \
            '_'+str(self.nvy)+'_'+str(self.nvz)

    def load_tomo(self):

        tomographies = []
        tomo_folder = path_min+'tomographies/'
        liste_folder = os.listdir(tomo_folder)
        rd.shuffle(liste_folder)
        self.indice = 0
        dossier_ray = path_min + 'list_tomo_ray3D'
        liste_tomo = os.listdir(dossier_ray)

        lim_tomography = 12 # len(liste_tomo)

        for file in liste_folder:

            if len(tomographies) < lim_tomography:  # 6 par securite ppour la RAM

                if not '.png' in file and self.nv_xyz_desc in file:
                    tomographies.append(tomo_folder+file)
            if len(tomographies) == lim_tomography:  # Once the limit has been reached
                for name in liste_tomo:

                    if int(name.split("_")[1]) >= self.indice:
                        self.indice = int(name.split("_")[1])+1

        self.copy_tomo = copy.deepcopy(tomographies)
        self.tomographies = tomographies

    def load_map(self):

        path_density = path_min + 'new_matrix/'
        liste_density = os.listdir(path_density)
        density_picked = rd.choice(liste_density)
        matrix_used = density_picked.split("_")[1] # à modifier pour ne recuperer que les valeurs int
        model_density = np.load(path_density + density_picked)
        model_density = model_density.flatten(order='F')

        self.matrix_used = matrix_used
        self.model_density = model_density

    def launch(self):
        
        # np.savetxt(path_min+"list_tomo_ray3D/tomography_"+str(self.indice)+"_matrice_"+str(self.matrix_used)+"_telescope.txt",
        #            np.array((2,3)), fmt='%s')
        
        # np.save(path_min+"opacities/"+'tomography_'+str(self.indice)+"_matrix_" +
        #         str(self.matrix_used)+'_.npy', np.array((2,3)))

        sart = Sart_py()

        sart.tomographies = self.tomographies
        sart.nvx = self.nvx
        sart.nvy = self.nvy
        sart.nvz = self.nvz
        sart.nxr = [1] * len(self.tomographies)
        sart.nyr = [1] * len(self.tomographies)
        sart.nttr = [100] * len(self.tomographies)
        sart.ntpr = [100] * len(self.tomographies)
        sart.count_coefficient()
        sart.read_files()
        sart.project()

        sart.density = self.model_density

        sart.project()

        # plt.matshow(sart.opacity_projected.reshape(
        #     (-1, 10000)).reshape((-1, 100, 100), order='F').reshape((-1, 100)))

        np.save(path_min+"opacities/"+'tomography_'+str(self.indice)+"_matrix_" +
                str(self.matrix_used)+'_.npy', sart.opacity_projected)

        np.savetxt(path_min+"list_tomo_ray3D/tomography_"+str(self.indice)+"_matrice_"+str(self.matrix_used)+"_telescope.txt",
                   np.array(self.copy_tomo), fmt='%s')  # Sauvegarde dans l'ordre, les telescopes utilises


generation_opacite = Sart_1ite()
generation_opacite.load_map()
generation_opacite.load_tomo()
generation_opacite.launch()


# # Ancien code


# nvx, nvy, nvz = 160, 120, 140
# nv_xyz_desc = 'nv_'+str(nvx)+'_'+str(nvy)+'_'+str(nvz)
# tomographies = []
# tomo_folder = path_min+'tomographies/'
# liste_folder = os.listdir(tomo_folder)
# rd.shuffle(liste_folder)
# indice = 0
# dossier_ray = path_min + 'list_tomo_ray3D'
# liste_tomo = os.listdir(dossier_ray)
# lim_tomography = 15


# for file in liste_folder:

#     if len(tomographies) < lim_tomography:  # 6 par securite ppour la RAM

#         if not '.png' in file and nv_xyz_desc in file:
#             tomographies.append(tomo_folder+file)
#     if len(tomographies) == lim_tomography:  # Once the limit has been reached
#         for name in liste_tomo:

#             if int(name.split("_")[1][0]) >= indice:
#                 indice = int(name.split("_")[1])+1

# copy_tomo = copy.deepcopy(tomographies)
# # Load the map


# path_density = path_min + 'new_matrix/'
# liste_density = os.listdir(path_density)
# density_picked = rd.choice(liste_density)
# matrix_used = density_picked.split("_")[1][:3]
# model_density = np.load(path_density + density_picked)
# model_density = model_density.flatten(order='F')


# # Create Sart object

# sart = Sart_py()

# sart.tomographies = tomographies
# sart.nvx = nvx
# sart.nvy = nvy
# sart.nvz = nvz
# sart.nxr = [1] * len(tomographies)
# sart.nyr = [1] * len(tomographies)
# sart.nttr = [100] * len(tomographies)
# sart.ntpr = [100] * len(tomographies)
# sart.count_coefficient()
# sart.read_files()
# sart.project()


# sart.density = model_density

# sart.project()


# plt.matshow(sart.opacity_projected.reshape(
#     (-1, 10000)).reshape((-1, 100, 100), order='F').reshape((-1, 100)))


# np.save(path_min+"opacities/"+'tomography_'+str(indice)+"_matrix_" +
#         str(matrix_used)+'_.npy', sart.opacity_projected)

# np.savetxt(path_min+"list_tomo_ray3D/tomography_"+str(indice)+"_matrice_"+str(matrix_used)+"_telescope.txt",
#             np.array(copy_tomo), fmt='%s')  # Sauvegarde dans l'ordre, les telescopes utilises


# plt.matshow(sart.opacity_projected.reshape(
#     (-1, 10000)).reshape((-1, 100, 100), order='F').reshape((-1, 100)))

# print("Matrix index was", matrix_used)
