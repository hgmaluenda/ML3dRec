import numpy as np
import os
import matplotlib.pyplot as plt
import random as rd
from natsort import natsorted
from pyTomomu_Sart import Sart_py
from Displayer import Displayer


def display_2(data, title):
    plt.figure(figsize=(18, 10))

    plt.subplot(231)
    plt.subplots_adjust(bottom=0.1, left=0.01, top=0.9)
    plt.imshow(data.sum(0).T[-1::-1], cmap='jet')  # , vmin=0, vmax=vmax)
    plt.title('integral(X)')

    plt.subplot(232)
    plt.imshow(data.sum(1).T[-1::-1], cmap='jet')  # , vmin=0, vmax=vmax)
    plt.title('integral(Y)')

    plt.subplot(233)
    plt.imshow(data.sum(2), cmap='jet')  # , vmin=0, vmax=vmax)
    plt.title('integral(Z)')

    plt.subplot(234)
    plt.imshow(data[80, :, :].T[-1::-1], cmap='jet')  # , vmin=0, vmax=vmax)
    plt.title('X middle layer')

    plt.subplot(235)
    plt.imshow(data[:, 60, :].T[-1::-1], cmap='jet')  # , vmin=0, vmax=vmax)
    plt.title('Y middle layer')

    plt.subplot(236)
    plt.imshow(data[:, :, 70], cmap='jet')  # , vmin=0, vmax=vmax)
    plt.title('Z middle layer')


user_path = "/home/jv275250/Code_Git/ML3dRec/"


class Sart_rn:

    def __init__(self):

        self.nvx, self.nvy, self.nvz = 160, 120, 140
        self.nv_xyz_desc = 'nv_'+str(self.nvx) + \
            '_'+str(self.nvy)+'_'+str(self.nvz)
        self.tomographies = []
        self.dossier_3Dray = user_path+'list_tomo_ray3D/'
        liste_fichier = os.listdir(self.dossier_3Dray)
        self.fichier = rd.choice(liste_fichier)

    def load_tomo(self):

        noms_ray3D = open(self.dossier_3Dray+self.fichier,
                          "r").read().split("\n")

        for k in range(len(noms_ray3D)):
            self.tomographies.append(noms_ray3D[k])
        self.tomographies.pop()

    def load_opacity(self):

        opacity_folder = user_path+'opacities/'
        # Permet de synchroniser les matrices et les entrees tomo pour plus tard.
        liste = natsorted(np.array(os.listdir(opacity_folder)))

        # Rajouter CD sur lesquelles prendre
        index = int(self.fichier.split("_")[1])
        matrix_used = int(self.fichier.split("_")[3])
        opacite = np.load(opacity_folder+liste[index])

        self.opacite = opacite
        self.matrix_used = matrix_used
        self.index = index

    def launch(self):

        sart = Sart_py()

        sart.verbose = 1
        sart.tomographies = self.tomographies
        sart.iterations = 100

        sart.nvx = self.nvx
        sart.nvy = self.nvy
        sart.nvz = self.nvz
        sart.nxr = [1] * len(self.tomographies)
        sart.nyr = [1] * len(self.tomographies)
        sart.nttr = [100] * len(self.tomographies)
        sart.ntpr = [100] * len(self.tomographies)
        sart.learning_rate_mode = 1
        sart.learning_rate_init = 750
        sart.learning_rate_multiplier = 0.967441  # 1
        sart.max_coeff_divisor = 1000

        sart.hamming_window_norm_mode = 1
        sart.ray_length_norm_mode = 0
        sart.ray_cumul_norm_mode = 0
        sart.muon_flux_norm_mode = 0

        folder = user_path+'sortie_sart_rn/'
        title = 'sart' +\
            '_h'+str(sart.hamming_window_norm_mode) +\
            '_rl'+str(sart.ray_length_norm_mode) +\
            '_rc'+str(sart.ray_cumul_norm_mode) +\
            '_p'+str(len(self.tomographies)) +\
            '_i'+str(sart.iterations) +\
            '_lri'+str(sart.learning_rate_init) +\
            '_lrm'+str(sart.learning_rate_multiplier)

        sart.count_coefficient()
        sart.read_files()
        sart.opacity_target = self.opacite
        sart.muon_flux = np.ones_like(sart.opacity_target)

        sart.iterate_b(100)  # sart.iterations)

        D = sart.density.reshape((self.nvx, self.nvy, self.nvz), order='F')
        np.save(user_path+'output_sart_rn/Output_' +
                str(self.index)+'_Matrice_'+str(self.matrix_used)+".npy", D)

        display_2(D, title)


generation_rn = Sart_rn()
generation_rn.load_opacity()
generation_rn.load_tomo()
generation_rn.launch()


# # List tomographies


# user_path = "/home/jv275250/Code_Git/ML3dRec/"

# nvx, nvy, nvz = 160, 120, 140
# nv_xyz_desc = 'nv_'+str(nvx)+'_'+str(nvy)+'_'+str(nvz)
# tomographies = []
# dossier_3Dray = user_path+'list_tomo_ray3D/'
# liste_fichier = os.listdir(dossier_3Dray)


# # Mis en random

# fichier = rd.choice(liste_fichier)


# noms_ray3D = open(dossier_3Dray+fichier, "r").read().split("\n")

# for k in range(len(noms_ray3D)):
#     tomographies.append(noms_ray3D[k])
# tomographies.pop()


# # Liste opacitees issues de Sart_1_ite


# opacitees = []
# opacity_folder = user_path+'opacities/'
# # Permet de synchroniser les matrices et les entrees tomo pour plus tard.
# liste = natsorted(np.array(os.listdir(opacity_folder)))

# # Rajouter CD sur lesquelles prendre
# index = int(fichier.split("_")[1])
# matrix_used = int(fichier.split("_")[3][0])
# opacite = np.load(opacity_folder+liste[index])


# # Create Sart object
# sart = Sart_py()

# sart.verbose = 1
# sart.tomographies = tomographies
# sart.iterations = 100


# sart.nvx = nvx
# sart.nvy = nvy
# sart.nvz = nvz
# sart.nxr = [1] * len(tomographies)
# sart.nyr = [1] * len(tomographies)
# sart.nttr = [100] * len(tomographies)
# sart.ntpr = [100] * len(tomographies)
# sart.learning_rate_mode = 1
# sart.learning_rate_init = 750
# sart.learning_rate_multiplier = 0.967441  # 1
# sart.max_coeff_divisor = 1000


# sart.hamming_window_norm_mode = 1
# sart.ray_length_norm_mode = 0
# sart.ray_cumul_norm_mode = 0
# sart.muon_flux_norm_mode = 0


# folder = user_path+'sortie_sart_rn/'
# title = 'sart' +\
#     '_h'+str(sart.hamming_window_norm_mode) +\
#     '_rl'+str(sart.ray_length_norm_mode) +\
#     '_rc'+str(sart.ray_cumul_norm_mode) +\
#     '_p'+str(len(tomographies)) +\
#     '_i'+str(sart.iterations) +\
#     '_lri'+str(sart.learning_rate_init) +\
#     '_lrm'+str(sart.learning_rate_multiplier)

# sart.count_coefficient()
# sart.read_files()
# sart.opacity_target = opacite
# sart.muon_flux = np.ones_like(sart.opacity_target)


# sart.iterate_b(100)  # sart.iterations)


# D = sart.density.reshape((nvx, nvy, nvz), order='F')
# np.save(user_path+'output_sart_rn/Output_' +
#         str(index)+'_Matrice_'+str(matrix_used), D)


# display_2(D, title)

# 1/0


# D = sart.delta_density.reshape((nvx, nvy, nvz), order='F')


# display_2(D, title)

# print(fichier)
# print(liste[index])

# # To see the output with slicer and projections from displayer


# plt.matshow(sart.opacity_target.reshape(
#     (-1, 10000)).reshape((-1, 100, 100), order='F').reshape((-1, 100)))
# plt.matshow(sart.opacity_projected.reshape(
#     (-1, 10000)).reshape((-1, 100, 100), order='F').reshape((-1, 100)))
# plt.matshow(sart.opacity_error.reshape(
#     (-1, 10000)).reshape((-1, 100, 100), order='F').reshape((-1, 100)))
# plt.matshow(sart.muon_flux.reshape(
#     (-1, 10000)).reshape((-1, 100, 100), order='F').reshape((-1, 100)))


# space_x_resolution = [-20, 20, 160]
# space_y_resolution = [-15, 15, 120]
# space_z_resolution = [0, 35, 140]
# xAxis = np.linspace(
#     space_x_resolution[0], space_x_resolution[1], space_x_resolution[2])
# yAxis = np.linspace(
#     space_y_resolution[0], space_y_resolution[1], space_y_resolution[2])
# zAxis = np.linspace(
#     space_z_resolution[0], space_z_resolution[1], space_z_resolution[2])
# y, x, z = np.meshgrid(yAxis, xAxis, zAxis)
# x = x.flatten()
# y = y.flatten()
# z = z.flatten()
# direction = 2


# matrice = Displayer(user_path+'output_sart_rn/Output_' +
#                     str(index)+'_Matrice_'+str(matrix_used)+".npy", x, y, z, direction)
# matrice.slicer()
# matrice.projections()
