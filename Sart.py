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


class Sart:

    def __init__(self, user_path):

        self.user_path = user_path
        self.nvx, self.nvy, self.nvz = 160, 120, 140
        self.nv_xyz_desc = 'nv_'+str(self.nvx) + \
            '_'+str(self.nvy)+'_'+str(self.nvz)
        self.tomographies = []
        self.opacity = []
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

        opacity_folder = self.user_path+'opacities/'
        # Permet de synchroniser les matrices et les entrees tomo pour plus tard.
        liste = natsorted(np.array(os.listdir(opacity_folder)))

        # Rajouter CD sur lesquelles prendre
        index = int(self.fichier.split("_")[1])
        matrix_used = int(self.fichier.split("_")[3][0])
        opacity = np.load(opacity_folder+liste[index])

        self.opacity = opacity
        self.matrix_used = matrix_used
        self.index = index

    def launch(self, number_iteration, learning_rate_init=750, lr_rate_multiploer=0.967441, max_coeff_divisor=1000):

        sart = Sart_py()

        sart.verbose = 1
        sart.tomographies = self.tomographies
        sart.iterations = number_iteration

        sart.nvx = self.nvx
        sart.nvy = self.nvy
        sart.nvz = self.nvz
        sart.nxr = [1] * len(self.tomographies)
        sart.nyr = [1] * len(self.tomographies)
        sart.nttr = [100] * len(self.tomographies)
        sart.ntpr = [100] * len(self.tomographies)
        sart.learning_rate_mode = 1
        sart.learning_rate_init = learning_rate_init
        sart.learning_rate_multiplier = lr_rate_multiploer  # 1
        sart.max_coeff_divisor = max_coeff_divisor

        sart.hamming_window_norm_mode = 1
        sart.ray_length_norm_mode = 0
        sart.ray_cumul_norm_mode = 0
        sart.muon_flux_norm_mode = 0

        sart.count_coefficient()
        sart.read_files()
        sart.opacity_target = self.opacity
        sart.muon_flux = np.ones_like(sart.opacity_target)

        D = sart.density.reshape((self.nvx, self.nvy, self.nvz), order='F')

        sart.dealloc()

        return D

        # np.save(self.user_path+'output_sart_rn/Output_' +
        #         str(self.index)+'_Matrice_'+str(self.matrix_used), D)

        # display_2(D, title)

# nx, ny, nz = 160, 120, 140
# user_path = "/home/jv275250/Code_Git/ML3dRec/"
# model_density_path = user_path + "maps/G2_VoxelMaxDensity_250mm_woCoordinates.root"
# N = 10

# generation_rn = Sart_rn(user_path)
# generation_rn.load_opacity()
# generation_rn.load_tomo()
# generation_rn.launch()
