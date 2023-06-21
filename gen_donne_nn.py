import numpy as np
import matplotlib.pyplot as plt
from natsort import natsorted
import random
from Displayer import Displayer
import uproot
import os
import tensorflow as tf
import random as rd


from sart_1_ite import Sart_1ite
from sart_rn import Sart_rn
from generation_modele import Generation_modele
from generation_composants_matrices import Component_Generation
from tomo_rn import Tomography_rn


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


def display_tomo(title, opacity, muonflux, os_muonflux, distmat_red, distmat_col, distmat_ysm):
    fig, (ax1, ax2, ax2b, ax3, ax4, ax5) = plt.subplots(1, 6, figsize=(20, 5))

    ax1.matshow(opacity)
    ax1.set_title('opacity')

    ax2.matshow(muonflux)
    ax2.set_title('muonflux')

    ax2b.matshow(os_muonflux)
    ax2b.set_title('o.sky muonflux')

    ax3.hist(distmat_red, 50)
    ax3.set_title('distmat_red')

    ax4.hist(distmat_col, 50)
    ax4.set_title('distmat_col')

    ax5.hist(distmat_ysm, 50)
    ax5.set_title('distmat_ysm')

    fig.tight_layout()
    plt.savefig(title+'.png')
    # plt.show()
    plt.close()

    #############################################


class Creation:

    def __init__(self):

        self.nx = nx
        self.ny = ny
        self.nz = nz

    def generate_components():

        generation = Component_Generation(
            user_path, nx, ny, nz, model_density_path)
        generation.separation_matrice_element()  # Separe en densité la matrice
        generation.enrengistre_sous_matrice()

    def generate_tomographies():

        generation_tomo_rn = Tomography_rn(user_path)
        generation_tomo_rn.launch()

    def generate_new_density_model(self, min_rho=1, max_rho=10, coeff_translation=0.1):

        self.coeff_translation = coeff_translation

        def chang_densite_uniforme(matrice, min_rho, max_rho):

            coeff = rd.random()

            nv_rho = min_rho+(max_rho-min_rho)*coeff

            return matrice*nv_rho

        def translation_aleat(matrice):

            nouvellemat = np.zeros((self.nx, self.ny, self.nz))

            sens_x, sens_y, sens_z = rd.choice(
                [-1, 1]), rd.choice([-1, 1]), rd.choice([-1, 1])

            coeff = self.coeff_translation*rd.random()

            dx, dy, dz = int(np.shape(nouvellemat)[0])*coeff*sens_x, int(np.shape(
                nouvellemat)[1])*coeff*sens_y, int(np.shape(nouvellemat)[2])*coeff*sens_z

            position = np.where(matrice != 0)
            position = position[0]+dx, position[1]+dy, position[2]+dz

            position[0][position[0] >= self.nx-1] = self.nx-1
            position[1][position[1] >= self.ny-1] = self.ny-1
            position[2][position[2] >= self.nz-1] = self.nz-1
            position[0][position[0] <= 0] = 0
            position[1][position[1] <= 0] = 0
            position[2][position[2] <= 0] = 0

            x, y, z = position
            nouvellemat[x.astype(int), y.astype(int), z.astype(int)] = 1

            return nouvellemat

        def count(stop):
            i = 0
            while i < stop:
                yield i
                i += 1

        path_composant = user_path+"composant_separes/"

        liste_composant_ = (os.listdir(path_composant))
        random.shuffle(liste_composant_)
        lengh = len(liste_composant_)

        matrix_to_fill = np.zeros((nx, ny, nz))

        ds_counter = tf.data.Dataset.from_generator(
            count, args=[lengh], output_types=tf.int32, output_shapes=(), )
        for k in ds_counter.repeat().batch(1).take(lengh):

            if (int(liste_composant_[int(k)].split("_")[2])) != 0:

                # print(path_composant+liste_composant_[int(k)])

                matrice_to_modify = np.load(
                    path_composant+liste_composant_[int(k)])

                matrice_to_modify = translation_aleat(matrice_to_modify)

                matrice_to_modify = chang_densite_uniforme(
                    matrice_to_modify, min_rho, max_rho)

                matrix_to_fill = matrix_to_fill + \
                    (matrix_to_fill == False)*(matrice_to_modify)

        matrix_to_fill[matrix_to_fill == 0] = 0.00120479
        self.new_density_matrix = matrix_to_fill

    def generate_opacity_used_by_sart(self, number_tomo=10):

        generation_opacity_used_by_sart = Sart_1ite(user_path)
        generation_opacity_used_by_sart.load_map(self.new_density_matrix)
        generation_opacity_used_by_sart.load_tomo(number_tomo,random=True)
        opacity_used_by_sart = generation_opacity_used_by_sart.launch()

        self.opacity_used_by_sart = opacity_used_by_sart[0]
        self.tomographies_used = opacity_used_by_sart[1]

    def generate_output_sart(self, opacity, tomographies, number_iteration=100, learning_rate_init=750,
                             lr_rate_multiploer=0.967441, max_coeff_divisor=1000):

        generation_density_map_sart = Sart_rn(user_path)
        generation_density_map_sart.opacity = opacity
        generation_density_map_sart.tomographies = tomographies
        self.density_map_sart = generation_density_map_sart.launch(
            number_iteration, learning_rate_init, lr_rate_multiploer, max_coeff_divisor)
        # Creation de la matrice


nx, ny, nz = 160, 120, 140
user_path = "/home/jv275250/Code_Git/ML3dRec/"
model_density_path = user_path + "maps/G2_VoxelMaxDensity_250mm_woCoordinates.root"
number_file_created = 1


#########################################################

liste_components = user_path+"composant_separes"

nb_composant = len(os.listdir(liste_components))
if nb_composant < 2:

    Creation.generate_components()  # Même processus - unique
print("Generation_component finished")

#########################################################

liste_tomo = user_path+"tomographies"
nb_tomo = len(os.listdir(liste_tomo))
if nb_tomo <= 46:

    Creation.generate_tomographies()  # Même processus - unique
print("Generation_tomographies finished")

#########################################################

for i in range(number_file_created):

    generation_donne = Creation()
    generation_donne.generate_new_density_model(
        min_rho=1, max_rho=10, coeff_translation=0.1)
    new_density_matrix = generation_donne.new_density_matrix

    print("Matrice generated")

    generation_donne.generate_opacity_used_by_sart(number_tomo=12)
    opacity_used_by_sart = generation_donne.opacity_used_by_sart
    tomographies_used = generation_donne.tomographies_used

    print("Tomographies et Opacity generated")

    generation_donne.generate_output_sart(opacity_used_by_sart, tomographies_used, number_iteration=100,
                                          learning_rate_init=750, lr_rate_multiploer=0.967441, max_coeff_divisor=1000)

    print("SART has finished")

    density_map_sart = generation_donne.density_map_sart

    file_to_save = np.array(
        (new_density_matrix, opacity_used_by_sart, tomographies_used, density_map_sart),)
    folder_output = user_path+"input_nn"
    nb_element = len(os.listdir(folder_output))
    np.save(user_path+"input_nn/input_"+str(nb_element), file_to_save)


# First element is the densty_map generated from the model
# Second element is the opacity generated through the chosen telescpês
# Third element is the list of telescopes used
# Fourth element is the density_map fond by SART with the opacities

# When loading the file, use allow_pickle=True
