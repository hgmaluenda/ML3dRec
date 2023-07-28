import numpy as np
import matplotlib.pyplot as plt
from natsort import natsorted
import random
import uproot
import os
import random as rd


from Projection import Projection
from Sart import Sart
from Gen_components import Gen_components
from Gen_tomo import Gen_tomo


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

# Fonctions reconstruction


def chang_densite_uniforme(matrice, kw):
    min_rho = kw["min_rho"]
    max_rho = kw["max_rho"]

    coeff = rd.random()

    nv_rho = min_rho+(max_rho-min_rho)*coeff

    return matrice*nv_rho


def translation_aleat(matrice, kw):

    nx = kw["nx"]
    ny = kw["ny"]
    nz = kw["nz"]
    coeff_translation = kw["coeff_translation"]

    nouvellemat = np.zeros((nx, ny, nz))

    sens_x, sens_y, sens_z = rd.choice(
        [-1, 1]), rd.choice([-1, 1]), rd.choice([-1, 1])

    coeff = coeff_translation*rd.random()

    dx, dy, dz = int(np.shape(nouvellemat)[0])*coeff*sens_x, int(np.shape(
        nouvellemat)[1])*coeff*sens_y, int(np.shape(nouvellemat)[2])*coeff*sens_z

    position = np.where(matrice != 0)
    position = position[0]+dx, position[1]+dy, position[2]+dz

    position[0][position[0] >= nx-1] = nx-1
    position[1][position[1] >= ny-1] = ny-1
    position[2][position[2] >= nz-1] = nz-1
    position[0][position[0] <= 0] = 0
    position[1][position[1] <= 0] = 0
    position[2][position[2] <= 0] = 0

    x, y, z = position
    nouvellemat[x.astype(int), y.astype(int), z.astype(int)] = 1

    return nouvellemat


def make_hole(matrix,kw):
    
    coeff_hole = kw["coeff_hole"]
    min_size = kw["min_size_hole"]
    
    size=len(np.nonzero(matrix)[0])
    
    if size > min_size:
        
        nx,ny,nz = np.shape(matrix)
        
        middle=rd.choice(np.transpose(np.nonzero(matrix)))
        

        coeff = coeff_hole*rd.random()

        hole_size_x, hole_size_y, hole_size_z = int(np.shape(matrix)[0])*coeff, int(np.shape(
            matrix)[1])*coeff, int(np.shape(matrix)[2])*coeff
        
        for i in range (int(middle[0]-hole_size_x/2),int(middle[0]+hole_size_x/2)):
            for j in range (int(middle[1]-hole_size_y/2),int(middle[1]+hole_size_y/2)):
                for k in range (int(middle[2]-hole_size_z/2),int(middle[2]+hole_size_z/2)):
                    if 0 < i < nx and 0 < j < ny and 0 < k < nz:
                        matrix[i][j][k]= 0.00120479
        
    
    return matrix




#############################################


class Gen_data_nn:

    def __init__(self, model_density_path, user_path, output_path, nx, ny, nz, liste_tomo,generate_function, generate_args):

        self.nx = nx
        self.ny = ny
        self.nz = nz
        self.model_density_path = model_density_path
        self.user_path = user_path
        self.output_path = output_path
        self.liste_tomo=liste_tomo
        self.new_density_matrix = []
        self.opacity_used_by_sart = []
        self.tomographies_used = []
        self.density_map_sart = []
        
        

    def generate_components(self):

        generation = Gen_components(
            self.user_path, self.nx, self.ny, self.nz, self.model_density_path)
        generation.separation_matrice_element()  # Separe en densité la matrice
        generation.enrengistre_sous_matrice()

    def generate_tomographies(self):

        generation_tomo_rn = Gen_tomo(
            self.user_path, self.nx, self.ny, self.nz)
        generation_tomo_rn.launch()

    def generate_new_density_model(self, generate_function, generate_args):


        generate_function = generate_function
        generate_args = generate_args

        path_composant = self.user_path+"composant_separes/"

        liste_composant_ = (os.listdir(path_composant))
        random.shuffle(liste_composant_)
        lengh = len(liste_composant_)

        matrix_to_fill = np.zeros((self.nx, self.ny, self.nz))

        for k in range(lengh):

            if (int(liste_composant_[int(k)].split("_")[2])) != 0:

                matrice_to_modify = np.load(
                    path_composant+liste_composant_[int(k)])

                for i in range(len(generate_function)):
                    matrice_to_modify = generate_function[i](
                        matrice_to_modify, generate_args)

                matrix_to_fill = matrix_to_fill + \
                    (matrix_to_fill == False)*(matrice_to_modify)

        matrix_to_fill[matrix_to_fill == 0] = 0.00120479
        self.new_density_matrix = matrix_to_fill

    def generate_opacity_used_by_sart(self, new_density_matrix, number_tomo):

        generation_opacity_used_by_sart = Projection(
            self.user_path, self.nx, self.ny, self.nz)
        generation_opacity_used_by_sart.load_map(new_density_matrix)
        generation_opacity_used_by_sart.load_tomo(number_tomo,self.liste_tomo)

        self.tomographies_used = generation_opacity_used_by_sart.tomographies
        self.model_density_project = generation_opacity_used_by_sart.model_density

        generation_opacity_used_by_sart.launch(
            self.tomographies_used, self.model_density_project)

        self.opacity_used_by_sart = generation_opacity_used_by_sart.opacity_projected

    def generate_output_sart(self, opacity, tomographies, number_iteration, learning_rate_init,
                             lr_rate_multiploer, max_coeff_divisor):

        generation_density_map_sart = Sart(self.user_path)
        self.density_map_sart = generation_density_map_sart.launch(
            opacity, tomographies, number_iteration, learning_rate_init, lr_rate_multiploer, max_coeff_divisor)
        # Creation de la matrice

    def save_data(self):

        file_to_save = np.array(
            (self.new_density_matrix, self.opacity_used_by_sart, self.tomographies_used, self.density_map_sart),)
        nb_element = len(os.listdir(self.output_path))
        np.save(self.output_path + "data_training_nn_" +
                str(nb_element)+"_.npy", file_to_save)
