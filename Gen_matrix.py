import numpy as np
import matplotlib.pyplot as plt
import os
import random as rd
from scipy.ndimage import rotate as scipy_rotate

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


def padding_gen(center, size, for_cropping=False):
    left = max(0, size-2*center)
    right = max(0, -size+2*center)
    if for_cropping:
        if left == 0:
            left = None
        right = -right
        if right == 0:
            right = None
    return [left, right]


def rotate(matrix, kw):

    minimum_size_ = kw["minimum_size"]
    if len(np.transpose(np.nonzero(matrix))) > minimum_size_:
        max_angle = kw["angle_rot_max"]
        min_angle = kw["angle_rot_min"]

        degrees = rd.uniform(min_angle, max_angle)
        axis = rd.choice([0, 1, 2])
        center = rd.choice(np.transpose(np.nonzero(matrix)))

        assert axis in [0, 1, 2]
        padding = [
            padding_gen(center[0], matrix.shape[0]) if axis != 0 else [0, 0],
            padding_gen(center[1], matrix.shape[1]) if axis != 1 else [0, 0],
            padding_gen(center[2], matrix.shape[2]) if axis != 2 else [0, 0],]

        cropping = [
            padding_gen(center[0], matrix.shape[0],
                        for_cropping=True) if axis != 0 else [0, 0],
            padding_gen(center[1], matrix.shape[1],
                        for_cropping=True) if axis != 1 else [0, 0],
            padding_gen(center[2], matrix.shape[2], for_cropping=True) if axis != 2 else [0, 0],]

        extd_matrix = np.pad(matrix, padding, 'constant')

        rotated_matrix = np.zeros_like(extd_matrix)

        for i in range(extd_matrix.shape[axis]):
            mat_slice = extd_matrix[i, :, :] if axis == 0 else (
                extd_matrix[:, i, :] if axis == 1 else extd_matrix[:, :, i])
            rotated_slice = scipy_rotate(
                mat_slice, angle=degrees, reshape=False)

            if axis == 0:
                rotated_matrix[i, :, :] = rotated_slice
            if axis == 1:
                rotated_matrix[:, i, :] = rotated_slice
            if axis == 2:
                rotated_matrix[:, :, i] = rotated_slice

        R = np.zeros_like(matrix)

        if axis == 0:
            for i in range(R.shape[axis]):
                R[i, :, :] = rotated_matrix[padding[0][0]+i, cropping[1]
                                            [0]:cropping[1][1], cropping[2][0]:cropping[2][1]]
        elif axis == 1:
            for i in range(R.shape[axis]):
                R[:, i, :] = rotated_matrix[cropping[0][0]:cropping[0]
                                            [1], padding[1][0]+i, cropping[2][0]:cropping[2][1]]
        else:  # axis==2
            for i in range(R.shape[axis]):
                R[:, :, i] = rotated_matrix[cropping[0][0]:cropping[0]
                                            [1], cropping[1][0]:cropping[1][1], padding[2][0]+i]

        print("Rot")
        R = R/np.max(R)
        R[R < 0] = 0
        return R
    else:
        return matrix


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


def make_hole(matrix, kw):

    coeff_hole = kw["coeff_hole"]
    min_size = kw["min_size_hole"]
    nb_hole = kw["number_hole"]

    size = len(np.nonzero(matrix)[0])

    for k in range(nb_hole):

        if size > min_size:

            nx, ny, nz = np.shape(matrix)

            middle = rd.choice(np.transpose(np.nonzero(matrix)))

            coeff = coeff_hole*rd.random()

            hole_size_x, hole_size_y, hole_size_z = int(np.shape(matrix)[0])*coeff, int(np.shape(
                matrix)[1])*coeff, int(np.shape(matrix)[2])*coeff

            for i in range(int(middle[0]-hole_size_x/2), int(middle[0]+hole_size_x/2)):
                for j in range(int(middle[1]-hole_size_y/2), int(middle[1]+hole_size_y/2)):
                    for k in range(int(middle[2]-hole_size_z/2), int(middle[2]+hole_size_z/2)):
                        if 0 < i < nx and 0 < j < ny and 0 < k < nz:
                            matrix[i][j][k] = 0.00120479
            print("Trou réalisé")

    return matrix


def affaissement(matrix, kw):

    minimum_size_affaissement = kw["minimum_size"]
    gradient_affaissement = kw["gradient_affaissement"]

    pos = np.nonzero(matrix)

    if len(np.transpose(np.nonzero(matrix))) > minimum_size_affaissement:
        x_min = np.min(pos[0])
        x_max = np.max(pos[0])
        y_min = np.min(pos[1])
        y_max = np.max(pos[1])
        z_min = np.min(pos[2])
        z_max = np.max(pos[2])
        diffz = z_max-z_min

        for x in range(x_min, x_max):
            for y in range(y_min, y_max):
                for z in range(z_min, z_max):
                    matrix[x][y][z] = matrix[x][y][z] * \
                        (2*gradient_affaissement/(diffz) *
                         (z-z_min)+(1-gradient_affaissement))

    return matrix


#############################################


class Gen_new_matrix:

    """ Using functions defines ahead of the class, modify a model by using pieces of it in an other folder """

    def __init__(self, model_density_path, user_path, output_path, maps_path, tomographies_path, parts_path, component_path, densities_path, nx=160, ny=120, nz=140, liste_tomo=[], generate_function=[], generate_args=[], post_function=[]):

        self.nx = nx
        self.ny = ny
        self.nz = nz
        self.model_density_path = model_density_path
        self.user_path = user_path
        self.output_path = output_path
        self.maps_path = maps_path
        self.tomographies_path = tomographies_path
        self.parts_path = parts_path
        self.component_path = component_path
        self.densities_path = densities_path
        self.liste_tomo = liste_tomo
        self.new_density_matrix = []
        self.opacity_used_by_sart = []
        self.tomographies_used = []
        self.density_map_sart = []

    def generate_components(self):

        generation = Gen_components(
            self.user_path, self.parts_path,  self.component_path, self.densities_path, self.nx, self.ny, self.nz, self.model_density_path)
        generation.separation_matrice_element()  # Separe en densité la matrice
        generation.enrengistre_sous_matrice()

    def generate_tomographies(self):

        generation_tomo_rn = Gen_tomo(
            self.user_path, self.maps_path, self.tomographies_path, self.nx, self.ny, self.nz)
        generation_tomo_rn.launch()

    def generate_new_density_model(self, generate_function, generate_args, post_function):

        component_path = self.component_path

        liste_composant_ = (os.listdir(component_path))
        rd.shuffle(liste_composant_)
        lengh = len(liste_composant_)

        matrix_to_fill = np.zeros((self.nx, self.ny, self.nz))
        mmm = np.zeros((self.nx, self.ny, self.nz))

        for k in range(lengh):

            if len(liste_composant_[k]) > 30:

                if (int(liste_composant_[int(k)].split("_")[2])) != 0:

                    matrice_to_modify = np.load(
                        component_path+liste_composant_[int(k)])

                    for i in range(len(generate_function)):
                        matrice_to_modify = generate_function[i](
                            matrice_to_modify, generate_args)

                    matrix_to_fill = matrix_to_fill + matrice_to_modify
                    #     (matrix_to_fill == False)*(matrice_to_modify)

                    mmm = mmm + (matrice_to_modify > 0.00120479)

        for f in range(len(post_function)):
            matrix_to_fill = post_function[f](matrix_to_fill, generate_args)
        matrix_to_fill[matrix_to_fill == 0] = 0.00120479
        mmm[mmm == 0] = 1
        matrix_to_fill = matrix_to_fill/mmm

        self.new_density_matrix = matrix_to_fill

        return self.new_density_matrix

    def projection(self, new_density_matrix, number_tomo):

        projection = Projection(
            self.user_path, self.tomographies_path, self.nx, self.ny, self.nz)
        projection.load_map(new_density_matrix)
        projection.load_tomo(number_tomo, self.liste_tomo)

        self.tomographies_used = projection.tomographies
        self.model_density_project = projection.model_density

        projection.launch(
            self.tomographies_used, self.model_density_project)

        self.opacity_used_by_sart = projection.opacity_projected
        
        return self.opacity_used_by_sart,self.tomographies_used

    def generate_output_sart(self, opacity, tomographies, number_iteration=200, learning_rate_init=750,
                             lr_rate_multiploer=0.967441, max_coeff_divisor=1000):

        generation_density_map_sart = Sart(self.user_path)
        self.density_map_sart = generation_density_map_sart.launch(
            opacity, tomographies, number_iteration, learning_rate_init, lr_rate_multiploer, max_coeff_divisor)
        # Creation de la matrice

        return self.density_map_sart

    def save_data(self,density_matrix, name_file):

        file_to_save = np.array(
            (density_matrix, self.opacity_used_by_sart, self.tomographies_used, self.density_map_sart))
        nb_element = len(os.listdir(self.output_path))
        np.save(self.output_path + name_file +
                str(nb_element)+"_.npy", file_to_save)
