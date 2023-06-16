import numpy as np
import random as rd
import os
from natsort import natsorted
from Displayer import Displayer

# Variables


user_path = "/home/jv275250/Code_Git/ML3dRec/"


class Generation_modele:

    def __init__(self, N=10):  # N= number of matrix created

        self.N = N

    def reconstitution(self):

        def chang_densite_uniforme(matrice):

            coeff = rd.random()

            min_rho = 1
            max_rho = 10

            Nv_rho = min_rho+(max_rho-min_rho)*coeff

            return matrice*Nv_rho

        def translation_aleat(matrice):

            nouvellemat = np.zeros((160, 120, 140))

            sens_x, sens_y, sens_z = rd.choice(
                [-1, 1]), rd.choice([-1, 1]), rd.choice([-1, 1])
            coeff = 0.1*rd.random()
            dx, dy, dz = int(np.shape(nouvellemat)[0])*coeff*sens_x, int(np.shape(
                nouvellemat)[1])*coeff*sens_y, int(np.shape(nouvellemat)[2])*coeff*sens_z

            position = np.where(matrice != 0)
            position = position[0]+dx, position[1]+dy, position[2]+dz

            position[0][position[0] >= 159] = 159
            position[1][position[1] >= 119] = 119
            position[2][position[2] >= 139] = 139
            position[0][position[0] <= 0] = 0
            position[1][position[1] <= 0] = 0
            position[2][position[2] <= 0] = 0

            x, y, z = position
            nouvellemat[x.astype(int), y.astype(int), z.astype(int)] = 1

            return nouvellemat

        path_mat = user_path+'composant_separes/'


        for k in range(self.N):
            
            list_for_index = os.listdir(user_path+'new_matrix/')

            print("Hello")
            if len(list_for_index) != 0:
                index = int(natsorted(list_for_index)
                            [-1].split("_")[1].split(".")[0]) + 1
            else:
                index = 0
            print(index)
            

            matrix_save = np.zeros((160, 120, 140))
            
            np.save(
                user_path+'new_matrix/matrice_'+str(index)+"_.npy", matrix_save)

            liste = os.listdir(path_mat)
            rd.shuffle(liste)

            for j in range(len(liste)):  # Shuffle à pettre

                if (int(liste[j].split("_")[2])) != 0:

                    matrix = np.load(path_mat+str(liste[j]))

                    matrix = translation_aleat(matrix)

                    matrix = chang_densite_uniforme(matrix)

                    # matrice=chang_densite_pourcent(matrice)

                    matrix_save = matrix_save + (matrix_save == False)*(matrix)

            # Remplit le vide par de l'air
            matrix_save[matrix_save == 0] = 0.00120479
            np.save(
                user_path+'new_matrix/matrice_'+str(index)+"_.npy", matrix_save)
            print("Fini")

Generation_new_matrix = Generation_modele(50)
Generation_new_matrix.reconstitution()


# ----------------------------------------------------------------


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
# direction = 2  # Modifie la selection

# Matrice = Displayer(
#     '/home/jv275250/Code_Git/ML3dRec/new_matrix/matrice_0.npy', x, y, z, direction)
# Matrice.projections()
# Matrice.slicer()


# # ----------------------------------------------------------------


# # Ancien code à partir de là


# # Passse les rho à une autre valeur aleatoire entre min et max pour
# def chang_densite_uniforme(matrice):

#     coeff = rd.random()

#     min_rho = 1
#     max_rho = 10

#     Nv_rho = min_rho+(max_rho-min_rho)*coeff

#     return matrice*Nv_rho


# def translation_aleat(matrice):

#     nouvellemat = np.zeros((160, 120, 140))

#     sens_x, sens_y, sens_z = rd.choice(
#         [-1, 1]), rd.choice([-1, 1]), rd.choice([-1, 1])
#     coeff = 0.1*rd.random()
#     dx, dy, dz = int(np.shape(nouvellemat)[0])*coeff*sens_x, int(np.shape(
#         nouvellemat)[1])*coeff*sens_y, int(np.shape(nouvellemat)[2])*coeff*sens_z

#     position = np.where(matrice != 0)
#     position = position[0]+dx, position[1]+dy, position[2]+dz

#     position[0][position[0] >= 159] = 159
#     position[1][position[1] >= 119] = 119
#     position[2][position[2] >= 139] = 139
#     position[0][position[0] <= 0] = 0
#     position[1][position[1] <= 0] = 0
#     position[2][position[2] <= 0] = 0

#     x, y, z = position
#     nouvellemat[x.astype(int), y.astype(int), z.astype(int)] = 1

#     return nouvellemat


# # Rajoter une cd pour rajouter des matrices au lieu d'en faire directement 1000

# def reconstitution(N):

#     path_mat = user_path+'composant_separes/'

#     list_for_index = os.listdir(user_path+'new_matrix/')
#     if len(list_for_index)!=0:
#         index = int(natsorted(list_for_index)[-1].split("_")[1].split(".")[0])
#     else:
#         index=0
#     for k in range(N):

#         matrix_save = np.zeros((160, 120, 140))

#         liste = os.listdir(path_mat)
#         rd.shuffle(liste)

#         for j in range(len(liste)):  # Shuffle à pettre

#             if (int(liste[j].split("_")[2])) != 0:

#                 matrix = np.load(path_mat+str(liste[j]))

#                 matrix = translation_aleat(matrix)

#                 matrix = chang_densite_uniforme(matrix)

#                 # matrice=chang_densite_pourcent(matrice)

#                 matrix_save = matrix_save + (matrix_save == False)*(matrix)

#         # Remplit le vide par de l'air
#         matrix_save[matrix_save == 0] = 0.00120479
#         np.save(
#             user_path+'new_matrix/matrice_'+str(k+index)+".npy", matrix_save)


# reconstitution(5)
