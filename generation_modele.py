import numpy as np
import random as rd
import os
from natsort import natsorted
from Displayer import Displayer

# Variables




class Generation_modele:

    def __init__(self,user_path, N=10, nx=160, ny=120, nz=140 ):  # N= number of matrix created

        self.N = N
        self.nx, self.ny, self.nz = nx, ny, nz

        self.user_path = user_path
        
    def reconstitution(self):

        def chang_densite_uniforme(matrice):

            coeff = rd.random()

            min_rho = 1
            max_rho = 10

            Nv_rho = min_rho+(max_rho-min_rho)*coeff

            return matrice*Nv_rho

        def translation_aleat(matrice):

            nouvellemat = np.zeros((self.nx, self.ny, self.nz))

            sens_x, sens_y, sens_z = rd.choice(
                [-1, 1]), rd.choice([-1, 1]), rd.choice([-1, 1])
            coeff = 0.1*rd.random()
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

        N = self.N

        path_mat = self.user_path+'composant_separes/'
        list_for_index = os.listdir(self.user_path+'new_matrix/')
        if len(list_for_index) != 0:
            index = int(natsorted(list_for_index)
                        [-1].split("_")[1].split(".")[0])
        else:
            index = 0

        for k in range(N):

            matrix_save = np.zeros((self.nx, self.ny, self.nz))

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
            self.matrice = matrix_save

            list_for_index = os.listdir(self.user_path+'new_matrix/')
            if len(list_for_index) != 0:
                index = int(natsorted(list_for_index)
                            [-1].split("_")[1].split(".")[0])
                np.save(
                    self.user_path+'new_matrix/matrice_'+str(index+1)+".npy", matrix_save)

            else:
                index = 0
                np.save(
                    self.user_path+'new_matrix/matrice_'+str(index)+".npy", matrix_save)

""" 
N = 10
nx = 160
ny = 120
nz = 140
user_path="/home/jv275250/Code_Git/ML3dRec/"

Generation_new_matrix = Generation_modele(user_path,N, nx, ny, nz)
Generation_new_matrix.reconstitution()
print("imprimé") """

