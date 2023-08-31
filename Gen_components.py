import numpy as np
import uproot
import os


# Parameters


class Gen_components:

    """
    Prend un modèle original et decoupe le modèle en pièces. Une pièce est un element de même densité et relié physiquement aux points de la matrice
    """

    def __init__(self, user_path, parts_path, component_path, densities_path, nvx=160, nvy=120, nvz=140, chemin_modele="/home/jv275250/Code_Git/ML3dRec/maps/G2_VoxelMaxDensity_250mm_woCoordinates.root"):

        self.user_path = user_path
        self.model_path = chemin_modele
        self.parts_path = parts_path
        self.densities_path = densities_path
        self.component_path = component_path

        opacite = [str(chemin_modele)]  # a modifier pour le 50mm.
        opa_root = uproot.open(opacite[-1])  # FIchier charge
        extract = np.array(opa_root['Density']) .reshape(
            nvx, nvy, nvz, order='F')

        self.matrix_main = extract

    def separation_matrice_element(self):

        densite = np.unique(self.matrix_main)
        separated_matrix = []

        for k in range(len(densite)):

            temp_matrix = np.copy(self.matrix_main)
            # 1.20479e-03 # 0 ou la densite de l'air, peu importe
            temp_matrix[self.matrix_main != densite[k]] = 0
            # matrice_temp[matrice == densite[k]] = densite[k]
            temp_matrix[self.matrix_main == densite[k]] = 1
            separated_matrix.append(temp_matrix)

            np.save(
                self.parts_path+"matrice_element_"+str(k), temp_matrix)
            file = open(
                self.densities_path+'densite_element_'+str(k)+".txt", 'w')
            file.write(str(densite[k]))
            file.close()

    def enrengistre_sous_matrice(self):

        def dfs(matrice, x, y, z, visited):
            coord = [(x, y, z)]
            visited[x][y][z] = True
            island = []

            while coord:
                x, y, z = coord.pop()
                island.append((x, y, z))

                neighbors = [[x-1, y-1, z-1],
                             [x-1, y-1, z],
                             [x-1, y-1, z+1],
                             [x-1, y, z-1],
                             [x-1,  y, z],
                             [x-1, y, z+1],
                             [x-1, y+1, z-1],
                             [x-1, y+1, z],
                             [x-1, y+1, z+1],
                             [x, y-1, z-1],
                             [x, y-1, z],
                             [x, y-1, z+1],
                             [x, y, z-1],
                             [x, y, z+1],
                             [x, y+1, z-1],
                             [x, y+1, z],
                             [x, y+1, z+1],
                             [x+1, y-1, z-1],
                             [x+1, y-1, z],
                             [x+1, y-1, z+1],
                             [x+1, y, z-1],
                             [x+1, y, z],
                             [x+1, y, z+1],
                             [x+1, y+1, z-1],
                             [x+1, y+1, z],
                             [x+1, y+1, z+1]]

                for nx, ny, nz in neighbors:
                    if 0 <= nx < len(matrice) and 0 <= ny < len(matrice[0]) and 0 <= nz < len(matrice[0][0]) and matrice[nx][ny][nz] == 1 and not visited[nx][ny][nz]:
                        coord.append((nx, ny, nz))
                        visited[nx][ny][nz] = True

            return island

        path = self.user_path+'elements_separes/'
        ext = ('.npy',)
        print("Début")
        for files in os.listdir(path):
            if files.endswith(ext):
                matrice_elem = np.load(path+files)
                print("Load")
                visited = [[[False for _ in range(len(matrice_elem[0][0]))] for _ in range(
                    len(matrice_elem[0]))] for _ in range(len(matrice_elem))]

                island_index = 0
                for x in range(len(matrice_elem)):
                    for y in range(len(matrice_elem[0])):
                        for z in range(len(matrice_elem[0][0])):
                            if matrice_elem[x][y][z] == 1 and not visited[x][y][z]:
                                island = dfs(matrice_elem, x, y, z, visited)
                                island_index += 1

                                matrice_ile = np.zeros_like(matrice_elem)

                                for coord in island:
                                    xx, yy, zz = coord
                                    matrice_ile[xx][yy][zz] = matrice_elem[xx][yy][zz]
                                np.save(self.component_path +
                                        str(files.split(".")[0]) + "_composant_" + str(island_index), matrice_ile)


""" nx, ny, nz = 160, 120, 140
user_path = "/home/jv275250/Code_Git/ML3dRec/"
model_density_path = user_path + "maps/G2_VoxelMaxDensity_250mm_woCoordinates.root"


Generation=Component_Generation(user_path,nx,ny,nz,model_density_path)
Generation.separation_matrice_element() # Separe en densité la matrice
Generation.enrengistre_sous_matrice() # Separe les densités en composants. 
 """
