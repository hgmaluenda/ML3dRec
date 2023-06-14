import numpy as np
import uproot
import os


# Parameters

user_path="/home/jv275250/Code_Git/ML3dRec/"


class Component_Generation:
    def __init__(self):
        
        
        nvx, nvy, nvz = 160, 120, 140   
        chemin_modele='/home/jv275250/Code_Git/ML3dRec/maps/G2_VoxelMaxDensity_250mm_woCoordinates.root'
        
        og_file = chemin_modele # a modifier pour le 50mm.
        opacite = []
        opacite.append(str(og_file))
        opa_root = uproot.open(opacite[-1])  # FIchier charge
        extract = np.array(opa_root['Density'])  # Passage 10000 à 100 100
        matrice = extract.reshape(nvx, nvy, nvz, order='F')
        
        self.matrix_main=matrice
        
        
        
    def separation_matrice_element(self):

        densite = np.unique(self.matrix_main)
        separated_matrix = []

        for k in range(len(densite)):

            temp_matrix = np.copy(self.matrix_main)
            # 1.20479e-03 # 0 ou la densite de l'air, peu importe
            temp_matrix[self.matrix_main != densite[k]] = 0
            #matrice_temp[matrice == densite[k]] = densepsite[k]
            temp_matrix[self.matrix_main == densite[k]] = 1
            separated_matrix.append(temp_matrix)

            np.save(
                user_path+"elements_separes/matrice_element_"+str(k), temp_matrix)
            file = open(
                user_path+'densite_element/densite_element_'+str(k)+".txt", 'w')
            file.write(str(densite[k]))
            file.close()

    
    
    def enrengistre_sous_matrice(self):
        
        def separation_spatiale_ile(matrice):

            def dfs(matrice, x, y, z):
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

            islands = []
            visited = [[[False for _ in range(len(matrice[0][0]))] for _ in range(
                len(matrice[0]))] for _ in range(len(matrice))]

            for x in range(len(matrice)):
                for y in range(len(matrice[0])):
                    for z in range(len(matrice[0][0])):
                        if matrice[x][y][z] == True and not visited[x][y][z]:
                            island = dfs(matrice, x, y, z)
                            islands.append(island)

            mat_element = []

            for island in islands:

                matrice_ile = [[[0 for _ in range(len(matrice[0][0]))] for _ in range(
                    len(matrice[0]))] for _ in range(len(matrice))]

                for coord in island:
                    x, y, z = coord
                    matrice_ile[x][y][z] = matrice[x][y][z]

                mat_element.append(matrice_ile)

            return mat_element
        
        path = user_path+'elements_separes/'
        ext = ('.npy',)
        for files in os.listdir(path):
            if files.endswith(ext):
                matrice_elem = np.load(path+files)
                mat_separee = separation_spatiale_ile(matrice_elem)

                for k in range(len(mat_separee)):
                    np.save(user_path+"composant_separes/" +
                            str(files.split(".")[0])+"_composant_"+str(k), mat_separee[k])

            else:
                continue





Generation=Component_Generation()
Generation.separation_matrice_element() # Separe en densité la matrice
Generation.enrengistre_sous_matrice() # Separe les densités en composants. 












# Ancien code à partir de là 





# # Separe la matrice en X elements qui la constituent (air, acier....)
# def separation_matrice_element(matrix):

#     densite = np.unique(matrix)
#     separated_matrix = []

#     for k in range(len(densite)):

#         temp_matrix = np.copy(matrix)
#         # 1.20479e-03 # 0 ou la densite de l'air, peu importe
#         temp_matrix[matrice != densite[k]] = 0
#         #matrice_temp[matrice == densite[k]] = densite[k]
#         temp_matrix[matrice == densite[k]] = 1
#         separated_matrix.append(temp_matrix)

#         np.save(
#             user_path+"elements_separes/matrice_element_"+str(k), temp_matrix)
#         file = open(
#             user_path+'densite_element/densite_element_'+str(k)+".txt", 'w')
#         file.write(str(densite[k]))
#         file.close()

#     return separated_matrix


# # A utiliser sur une matrice ile dans element separees
# def separation_spatiale_ile(matrice):

#     def dfs(matrice, x, y, z):
#         coord = [(x, y, z)]
#         visited[x][y][z] = True
#         island = []

#         while coord:
#             x, y, z = coord.pop()
#             island.append((x, y, z))

#             neighbors = [[x-1, y-1, z-1],
#                           [x-1, y-1, z],
#                           [x-1, y-1, z+1],
#                           [x-1, y, z-1],
#                           [x-1,  y, z],
#                           [x-1, y, z+1],
#                           [x-1, y+1, z-1],
#                           [x-1, y+1, z],
#                           [x-1, y+1, z+1],
#                           [x, y-1, z-1],
#                           [x, y-1, z],
#                           [x, y-1, z+1],
#                           [x, y, z-1],
#                           [x, y, z+1],
#                           [x, y+1, z-1],
#                           [x, y+1, z],
#                           [x, y+1, z+1],
#                           [x+1, y-1, z-1],
#                           [x+1, y-1, z],
#                           [x+1, y-1, z+1],
#                           [x+1, y, z-1],
#                           [x+1, y, z],
#                           [x+1, y, z+1],
#                           [x+1, y+1, z-1],
#                           [x+1, y+1, z],
#                           [x+1, y+1, z+1]]

#             for nx, ny, nz in neighbors:
#                 if 0 <= nx < len(matrice) and 0 <= ny < len(matrice[0]) and 0 <= nz < len(matrice[0][0]) and matrice[nx][ny][nz] == 1 and not visited[nx][ny][nz]:
#                     coord.append((nx, ny, nz))
#                     visited[nx][ny][nz] = True

#         return island

#     islands = []
#     visited = [[[False for _ in range(len(matrice[0][0]))] for _ in range(
#         len(matrice[0]))] for _ in range(len(matrice))]

#     for x in range(len(matrice)):
#         for y in range(len(matrice[0])):
#             for z in range(len(matrice[0][0])):
#                 if matrice[x][y][z] == True and not visited[x][y][z]:
#                     island = dfs(matrice, x, y, z)
#                     islands.append(island)

#     mat_element = []

#     for island in islands:

#         matrice_ile = [[[0 for _ in range(len(matrice[0][0]))] for _ in range(
#             len(matrice[0]))] for _ in range(len(matrice))]

#         for coord in island:
#             x, y, z = coord
#             matrice_ile[x][y][z] = matrice[x][y][z]

#         mat_element.append(matrice_ile)

#     return mat_element


# def enrengistre_sous_matrice():
    
#     def separation_spatiale_ile(matrice):

#         def dfs(matrice, x, y, z):
#             coord = [(x, y, z)]
#             visited[x][y][z] = True
#             island = []

#             while coord:
#                 x, y, z = coord.pop()
#                 island.append((x, y, z))

#                 neighbors = [[x-1, y-1, z-1],
#                               [x-1, y-1, z],
#                               [x-1, y-1, z+1],
#                               [x-1, y, z-1],
#                               [x-1,  y, z],
#                               [x-1, y, z+1],
#                               [x-1, y+1, z-1],
#                               [x-1, y+1, z],
#                               [x-1, y+1, z+1],
#                               [x, y-1, z-1],
#                               [x, y-1, z],
#                               [x, y-1, z+1],
#                               [x, y, z-1],
#                               [x, y, z+1],
#                               [x, y+1, z-1],
#                               [x, y+1, z],
#                               [x, y+1, z+1],
#                               [x+1, y-1, z-1],
#                               [x+1, y-1, z],
#                               [x+1, y-1, z+1],
#                               [x+1, y, z-1],
#                               [x+1, y, z],
#                               [x+1, y, z+1],
#                               [x+1, y+1, z-1],
#                               [x+1, y+1, z],
#                               [x+1, y+1, z+1]]

#                 for nx, ny, nz in neighbors:
#                     if 0 <= nx < len(matrice) and 0 <= ny < len(matrice[0]) and 0 <= nz < len(matrice[0][0]) and matrice[nx][ny][nz] == 1 and not visited[nx][ny][nz]:
#                         coord.append((nx, ny, nz))
#                         visited[nx][ny][nz] = True

#             return island

#         islands = []
#         visited = [[[False for _ in range(len(matrice[0][0]))] for _ in range(
#             len(matrice[0]))] for _ in range(len(matrice))]

#         for x in range(len(matrice)):
#             for y in range(len(matrice[0])):
#                 for z in range(len(matrice[0][0])):
#                     if matrice[x][y][z] == True and not visited[x][y][z]:
#                         island = dfs(matrice, x, y, z)
#                         islands.append(island)

#         mat_element = []

#         for island in islands:

#             matrice_ile = [[[0 for _ in range(len(matrice[0][0]))] for _ in range(
#                 len(matrice[0]))] for _ in range(len(matrice))]

#             for coord in island:
#                 x, y, z = coord
#                 matrice_ile[x][y][z] = matrice[x][y][z]

#             mat_element.append(matrice_ile)

#         return mat_element
    
#     path = user_path+'elements_separes/'
#     ext = ('.npy',)
#     for files in os.listdir(path):
#         if files.endswith(ext):
#             matrice_elem = np.load(path+files)
#             mat_separee = separation_spatiale_ile(matrice_elem)

#             for k in range(len(mat_separee)):
#                 np.save(user_path+"composant_separes/" +
#                         str(files.split(".")[0])+"_composant_"+str(k), mat_separee[k])

#         else:
#             continue


# og_file = user_path+'maps/G2_VoxelMaxDensity_250mm_woCoordinates.root' # a modifier pour le 50mm.

# nvx, nvy, nvz = 160, 120, 140
# opacite = []
# opacite.append(str(og_file))
# opa_root = uproot.open(opacite[-1])  # FIchier charge
# extract = np.array(opa_root['Density'])  # Passage 1,1,10000 à 100 100
# matrice = extract.reshape(nvx, nvy, nvz, order='F')
# print(np.unique(matrice))


# densite = np.unique(matrice)
# densite_sort = densite.sort()


# # Creer les fichiers densites et matrices de chaque element
# separation_matrice_element(matrice)


# enrengistre_sous_matrice()  # creer les matrices des composants separes

    
    
    