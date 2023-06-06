import numpy as np
import uproot
import os


def separation_matrice_element(matrice): # Sépare la matrice en X elements qui la constituent (air, acier....)
    
    densite=np.unique(matrice)
    matrices_separees=[]
    
    for k in range (len(densite)):
        
        matrice_temp=np.copy(matrice)
        matrice_temp[matrice != densite[k]] = 0 #1.20479e-03 # 0 ou la densité de l'air, peu importe 
        #matrice_temp[matrice == densite[k]] = densite[k]
        matrice_temp[matrice == densite[k]] = 1
        matrices_separees.append(matrice_temp)
        
        
        np.save("/home/jv275250/Code_Git/ML3dRec/elements_separes/Matrice_Element_"+str(k), matrice_temp)
        file = open('/home/jv275250/Code_Git/ML3dRec/Densité_Element/Densité_Element_'+str(k)+".txt" , 'w')
        file.write(str(densite[k]))
        file.close()
        
        
        
    return matrices_separees
    




def separation_spatiale_ile(matrice): # A utiliser sur une matrice ile dans element séparées

    def dfs(matrice, x, y, z):
        coord = [(x, y, z)]
        visited[x][y][z] = True
        island = []

        while coord:
            x, y, z = coord.pop()
            island.append((x, y, z))


            neighbors = [ [x-1, y-1, z-1],
             [x-1, y-1,z ],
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
             [x+1, y+1, z+1]                    ]
                                       
                         
            for nx, ny, nz in neighbors:
                if 0 <= nx < len(matrice) and 0 <= ny < len(matrice[0]) and 0 <= nz < len(matrice[0][0]) and matrice[nx][ny][nz] == 1 and not visited[nx][ny][nz]:
                    coord.append((nx, ny, nz))
                    visited[nx][ny][nz] = True

        return island

    islands = []
    visited = [[[False for _ in range(len(matrice[0][0]))] for _ in range(len(matrice[0]))] for _ in range(len(matrice))]

    for x in range(len(matrice)):
        for y in range(len(matrice[0])):
            for z in range(len(matrice[0][0])):
                if matrice[x][y][z] == True and not visited[x][y][z]:
                    island = dfs(matrice, x, y, z)
                    islands.append(island)

    mat_element = []


    for island in islands:

        matrice_ile = [[[0 for _ in range(len(matrice[0][0]))] for _ in range(len(matrice[0]))] for _ in range(len(matrice))]

        for coord in island:
            x, y, z = coord
            matrice_ile[x][y][z] = matrice[x][y][z]

        mat_element.append(matrice_ile)
        

    return mat_element


    


def enrengistre_sous_matrice():
    path = '/home/jv275250/Code_Git/ML3dRec/elements_separes/'
    ext = ('.npy',)
    for files in os.listdir(path):
        if files.endswith(ext):
            matrice_elem=np.load(path+files)
            mat_séparée=separation_spatiale_ile(matrice_elem)
            
            for k in range (len(mat_séparée)):
                np.save("/home/jv275250/Code_Git/ML3dRec/composant_separes/"+str(files)+"_composant_"+str(k), mat_séparée[k] )
            
        else:
                continue


og_file= '/home/jv275250/Code_Git/ML3dRec/maps/G2_VoxelMaxDensity_50mm_woCoordinates.root'

nvx, nvy, nvz = 160,120,140
Opacite=[]
Opacite.append(str(og_file))
Opa_root=uproot.open(Opacite[-1]) # FIchier chargé
extract=np.array(Opa_root['Density'])# Passage 1,1,10000 à 100 100 
matrice=extract.reshape(nvx, nvy, nvz, order='F')
print(np.unique(matrice))



densite=np.unique(matrice)
densite_sort=densite.sort()


matrice_séparée=separation_matrice_element(matrice) # Creer les fichiers densités et matrices de chaque element


enrengistre_sous_matrice() # creer les matrices des composants séparés







