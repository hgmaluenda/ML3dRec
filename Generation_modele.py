import numpy as np
import matplotlib.pyplot as plt
import uproot
import random as rd

import time


og_file= '/home/jv275250/Code_Git/ML3dRec/maps/G2_VoxelMaxDensity_250mm_woCoordinates.root'

nvx, nvy, nvz = 160,120,140
Opacite=[]
Opacite.append(str(og_file))
Opa_root=uproot.open(Opacite[-1]) # FIchier chargé
extract=np.array(Opa_root['Density'])# Passage 1,1,10000 à 100 100 
matrice=extract.reshape(nvx, nvy, nvz, order='F')
print(np.unique(matrice))



Densite=np.unique(matrice)
Densite_sort=Densite.sort()



def chang_densite_uniforme(matrice): # PAssse les rho à une autre valeur aléatoire entre min et max 

    Densite=np.unique(matrice)
    k= rd.randint(0,len(Densite)-1) # Passer à 1 si on ne veut pas prendre l'air
    coeff= rd.random()
    
    min=1   #np.min(Densite)
    max=10   #np.max(Densite)
    
    
    Anc_rho=Densite[k]
    Nv_rho=min+(max-min)*coeff
    matrice[matrice == Anc_rho]= 1
    
    
    np.delete(Densite,k)
    np.append(Densite,Nv_rho)
    return matrice,Nv_rho # Prend 6 secondes pour 10 itérations




def separation_matrice_element(matrice):
    
    densite=np.unique(matrice)
    matrices_separees=[]
    
    for k in range (len(densite)):
        
        matrice_temp=np.copy(matrice)
        matrice_temp[matrice != densite[k]] = 0 #1.20479e-03 # 0 ou la densité de l'air, peu importe 
        
        matrices_separees.append(matrice_temp)
        
    return matrices_separees
    



    
    
    
    
def separation_spatiale_ile(matrice):
    
    def dfs(matrice, x, y, z):
        if (x < 0 or x >= len(matrice)-1 or y < 0 or y >= len(matrice[0])-1 or z < 0 or z >= len(matrice[0][0])-1 or matrice[x][y][z] == 0 or visited[x][y][z]):
        
            visited[x][y][z] = True
            island.append((x, y, z))
            dfs(matrice, x+1, y, z)
            dfs(matrice, x-1, y, z)
            dfs(matrice, x, y+1, z)
            dfs(matrice, x, y-1, z)
            dfs(matrice, x, y, z+1)
            dfs(matrice, x, y, z-1)
            preturn rint("dfs marche")
        return 

            
            
    islands=[]
    
    visited =[[[False for _ in range(len(matrice[0][0]))] for _ in range (len(matrice[0]))] for _ in range (len(matrice))]
    for x in range(len(matrice)):
        for y in range(len(matrice[0])):
            for z in range(len(matrice[0][0])):
                if matrice[x][y][z] ==1 and visited[x][y][z]==0:
                    print("changement")
                    island=[np.array((x,y,z))]
                    dfs(island,x,y,z)
                    islands.append(island)
            
    mat_element=[]
    
    for island in islands:
        min_x = min(island)
        max_x = max(island)
        min_y = min(island)
        max_y = max(island)
        min_z = min(island)
        max_z = max(island)
        
        
        matrice_ile=[[[matrice[x][y][z] for k in range (min_z, max_z+1)]
                    for j in range (min_y,max_y+1)]
                   for i in range (min_x,max_x+1)]
        mat_element.append(matrice_ile)
    
    return mat_element

                
                

separation_spatiale_ile(matrice)




matrice_separees=separation_matrice_element(matrice) # trié dans l'ordre des densitées
print(np.shape(matrice_separees))








print(matrice)
matrice = chang_densite_uniforme(matrice)
print(matrice)

print(np.unique(matrice))






matrice_rho,densite = chang_densite_uniforme(matrice)
print(densite,matrice)


np.save("/home/jv275250/Code_Git/ML3dRec/Nvx_densite/data", matrice_rho)
file = open('/home/jv275250/Code_Git/ML3dRec/Nvx_densite/data.txt', 'w')
file.write(str(densite))
file.close()




for i in range (len(matrice_separees)):
    np.save("/home/jv275250/Code_Git/ML3dRec/Nvx_densite/"+str(i), matrice_separees[i])
    






















