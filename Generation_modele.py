import numpy as np
import matplotlib.pyplot as plt
import uproot
import random as rd
import os


def chang_densite_uniforme(matrice): # Passse les rho à une autre valeur aléatoire entre min et max pour

    Densite=np.unique(matrice)
    Densite=np.sort(Densite)
    k= rd.randint(1,len(Densite)-1) # Passer à 1 si on ne veut pas prendre le premier element de la liste (0 par exemple si c'est une matrice ile)
    coeff= rd.random()
    
    min=1   #np.min(Densite)
    max=10   #np.max(Densite)
    
    
    Anc_rho=Densite[k]
    Nv_rho=min+(max-min)*coeff
    matrice[matrice == Anc_rho]= Nv_rho
    
    
    return matrice



    
def translation_aleat(matrice):
    
    Nouvellemat=np.zeros((160,120,140))
    
    Val=np.sort(np.unique(matrice))[1]
    
    axe=rd.randint(0,2)
    sens=rd.choice([-1, 1])
    Position=np.argwhere(matrice!=0)

    if (len(Position)) == 0:
        print ("Pas de changement")
        return matrice
    for k in range (len(Position)):
        x,y,z=Position[k]
        if x == 0 or x == 160 or y == 0 or y == 120 or z==0 or z==140:
            print("Erreur indice")
            return matrice
        else:
            Position[k][axe]=Position[k][axe] + sens
            x,y,z=Position[k]
            Nouvellemat[x,y,z]=Val
    
    
    return Nouvellemat
    
    
    
    
def reconstitution(N):
    
    
    path_mat = '/home/jv275250/Code_Git/ML3dRec/composant_separes/'
    for k in range (1e3):
        matrice_save=np.zeros((160,120,140))
        for files in os.listdir(path_mat):
            matrice=np.load(path_mat+files)
            
            
            matrice=chang_densite_uniforme(matrice)
            
            matrice=translation_aleat(matrice)
            
            
            matrice_save= matrice_save  + matrice[np.argwhere(matrice!=0 and matrice_save !=0)]
            
            
           
            
            
        
        np.save('/home/jv275250/Code_Git/ML3dRec/matrice_reconstitue/Matrice_'+str(k),matrice_save)
                


    
    
    
    

matrice=np.load('/home/jv275250/Code_Git/ML3dRec/composant_separes/Matrice_Element_3.npy_composant_1.npy')
print(np.unique(matrice))
print(np.count_nonzero(matrice>1))



densite=np.unique(matrice)
densite_sort=densite.sort()



for k in range (100):
    matrice=chang_densite_uniforme(matrice)
    
for i in range(100000):
    matrice=translation_aleat(matrice)
    print(np.argwhere(matrice!=0))
    




