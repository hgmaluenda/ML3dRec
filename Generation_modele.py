import numpy as np
import random as rd
import os

def chang_densite_uniforme(matrice): # Passse les rho à une autre valeur aléatoire entre min et max pour

    # Densite=np.unique(matrice)
    # Densite=np.sort(Densite)
        
    # k= rd.randint(1,len(Densite)-1) # Passer à 1 si on ne veut pas prendre le premier element de la liste (0 par exemple si c'est une matrice ile)
    coeff= rd.random()
    
    min_rho=1
    max_rho=10
    
    Nv_rho=min_rho+(max_rho-min_rho)*coeff
    
    
    return matrice*Nv_rho


def chang_densite_pourcent(matrice): # Passse les rho à une autre valeur aléatoire entre min et max pour

    Densite=np.unique(matrice)
    Densite=np.sort(Densite)
    k= rd.randint(1,len(Densite)-1) # Passer à 1 si on ne veut pas prendre le premier element de la liste (0 par exemple si c'est une matrice ile)
    coeff= rd.uniform(-1,1)
    
    
    
    Anc_rho=Densite[k]
    Nv_rho=Anc_rho(1+0.05*coeff) # Variation de 5% de la densité
    matrice[matrice == Anc_rho]= Nv_rho
    
    
    return matrice

    



def translation_aleat(matrice):
    
    Nouvellemat=np.zeros((160,120,140))
    
    
    sens_x,sens_y,sens_z=rd.choice([-1, 1]),rd.choice([-1, 1]),rd.choice([-1, 1])
    Coeff=0.1*rd.random()
    dx,dy,dz=int(np.shape(Nouvellemat)[0])*Coeff*sens_x , int(np.shape(Nouvellemat)[1])*Coeff*sens_y , int(np.shape(Nouvellemat)[2])*Coeff*sens_z
   
    Position=np.where(matrice!=0)
    Position=Position[0]+dx,Position[1]+dy,Position[2]+dz
  

    Position[0][Position[0]>=160]=159
    Position[1][Position[1]>=160]=119
    Position[2][Position[2]>=160]=139
    Position[0][Position[0]<=0]=0
    Position[1][Position[1]<=0]=0
    Position[2][Position[2]<=0]=0
    
    x,y,z=Position
    Nouvellemat[x.astype(int),y.astype(int),z.astype(int)]=1
    
    
    return Nouvellemat
    
    
def reconstitutionN,P=1):
    
    
    path_mat = '/home/jv275250/Code_Git/ML3dRec/composant_separes/'
    
    
    
    for k in range (N):
        
        
        # Creer un ticket et le if du ticket pour permettre une optimisation en speed
        
        
        
        
        
        
        
        matrice_save=np.zeros((160,120,140))
        
        
        # for files in os.listdir(path_mat):
            
        #     matrice=np.load(path_mat+str(files))
        #     for filesd in os.listdir(path_densi):
        #         if str(files.split("_")[1])+str(files.split("_")[2][0]) == str(filesd.split("_")[1])+str(filesd.split("_")[2][0]) :
        #             densite=np.loadtxt(path_densi+filesd)
        #             matrice = matrice*densite
                    
        liste=os.listdir(path_mat)
        rd.shuffle(liste)
        

        for j in range (len( liste)): # Shuffleà pettre

            
               
            
            if (liste[j].split("_")[2])!="0.npy":
                
                matrice=np.load(path_mat+str(liste[j]))
                
                matrice=translation_aleat(matrice)
                
                matrice=chang_densite_uniforme(matrice)
                
                #matrice=chang_densite_pourcent(matrice)
                
            
                matrice_save= matrice_save + (matrice_save==False)*(matrice)

    
        matrice_save[matrice_save==0]=0.00120479 # Remplit le vide par de l'air
        
        np.save('/home/jv275250/Code_Git/ML3dRec/matrice_reconstitue/Matrice_'+str(k),matrice_save)
                
import time


t0 = time.time()
reconstitution(1000)
t1 = time.time()
print(t1 - t0)


# matrice=np.load('/home/jv275250/Code_Git/ML3dRec/matrice_reconstitue/Matrice_0.npy')
# #matrice=np.load('/home/jv275250/Code_Git/ML3dRec/composant_separes/Matrice_Element_1.npy_composant_0.npy')

# print(np.unique(matrice))
# print(len(np.where(matrice==0)[0]))


# print(len(np.unique(matrice)))
# print(np.count_nonzero(matrice>1))



# def transfo_root():
#     path_mat = '/home/jv275250/Code_Git/ML3dRec/matrice_densite_reconstitue/'
#     destina='/home/jv275250/Code_Git/ML3dRec/matrice_reconstituée_root/'
#     for files in os.listdir(path_mat):
          
#         matrice=np.load(path_mat + files)
#         matrice=matrice.reshape(160*120*140,order='F')
        
        
#         root=ROOT.TFile(str(files)+'.root',"Recreate")
        
        
    




# densite=np.unique(matrice)
# densite_sort=densite.sort()



# for k in range (100):
#     matrice=chang_densite_uniforme(matrice)
    
# for i in range(100000):
#     matrice=translation_aleat(matrice)
#     print(np.argwhere(matrice!=0))
    

# u=0
# path_mat = '/home/jv275250/Code_Git/ML3dRec/composant_separes/'
# for files in os.listdir(path_mat):
#         matrice=np.load(path_mat+str(files))
#         if (np.count_nonzero(matrice>0)) > 50:
#             u=u+1
# print(u)


# MAtrice_obtenue=np.load('/home/jv275250/Code_Git/ML3dRec/matrice_reconstitue/Matrice_0.npy')
# print(np.unique(MAtrice_obtenue))
# print(len(np.unique(MAtrice_obtenue)))
