import numpy as np
import os
import matplotlib.pyplot as plt
import uproot as up
from pyTomomu_Sart import Sart_py#, MallocedResource
import random as rd

import gc



# Load the telescope map
file = open('/home/bl268739/Documents/ML3dRec/maps/real_positions.txt')

telescopes, positions, x, y, z, alpha, beta, gamma = [],[],[],[],[],[],[],[]

head = True
for line in file:
    if not head:
        name,x_,y_,z_,alpha_, beta_, gamma_, days_ = line.split(',')
        tel, pos = name.split('_')
        telescopes.append(tel)
        positions.append(pos[1:])
        x.append(float(x_))
        y.append(float(y_))
        z.append(float(z_))
        alpha.append(float(alpha_))
        beta.append(float(beta_))
        gamma.append(float(gamma_))
    head = False


# List tomographies
nvx, nvy, nvz = 160,120,140
nv_xyz_desc = 'nv_'+str(nvx)+'_'+str(nvy)+'_'+str(nvz)

tomo_folder = '/home/bl268739/Documents/ML3dRec/tomographies/'


chemin_densité='/home/bl268739/Documents/ML3dRec/matrice_reconstitue/'
liste_densité=os.listdir(chemin_densité)

for densité_picked in liste_densité:
    
    sart = Sart_py()
    sart.verbose=0

    sart.nvx = nvx
    sart.nvy = nvy
    sart.nvz = nvz


    tomographies = []
    liste_fichier=os.listdir(tomo_folder)
    rd.shuffle(liste_fichier)
    
    
    indice=0
    ité=0
    
    ray_folder='/home/bl268739/Documents/ML3dRec/list_tomo_ray3D'
    
    dossier_ray='/home/bl268739/Documents/ML3dRec/list_tomo_ray3D'
    liste_tomo=os.listdir(dossier_ray)
    for file in liste_fichier:
        
        
       if len(tomographies)< 6: # 6 par sécurité 
    
              if not '.png' in file  and nv_xyz_desc in file:
                  tomographies.append(tomo_folder+file)
       if len(tomographies) == 6:
              for name in liste_tomo:
                  
                 if int(name.split("_")[1]) >= indice:
                     indice=int(name.split("_")[1])+1
                 
    
              indice=0
              np.savetxt("/home/bl268739/Documents/ML3dRec/list_tomo_ray3D/Tomography_"+str(indice)+"_utilisée.txt", np.array(tomographies),fmt='%s')
             
    
    # Load the map
    
    
    # chemin_densité='/home/bl268739/Documents/ML3dRec/matrice_reconstitue/'
    # liste_densité=os.listdir(chemin_densité)
    # densité_picked=rd.choice(liste_densité)
    
    
    print('load', chemin_densité +densité_picked)
    model_density=np.load(chemin_densité +densité_picked  ) # Changer le nom de la matrice pour changer la densité de chaque element
    model_density=model_density.flatten(order='F')
    
    
    
    
    print('sart')
    # Create Sart object
    
    sart.tomographies = tomographies
    
    sart.nxr = [1] * len(tomographies)
    sart.nyr = [1] * len(tomographies)
    sart.nttr = [100] * len(tomographies)
    sart.ntpr = [100] * len(tomographies)
    sart.count_coefficient()
    print('read files')
    sart.read_files()
    
    print('project')
    
    
    
    sart.density = model_density
    
    
    sart.project()
    
    print('save')
    np.save('/home/bl268739/Documents/muographyDiffusion/inputs/opacities_Matrice6_'+densité_picked+'.npy', sart.opacity_projected)
    
    sart.dealloc()
    # del sart
    # gc.collect()

# plt.matshow(sart.opacity_projected.reshape((-1,10000)).reshape((-1,100,100),order='F').reshape((-1,100)))
# MallocedResource(sart).__dealloc()

# def call_pyx_function(context: bytes, int x):
#     return MallocedResouce(my_function(context, x))