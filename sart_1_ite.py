import numpy as np
import os
import matplotlib.pyplot as plt
import uproot as up
from pyTomomu_Sart import Sart_py
import random as rd





# Load the telescope map
file = open('/home/jv275250/Code_Git/ML3dRec/maps/real_positions.txt')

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
tomographies = []
tomo_folder = '/home/jv275250/Code_Git/ML3dRec/tomographies/'
liste_fichier=os.listdir(tomo_folder)
rd.shuffle(liste_fichier)

indice=0
ité=0

ray_folder='/home/jv275250/Code_Git/ML3dRec/list_tomo_ray3D'

dossier_ray='/home/jv275250/Code_Git/ML3dRec/list_tomo_ray3D'
liste_tomo=os.listdir(dossier_ray)
for file in liste_fichier:
    
    
   if len(tomographies)< 6: # 6 par sécurité 

          if not '.png' in file  and nv_xyz_desc in file:
              tomographies.append(tomo_folder+file)
   if len(tomographies) == 6:
          for name in liste_tomo:
              
             if int(name.split("_")[1]) >= indice:
                 indice=int(name.split("_")[1])+1
             

              
          np.savetxt("/home/jv275250/Code_Git/ML3dRec/list_tomo_ray3D/Tomography_"+str(indice)+"_utilisée.txt", np.array(tomographies),fmt='%s')
         

          
          
          
          
          
          
          
# Load the map


chemin_densité='/home/jv275250/Code_Git/ML3dRec/matrice_reconstitue/'
liste_densité=os.listdir(chemin_densité)
densité_picked=rd.choice(liste_densité)



model_density=np.load(chemin_densité +densité_picked  ) # Changer le nom de la matrice pour changer la densité de chaque element
model_density=model_density.flatten(order='F')





# Create Sart object
sart = Sart_py()

sart.store_iteration_opacities=1

sart.verbose = 1
sart.tomographies = tomographies
sart.iterations = 1
sart.nvx = nvx
sart.nvy = nvy
sart.nvz = nvz
sart.nxr = [1] * len(tomographies)
sart.nyr = [1] * len(tomographies)
sart.nttr = [100] * len(tomographies)
sart.ntpr = [100] * len(tomographies)
sart.learning_rate_mode = 1
sart.learning_rate_init = 500
sart.learning_rate_multiplier = 1
sart.max_coeff_divisor = 1000

sart.extract_opacity = 1
sart.extract_opacity_error = 0

sart.hamming_window_norm_mode = 1
sart.ray_length_norm_mode = 0
sart.ray_cumul_norm_mode = 1
sart.density = model_density # Eventually set the densities with the G2 map
sart
folder = 'densities/'
title = 'sart' +\
    '_h'+str(sart.hamming_window_norm_mode)+\
    '_rl'+str(sart.ray_length_norm_mode)+\
    '_rc'+str(sart.ray_cumul_norm_mode)+\
    '_p'+str(len(tomographies))+\
    '_i'+str(sart.iterations)+\
    '_lri'+str(sart.learning_rate_init)+\
    '_lrm'+str(sart.learning_rate_multiplier)

sart.output_filename = folder + title + '.root'
sart.run()





# D = sart.density.reshape((nvx, nvy, nvz), order='F')


# display_2(D, title)

# np.save(folder+title+'.npy',D)
# print('saved :',folder+title+'.npy')



# sart.run()


# Opa_2D=sart.stored_opacities
# Opa_2D=Opa_2D.reshape(int(len(Opa_2D)/10000),10000)

# for j in range (len(Opa_2D))  :
#     matrice_opa = Opa_2D[0].reshape(100,100,order='F')
#     np.save('/home/jv275250/Code_Git/ML3dRec/opacities/données_entrainement/'+title+str(j)+'.npy',matrice_opa)
# print('saved :',folder+title+'.npy')






opa_2D=sart.stored_opacities

np.save('op.npy', opa_2D)

opa_2D=opa_2D.reshape(int(len(opa_2D)/10000),10000)

for j in range (len(opa_2D))  :
    matrice_opa = opa_2D[j].reshape((100,100),order='F') # todo verif
    np.save('/home/jv275250/Code_Git/ML3dRec/opacities/données_entrainement/itération_test_'+title+"_indice_"+str(indice)+"_matrice_"+str(j)+'.npy',matrice_opa)
    print('saved :',folder+title+'.npy')
np.save('/home/jv275250/Code_Git/ML3dRec/opacities/données_entrainement/original_matrix_iteration_'+str(indice),np.load(chemin_densité +densité_picked  ))  


plt.matshow(opa_2D[0].reshape((100,100),order='F'))
