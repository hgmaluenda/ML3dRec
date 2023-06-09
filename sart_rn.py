import numpy as np
import os
import matplotlib.pyplot as plt
import uproot as up
from pyTomomu_Sart import Sart_py
import random as rd
from natsort import natsorted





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

tomo_folder= '/home/jv275250/Code_Git/ML3dRec/tomographies/'

dossier_3Dray='/home/jv275250/Code_Git/ML3dRec/list_tomo_ray3D/'
liste_fichier=os.listdir(dossier_3Dray)
fichier=rd.choice(liste_fichier)

indice= 2#fichier.split("_")[1] # Permet de relier les ray3D à la matrice de Sart_1_ité

noms_ray3D=open(dossier_3Dray+fichier,"r").read().split("\n")

for k in range (len(noms_ray3D)):
    tomographies.append(noms_ray3D[k])
tomographies.pop()
    

# Liste opacitées issues de Sart_1_ité


opacitées=[]
opacity_folder='/home/jv275250/Code_Git/ML3dRec/opacities/données_entrainement/'
liste=natsorted(np.array(os.listdir(opacity_folder))) # Permet de synchroniser les matrices et les entrées tomo pour plus tard.

for p in range (len(liste)):
    
    if liste[p].split("_")[-3]== str(indice):
        
        
        opacitées.append(opacity_folder+liste[p])



conca=[]
for i in range (len(opacitées)):
    conca.append(np.load(opacitées[i]).flatten("F"))
opacité=np.concatenate(conca)



# Create Sart object
sart = Sart_py()

sart.verbose = 1
sart.tomographies = tomographies
sart.store_iteration_opacities=1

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

folder = '/home/jv275250/Code_Git/ML3dRec/densities/sortie_Sart_RN'
title = 'sart' +\
    '_h'+str(sart.hamming_window_norm_mode)+\
    '_rl'+str(sart.ray_length_norm_mode)+\
    '_rc'+str(sart.ray_cumul_norm_mode)+\
    '_p'+str(len(tomographies))+\
    '_i'+str(sart.iterations)+\
    '_lri'+str(sart.learning_rate_init)+\
    '_lrm'+str(sart.learning_rate_multiplier)

sart.output_filename = folder + title + '.root'

sart.count_coefficient()
sart.read_files()
sart.opacity= np.load('op.npy')     #opacité

1/0
op = sart.opacity
stop = sart.stored_opacities

plt.matshow(sart.opacity[:10000].reshape((100,100),order='F'))
plt.matshow(sart.stored_opacities[:10000].reshape((100,100),order='F'))


sart.iterate(5)#sart.iterations)
sart.save()

D = sart.density.reshape((nvx, nvy, nvz), order='F')


# np.save(folder+title+'.npy',D)
# print('saved :',folder+title+'.npy')

