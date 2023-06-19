import numpy as np
import os
import matplotlib.pyplot as plt
import uproot as up
from pyTomomu_Sart import Sart_py
import random as rd
# from natsort import natsorted



def display_2(data, title):
    plt.figure(figsize=(18,10))

    plt.subplot(231)
    plt.subplots_adjust(bottom=0.1, left=0.01, top=0.9)
    plt.imshow(data.sum(0).T[-1::-1], cmap='jet')#, vmin=0, vmax=vmax)
    plt.title('integral(X)')

    plt.subplot(232)
    plt.imshow(data.sum(1).T[-1::-1], cmap='jet')#, vmin=0, vmax=vmax)
    plt.title('integral(Y)')

    plt.subplot(233)
    plt.imshow(data.sum(2), cmap='jet')#, vmin=0, vmax=vmax)
    plt.title('integral(Z)')
    
    plt.subplot(234)
    plt.imshow(data[80,:,:].T[-1::-1], cmap='jet')#, vmin=0, vmax=vmax)
    plt.title('X middle layer')
    
    plt.subplot(235)
    plt.imshow(data[:,60,:].T[-1::-1], cmap='jet')#, vmin=0, vmax=vmax)
    plt.title('Y middle layer')
    
    plt.subplot(236)
    plt.imshow(data[:,:,70], cmap='jet')#, vmin=0, vmax=vmax)
    plt.title('Z middle layer')
    

    plt.subplots_adjust(bottom=0.1, right=0.83, top=0.9)
    # cax = plt.axes([0.85, 0.1, 0.01, 0.8])
    # plt.colorbar(cax=cax)

    plt.show()
    # plt.savefig('images/'+title+'_projections.png')
    # plt.close()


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
tomographies = []

tomo_folder= '/home/bl268739/Documents/ML3dRec/tomographies/'

dossier_3Dray='/home/bl268739/Documents/ML3dRec/list_tomo_ray3D/'
liste_fichier=os.listdir(dossier_3Dray)
fichier=rd.choice(liste_fichier)

indice= 0#fichier.split("_")[1] # Permet de relier les ray3D à la matrice de Sart_1_ité

noms_ray3D=open(dossier_3Dray+fichier,"r").read().split("\n")

for k in range (len(noms_ray3D)):
    tomographies.append(noms_ray3D[k])
tomographies.pop()
    
# tomographies = tomographies

# Create Sart object
sart = Sart_py()

sart.verbose = 1
sart.tomographies = tomographies
# sart.store_iteration_opacities=1

sart.iterations = 1


sart.nvx = nvx
sart.nvy = nvy
sart.nvz = nvz
sart.nxr = [1] * len(tomographies)
sart.nyr = [1] * len(tomographies)
sart.nttr = [100] * len(tomographies)
sart.ntpr = [100] * len(tomographies)
sart.learning_rate_mode = 1
sart.learning_rate_init = 750
sart.learning_rate_multiplier = round(np.exp(-np.log(sart.learning_rate_init)/sart.iterations),6)
sart.max_coeff_divisor = 1000



sart.hamming_window_norm_mode = 0
sart.ray_length_norm_mode = 0
sart.ray_cumul_norm_mode = 0
sart.muon_flux_norm_mode = 0

folder = '/home/bl268739/DocumentsML3dRec/densities/sortie_Sart_RN'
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



sart.opacity_target= np.load('opacities.npy')
sart.muon_flux = np.ones_like(sart.opacity_target)


import time

t0 = time.time()
sart.iterate_b(10)
t1 = time.time()
print(t1-t0)
# 50.0504310131073
# 49.926684617996216

# t0 = time.time()
# sart.iterate(100)
# t1 = time.time()
# print(t1-t0)
# 45.08995842933655
# 45.14993739128113

D = sart.density.reshape((nvx, nvy, nvz), order='F')


display_2(D, title)


1/0
D = sart.delta_density.reshape((nvx, nvy, nvz), order='F')


display_2(D, title)


1/0

plt.matshow(sart.opacity_target.reshape((-1,10000)).reshape((-1,100,100),order='F').reshape((-1,100)))
plt.matshow(sart.opacity_projected.reshape((-1,10000)).reshape((-1,100,100),order='F').reshape((-1,100)))
plt.matshow(sart.opacity_error.reshape((-1,10000)).reshape((-1,100,100),order='F').reshape((-1,100)))
plt.matshow(sart.muon_flux.reshape((-1,10000)).reshape((-1,100,100),order='F').reshape((-1,100)))




# np.save(folder+title+'.npy',D)
# print('saved :',folder+title+'.npy')

