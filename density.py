import numpy as np
import os
import matplotlib.pyplot as plt
import uproot as up
from pyTomomu_Sart import Sart_py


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

    # plt.show()
    plt.savefig('images/'+title+'_projections.png')
    plt.close()




# Load the telescope map
file = open('telescope_positions_summary_you_are_using.txt')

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
tomo_folder = './tomographies/'
for file in os.listdir(tomo_folder):
    if not '.png' in file and nv_xyz_desc in file:
        tomographies.append(tomo_folder+file)

# Load the map
rf = up.open('maps/G2_VoxelDensity_250mm_woCoordinates.root')
rt = rf['Density']
model_density = np.array(rt['density'])

# Create Sart object
sart = Sart_py()

sart.verbose = 1
sart.tomographies = tomographies
sart.iterations = 100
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
sart.extract_opacity_error = 1
sart.hamming_window_norm_mode = 1
sart.ray_length_norm_mode = 0
sart.ray_cumul_norm_mode = 1
# sart.density = model_density # Eventually set the densities with the G2 map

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

D = sart.density.reshape((nvx, nvy, nvz), order='F')

display_2(D, title)

np.save(folder+title+'.npy',D)
print('saved :',folder+title+'.npy')




