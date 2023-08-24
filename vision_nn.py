from Displayer import *

import numpy as np
import matplotlib.pyplot as plt
import os
from natsort import natsorted
import random
import tensorflow as tf
import uproot
from keras.models import Sequential
from keras.layers import Conv3D
from keras.callbacks import EarlyStopping
from sklearn.model_selection import train_test_split
from keras.optimizers import Adam
from keras.losses import MSE
from keras.layers import Dense
from keras.layers import BatchNormalization
from tensorflow.keras import Sequential, Model, Input
from tensorflow.keras import layers


##################################################################################################################################################################

# Parameters NN and Saves

user_path = '/home/jv275250/Code_Git/ML3dRec/'
nx, ny, nz = 160, 120, 140
input_nn = os.listdir(user_path+'input_nn/')


os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # Desactive le GPU


space_x_resolution = [-20, 20, nx]
space_y_resolution = [-15, 15, ny]
space_z_resolution = [0, 35, nz]
xAxis = np.linspace(
    space_x_resolution[0], space_x_resolution[1], space_x_resolution[2])
yAxis = np.linspace(
    space_y_resolution[0], space_y_resolution[1], space_y_resolution[2])
zAxis = np.linspace(
    space_z_resolution[0], space_z_resolution[1], space_z_resolution[2])
y, x, z = np.meshgrid(yAxis, xAxis, zAxis)
x = x.flatten()
y = y.flatten()
z = z.flatten()
direction = 2

##################################################################################################################################################################

# Architecture used


model = tf.keras.models.load_model(
    user_path+"Model_U_net_BL_trained_overnight")
model.summary()
model.compile(optimizer=Adam(lr=0.0001),
              )

##################################################################################################################################################################

# Watch matrix here


mat = np.load(
    "/home/jv275250/Code_Git/matrice_speciales/sart_h1_rl0_rc0_p27_i200_lrm1_lri750.0_lru0.967441.npy", allow_pickle=True)


# If mat is from create_data

X = mat[3]/10

Y = mat[0]/10

# If mat is from SART output only

# X = mat/10



# If we use .root file

# opacite = []
# opacite.append(str("/home/jv275250/Code_Git/matrice_speciales/Kheops_VoxelDensity_2000m_woCoordinates.root"))
# opa_root = uproot.open(opacite[-1])  # FIchier charge
# extract = np.array(opa_root['Density'])  # Passage 10000 à 100 100
# mat = extract.reshape(160, 120, 140, order='F')
# X = mat/10
# Y = mat/10


# Pour les opacités 

plt.imshow(X.reshape(
    (-1, 35000)).reshape((-1, 100, 100),).reshape((-1, 100)), extent=(0, 1, 0, 1*35))
plt.ylabel("Tan θ (rad)")
plt.xlabel("Tan Φ (rad)")
C = plt.colorbar()
C.set_label("g/m²")

plt.show()


matrice_x = np.reshape(X, (nx, ny, nz), order='F')
matrice_x = 10*matrice_x
display1 = Displayer("SART", matrice_x, x, y, z, direction)
display1.projections()
display1.seb_slices()
# display1.slicer_animate()
plt.close()

matrice_y = np.reshape(Y, (nx, ny, nz), order='F')
matrice_y = 10*matrice_y
display2 = Displayer("Model", matrice_y, x, y, z, direction)
display2.projections()
display2.seb_slices()
# display2.slicer_animate()
plt.close()

matrice_pred = model.predict(np.reshape(X, (1, nx, ny, nz, 1), order='F'))
matrice_pred = matrice_pred*10
display3 = Displayer("Pred", matrice_pred, x, y, z, direction)
display3.projections()
display3.seb_slices()
# display3.slicer_animate()
plt.close()


# np.save("matrice_predite",matrice_pred)
# np.save("matrice_input",matrice_x)
# np.save("matrice_modele",matrice_y)


matrice_pred = np.reshape(matrice_pred, (nx, ny, nz))

mse_1 = np.mean(np.sqrt((matrice_x - matrice_y)**2))
mse_2 = np.mean(np.sqrt((matrice_pred - matrice_y)**2))

print("MSE de SART vaut", mse_1)
print("MSE du CNN vaut", mse_2)

############################################################

# Histogrammes des densités

plt.figure()
plt.hist(np.reshape(matrice_x, nx*ny*nz), bins='auto')
plt.ylabel("Occurence")
plt.xlabel("Density Predicted [Kg.m^3]")
plt.yscale("log")
plt.xlim((-0.5, 10.5))
plt.show()
plt.savefig(user_path+"/images/matrice_sart_hist")
plt.close()


plt.figure()
plt.hist(np.reshape(matrice_y, nx*ny*nz), bins='auto')
plt.ylabel("Occurence")
plt.xlabel("Density Predicted [Kg.m^3]")
plt.yscale("log")
plt.xlim((-0.5, 10.5))
plt.show()
plt.savefig(user_path+"/images/matrice_model_hist")
plt.close()


plt.figure()
plt.hist(np.reshape(matrice_pred, nx*ny*nz), bins='auto')
plt.ylabel("Occurence")
plt.xlabel("Density Predicted [Kg.m^3]")
plt.yscale("log")
plt.xlim((-0.5, 10.5))
plt.savefig(user_path+"/images/matrice_neural_network_hist")
plt.show()
plt.close()
