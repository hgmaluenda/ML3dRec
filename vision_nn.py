from Displayer import Displayer

import numpy as np
import matplotlib.pyplot as plt
import os
from natsort import natsorted
import random
import tensorflow as tf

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


os.environ["CUDA_VISIBLE_DEVICES"] = "-1"


space_x_resolution = [-20, 20, 160]
space_y_resolution = [-15, 15, 120]
space_z_resolution = [0, 35, 140]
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


model = tf.keras.models.load_model(user_path+"Model_U_net2_5MP")
model.summary()
model.compile(optimizer=Adam(lr=0.0001),
             )


# tf.keras.utils.plot_model(
#     model,
#     to_file=user_path+"images/model",
#     show_shapes=True,
#     show_dtype=False,
#     show_layer_names=True,
#     rankdir="TB",
#     expand_nested=False,
#     dpi='figure',
#     layer_range=None,
#     show_layer_activations=True,
#     show_trainable=False,)



##################################################################################################################################################################

# Watch matrix here


for matrix_index in range(1):

    # X = np.load(user_path+'test_data/data_training_nn_' +
    #             str(matrix_index)+"_.npy", allow_pickle=True)[3]

    # Y = np.load(user_path+'test_data/data_training_nn_' +
    #             str(matrix_index)+"_.npy", allow_pickle=True)[0]
    
    Mat=np.load("/home/jv275250/Code_Git/ML3dRec/input_nn/data_training_nn_2_2_.npy",allow_pickle=True)
    
    
    #Mat== np.load(user_path+'test_data/data_training_nn_' + str(matrix_index)+"_.npy", allow_pickle=True)[0]
    
    X = Mat[3]/10

    Y = Mat[0]/10
    
    
    # plt.imshow(X.reshape(
    # (-1, 35000)).reshape((-1, 100, 100),).reshape((-1, 100)),extent=(0,1,0,1*35))
    # plt.ylabel("Tan θ (rad)")
    # plt.xlabel("Tan Φ (rad)")
    
    plt.show()
    

    matrice_x = np.reshape(X, (nx, ny, nz))
    #matrice_x=10*matrice_x
    display1 = Displayer("SART",matrice_x, x, y, z, direction)
    display1.projections()
    display1.seb_slices()
    #display1.slicer_animate()
    plt.close()

    matrice_y = np.reshape(Y, (nx, ny, nz))
    matrice_y = 10*matrice_y
    display2 = Displayer( "Model",matrice_y, x, y, z, direction)
    display2.projections()
    display2.seb_slices()
    #display2.slicer_animate()
    plt.close()

    matrice_pred = model.predict(np.reshape(X, (1, nx, ny, nz, 1)))
    matrice_pred=10*matrice_pred
    display3 = Displayer("Pred", matrice_pred, x, y, z, direction)
    display3.projections()
    display3.seb_slices()
    #display3.slicer_animate()
    plt.close()
    
    
    plt.figure()
    plt.hist(np.reshape(matrice_x,nx*ny*nz),bins='auto')
    plt.ylabel("Occurence")
    plt.xlabel("Density Predicted [Kg.m^3]")
    plt.yscale("log")
    plt.xlim((-0.5,10.5))
    plt.show()
    
    plt.savefig(user_path+"/images/matrice_sart_hist")
    plt.close()
    
    
    plt.figure()
    plt.hist(np.reshape(matrice_y,nx*ny*nz),bins='auto')
    plt.ylabel("Occurence")
    plt.xlabel("Density Predicted [Kg.m^3]")
    plt.yscale("log")
    plt.xlim((-0.5,10.5))
    plt.show()
    plt.savefig(user_path+"/images/matrice_model_hist")
    plt.close()
    
    
    
    plt.figure()
    plt.hist(np.reshape(matrice_pred,nx*ny*nz),bins='auto')
    plt.ylabel("Occurence")
    plt.xlabel("Density Predicted [Kg.m^3]")
    plt.yscale("log")
    plt.xlim((-0.5,10.5))
    plt.savefig(user_path+"/images/matrice_neural_network_hist")
    plt.show()
    plt.close()
    
    
    
    
    #np.save("matrice_predite",matrice_pred)
    #np.save("matrice_input",matrice_x)
    #np.save("matrice_modele",matrice_y)
    matrice_pred = np.reshape(matrice_pred, (nx, ny, nz))
    
    MSE_1= np.mean(np.sqrt((matrice_x - matrice_y )**2))
    MSE_2= np.mean(np.sqrt((matrice_pred - matrice_y )**2))

    print("MSE de SART vaut", MSE_1)
    print("MSE du CNN vaut", MSE_2)
