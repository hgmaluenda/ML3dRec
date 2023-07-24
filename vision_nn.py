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

plt.switch_backend('agg')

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


##################################################################################################################################################################

# Watch matrix here


for matrix_index in range(1):

    # X = np.load(user_path+'test_data/data_training_nn_' +
    #             str(matrix_index)+"_.npy", allow_pickle=True)[3]

    # Y = np.load(user_path+'test_data/data_training_nn_' +
    #             str(matrix_index)+"_.npy", allow_pickle=True)[0]
    
    X = np.load("/home/jv275250/Code_Git/Image_rapport/Images_Matrice_trouée/Vraie_mat1206_.npy", allow_pickle=True)[3]

    Y = np.load("/home/jv275250/Code_Git/Image_rapport/Images_Matrice_trouée/Vraie_mat1206_.npy", allow_pickle=True)[0]
    
    #X=np.random.normal(0, .1, (160,120,140))
    

    matrice1 = np.reshape(X, (nx, ny, nz))
    display1 = Displayer(str(0),matrice1, x, y, z, direction)
    display1.projections()
    display1.seb_slices()
    #display1.slicer_animate()
    plt.close()

    matrice2 = np.reshape(Y, (nx, ny, nz))
    display2 = Displayer( str(0),matrice2, x, y, z, direction)
    display2.projections()
    #display2.seb_slices()
    #display2.slicer_animate()
    plt.close()

    matrice3 = model.predict(np.reshape(matrice1, (1, nx, ny, nz, 1)))
    display3 = Displayer(str(0), matrice3, x, y, z, direction)
    display3.projections()
    display3.seb_slices()
    #display3.slicer_animate()
    plt.close()
    
    
    #np.save("matrice_predite",matrice3)
