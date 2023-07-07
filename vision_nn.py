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


input1 = Input(shape=(nx, ny, nz, 1))

# Batch1 = BatchNormalization(synchronized=True)(input1)

lay1 = layers.Conv3D(8, (5), padding='same', input_shape=(
    nx, ny, nz, 1), activation='relu', use_bias=False)(input1)

# Batch2 = BatchNormalization(synchronized=True)(lay1)

lay2 = layers.Conv3D(16, (5), padding='same',
                     activation='relu', use_bias=False)(lay1)

# Batch3 = BatchNormalization(synchronized=True)(lay2)

lay3 = layers.Conv3D(32, (5), padding='same',
                     activation='relu', use_bias=False)(lay2)

# Batch4 = BatchNormalization(synchronized=True)(lay3)

lay4 = layers.Conv3D(32, (5), padding='same',
                     activation='relu', use_bias=False)(lay3)

# Batch5 = BatchNormalization(synchronized=True)(lay4)

lay5 = layers.Conv3D(16, (5), padding='same',
                     activation='relu', use_bias=False)(lay4)

# Batch6 = BatchNormalization(synchronized=True)(lay5)

out = layers.Conv3D(1, (5), padding='same',
                    activation='relu', use_bias=False)(lay5)


model = Model(inputs=input1, outputs=[out])
model.summary()

model.compile(optimizer=Adam(lr=0.0001),
             )



path_pds = "/home/jv275250/Code_Git/ML3dRec/"

# Chargez les poids dans le modèle
checkpoint = tf.train.Checkpoint(model=model)
checkpoint.restore(tf.train.latest_checkpoint(path_pds)).expect_partial()


try:
    model.load_weights(tf.train.latest_checkpoint(path_pds))
    
    model.get_weights()
    print("Les poids ont été chargés avec succès.")
except:
    print("Les poids sont corrompus ou incompatibles avec le modèle.")


matrix_index=148

X = np.load(user_path+'input_nn/data_training_nn_' +
            str(matrix_index)+"_.npy", allow_pickle=True)[3]

matrice1 = np.reshape(X, (nx, ny, nz))
display1 = Displayer(str(0), matrice1, x, y, z, direction)
display1.projections()
plt.close()


matrice3 = model.predict(np.reshape(matrice1, (1, nx, ny, nz, 1)))
display3 = Displayer(str(0), matrice3, x, y, z, direction)
display3.projections()

model.save("Model_used_prez")