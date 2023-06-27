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


""" import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1" """


user_path = '/home/jv275250/Code_Git/ML3dRec/'

nx, ny, nz = 160, 120, 140
epoch = 16

input_nn = os.listdir(user_path+'input_nn/')


X, Y = [], []


def generator():

    liste = os.listdir(user_path+'input_nn/')
    long = len(liste)
    random.shuffle(liste)
    i = 0
    while i < long:
        k = liste[i]

        # divide by max_rho from the data_gen
        X = np.load(user_path+'input_nn/'+k, allow_pickle=True)[3] / 10
        Y = np.load(user_path+'input_nn/'+k, allow_pickle=True)[0] / 10
        i = i+1
        yield X, Y


ds_gen = tf.data.Dataset.from_generator(generator, output_types=(
    tf.float32, tf.float32), output_shapes=([160, 120, 140], [160, 120, 140]))
# for gen_batch in ds_gen.repeat().batch(50).take(1):
#   print(gen_batch)


#######################################

# Architecture

model = Sequential()

model.add(Conv3D(3, (5), padding='same', input_shape=(
    nx, ny, nz, 1), activation='relu'))
model.add(Conv3D(6, (5), padding='same', activation='relu'))
model.add(Conv3D(12, (5), padding='same', activation='relu'))
model.add(Conv3D(24, (5), padding='same', activation='relu'))
model.add(Conv3D(12, (5), padding='same', activation='relu'))
model.add(Conv3D(1, (5), padding='same', activation='relu'))


model.build()
model.summary()


#########################################

# Training parameters


model.compile(optimizer=Adam(lr=0.0001),
              loss=MSE)


early = EarlyStopping(patience=5)


""" dataset = ds_gen.repeat().batch(20)


history = model.fit(dataset,  epochs=15, shuffle=True, verbose=1,
                    callbacks=[early], steps_per_epoch=16)  # batch_size=1  ) """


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
direction = 2  # Modifie la selection

for gen_batch in ds_gen.repeat().batch(1).take(1):
             X, Y = gen_batch

matrice1 = np.reshape(X, (nx, ny, nz))
display1 = Displayer(matrice1, x, y, z, direction)
display1.projections()

for k in range(epoch):

    dataset = ds_gen.repeat().batch(10)
    history = model.fit(dataset,  epochs=1, shuffle=True, verbose=1,
                        callbacks=[early], steps_per_epoch=32)  # batch_size=1  )
    
    
    
    
    if k%int(epoch/4)== 0:

        matrice3 = model.predict(np.reshape(matrice1, (1, nx, ny, nz, 1)))
        display3 = Displayer(matrice3, x, y, z, direction)
        display3.projections()


# matrice1 = np.reshape(X_train[k], (nx, ny, nz))
# np.save(user_path+"output_nn/"+"matrice_entree_"+str(k), matrice1)


# matrice2 = np.reshape(Y_train[k], (nx, ny, nz))
# np.save(user_path+"output_nn/"+"matrice_sortie_voulue_"+str(k), matrice2)

# matrice2 = model.predict(np.reshape(matrice1, (1, nx, ny, nz, 1)))
# np.save(user_path+"output_nn/"+"matrice_sortie_predit_"+str(k), matrice2)


"Loss"
plt.plot(history.history['loss'])
# plt.plot(history.history['val_loss'])
plt.title('model loss')
plt.ylabel('loss')
plt.xlabel('epoch')
plt.legend(['train', 'validation'], loc='upper left')
plt.show()


#######################################################################################
# Visualisation prediction et entree


""" for gen_batch in ds_gen.repeat().batch(1).take(1):
        X, Y = gen_batch

    matrice1 = np.reshape(X, (nx, ny, nz))

    matrice2 = np.reshape(Y, (nx, ny, nz))

    matrice3 = model.predict(np.reshape(matrice1, (1, nx, ny, nz, 1)))

    display1 = Displayer(matrice1, x, y, z, direction)
    display3 = Displayer(matrice3, x, y, z, direction)
    display1.projections()
    display3.projections() """