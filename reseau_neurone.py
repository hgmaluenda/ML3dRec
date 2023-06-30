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

plt.switch_backend('agg')

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"


user_path = '/home/jv275250/Code_Git/ML3dRec/'
nx, ny, nz = 160, 120, 140
input_nn = os.listdir(user_path+'input_nn/')


epoch = 1000
batch = 10
long = 200  # len(os.listdir(user_path+"input_nn"))
len_data = long
steps_epoch = int(len_data/batch)
matrix_index = 502

X = np.load(user_path+'input_nn/data_training_nn_' +
            str(matrix_index)+"_.npy", allow_pickle=True)[3]
Y = np.load(user_path+'input_nn/data_training_nn_' +
            str(matrix_index)+"_.npy", allow_pickle=True)[0]


def generator():
    # int(len(os.listdir(user_path+'input_nn/')))

    liste = os.listdir(user_path+'input_nn/')

    # random.shuffle(liste)
    i = 0
    for i in range(long):
        k = liste[i]
        if "data" in k:
            X = np.load(user_path+'input_nn/'+k, allow_pickle=True)[3] / 10
            X = np.reshape(X, (nx, ny, nz, 1))
            Y = np.load(user_path+'input_nn/'+k, allow_pickle=True)[0] / 10
            Y = np.reshape(Y, (nx, ny, nz, 1))
            i = i+1
            yield X, Y


ds_gen = tf.data.Dataset.from_generator(generator, output_types=(
    tf.float32, tf.float32), output_shapes=([160, 120, 140, 1], [160, 120, 140, 1]))


""" for gen_batch in ds_gen.repeat().batch(1).take(1):
    X, Y = gen_batch """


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


matrice1 = np.reshape(X, (nx, ny, nz))
display1 = Displayer(matrice1, x, y, z, direction)
display1.projections()
plt.close()


matrice2 = np.reshape(Y, (nx, ny, nz))
display2 = Displayer(matrice2, x, y, z, direction)
display2.projections()
plt.close()

np.save(user_path+'images/sart_matrix', matrice1)
np.save(user_path+'images/original_matrix', matrice2)


# for gen_batch in ds_gen.repeat().batch(50).take(1):
#   print(gen_batch)


#######################################################################################################################

# Architecture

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


""" model = Sequential()

model.add(Conv3D(8, (5), padding='same', input_shape=(
    nx, ny, nz, 1), activation='relu'))
model.add(Conv3D(16, (5), padding='same', activation='relu'))
model.add(Conv3D(32, (5), padding='same', activation='relu'))
model.add(Conv3D(32, (5), padding='same', activation='relu'))
model.add(Conv3D(32, (5), padding='same', activation='relu'))
model.add(Conv3D(1, (5), padding='same', activation='relu')) """

""" model.build()
model.summary() """


#################################################################################

# Training parameters


model.compile(optimizer=Adam(lr=0.0001),
              loss=MSE)


early = EarlyStopping(patience=5)


dataset = ds_gen.repeat().batch(batch)

loss = []
for k in range(epoch):

    history = model.fit(dataset,  epochs=1, shuffle=True, verbose=1,
                        callbacks=[early], steps_per_epoch=steps_epoch)  # batch_size=1  )
    matrice3 = model.predict(np.reshape(matrice1, (1, nx, ny, nz, 1)))
    display3 = Displayer(matrice3, x, y, z, direction)
    display3.projections()
    plt.close()

    loss.append(history.history['loss'])
    plt.plot(loss)
    # plt.plot(history.history['val_loss'])
    plt.title('model loss')
    plt.ylabel('loss')
    plt.xlabel('epoch')
    plt.legend(['train', 'validation'], loc='upper left')
    plt.savefig('/home/jv275250/Code_Git/ML3dRec/images/Loss')

    np.save(user_path+'images/predicted_matrix', matrice3)

    MSE_1 = np.mean((matrice1 - matrice2)**2)
    MSE_2 = np.mean((matrice3 - matrice2)**2)

    print("MSE de SART vaut", MSE_1)
    print("MSE du CNN vaut", MSE_2)
