from Displayer import Displayer
import numpy as np
import matplotlib.pyplot as plt
import os
from natsort import natsorted
import random
import tensorflow as tf

from keras.models import Sequential
from keras.layers import Conv3D
from keras.callbacks import ModelCheckpoint
from keras.callbacks import EarlyStopping
from sklearn.model_selection import train_test_split
from keras.optimizers import Adam
from keras.losses import MSE

user_path = '/home/jv275250/Code_Git/ML3dRec/'

nx, ny, nz = 160, 120, 140


output_sart_rn = os.listdir(user_path+'output_sart_rn/')


matrix_og_density = os.listdir(user_path+'new_matrix')
matrix_og_density = natsorted(matrix_og_density)


X, Y = [], []


ML3Drec_path = '/home/jv275250/Code_Git/ML3dRec/'


def generator():

    liste = os.listdir(ML3Drec_path+'output_sart_rn')
    liste_matrix = natsorted(os.listdir(ML3Drec_path+'new_matrix'))
    long = len(liste)
    i = 0
    while i < long:
        k = random.choice(liste)
        X = np.load((ML3Drec_path+'output_sart_rn/'+k)) / 10
        matrix_used = k.split(".")[0].split("_")[-1]
        Y = np.load(ML3Drec_path+'new_matrix/' +
                    liste_matrix[int(matrix_used)]) / 10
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
model.add(Conv3D(1, (5), padding='same', activation='sigmoid'))


model.build()
model.summary()


#########################################

# Training parameters


model.compile(optimizer=Adam(lr=0.0001),
              loss=MSE)


early = EarlyStopping(patience=5)


dataset = ds_gen.repeat().batch(18)


history = model.fit(dataset,  epochs=25, shuffle=True, verbose=1,
                    callbacks=[early], steps_per_epoch=6,)  # batch_size=1  )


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


for gen_batch in ds_gen.repeat().batch(1).take(1):
    X, Y = gen_batch


matrice1 = np.reshape(X, (nx, ny, nz))
np.save(user_path+"output_nn/"+"matrice_entree", matrice1)


matrice2 = np.reshape(Y, (nx, ny, nz))
np.save(user_path+"output_nn/"+"matrice_sortie_voulue", matrice2)

matrice2 = model.predict(np.reshape(matrice1, (1, nx, ny, nz, 1)))
np.save(user_path+"output_nn/"+"matrice_sortie_predit", matrice2)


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


# for p in range (epochs):

#     matrice_entree = Displayer(
#     '/home/jv275250/Code_Git/ML3dRec/output_nn/matrice_entree_'+str(p)+'.npy', x, y, z, direction)

#     matrice_sortie_voulue = Displayer(
#     '/home/jv275250/Code_Git/ML3dRec/output_nn/matrice_sortie_voulue_'+str(p)+'.npy', x, y, z, direction)

#     matrice_sortie_predit = Displayer(
#     '/home/jv275250/Code_Git/ML3dRec/output_nn/matrice_sortie_predit_'+str(p)+'.npy', x, y, z, direction)

#     matrice_entree.projections()
#     matrice_sortie_voulue.projections()
#     matrice_sortie_predit.projections()


matrice_entree = Displayer(
    '/home/jv275250/Code_Git/ML3dRec/output_nn/matrice_entree.npy', x, y, z, direction)

matrice_sortie_voulue = Displayer(
    '/home/jv275250/Code_Git/ML3dRec/output_nn/matrice_sortie_voulue.npy', x, y, z, direction)

matrice_sortie_predit = Displayer(
    '/home/jv275250/Code_Git/ML3dRec/output_nn/matrice_sortie_predit.npy', x, y, z, direction)

matrice_entree.projections()
matrice_sortie_voulue.projections()
matrice_sortie_predit.projections()
