import numpy as np
import matplotlib.pyplot as plt
import os
from natsort import natsorted


from keras.models import Sequential
from keras.layers import Conv3D
import keras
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


input_shape = (nx, ny, nz, 1)
output_shape = (nx, ny, nz, 1)


for k in range (50):  # (len(output_sart_rn)):

    matrix = int(output_sart_rn[k].split(".npy")[0].split("_")[-1])

    X.append(np.load(user_path+"output_sart_rn/"+output_sart_rn[k]))

    Y.append(np.load(user_path+"new_matrix/"+matrix_og_density[matrix]))

X = np.array(X)
Y = np.array(Y)
X = np.expand_dims(X, 4)
Y = np.expand_dims(Y, 4)


X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.3, random_state=42)

del X
del Y

#######################################

# Architecture

model = Sequential()

model.add(Conv3D(3, (5), padding='same', input_shape=(
    nx, ny, nz, 1), activation='relu'))
model.add(Conv3D(6, (5), padding='same', activation='relu'))
model.add(Conv3D(12, (5), padding='same', activation='relu'))
model.add(Conv3D(24, (5), padding='same', activation='relu'))
model.add(Conv3D(1, (5), padding='same', activation='relu'))


model.build()
model.summary()


#########################################

# Training parameters


model.compile(optimizer=Adam(lr=0.01, decay=0.1),
              loss=MSE)


early = EarlyStopping(patience=5)

epochs = 25
history = model.fit(X_train, Y_train, epochs=epochs, shuffle=True, verbose=2,
                    callbacks=[early], validation_split=0.3, batch_size=2)


# plt.plot(history.history['acc'])
# plt.plot(history.history['val_acc'])
# plt.title('model accuracy')
# plt.ylabel('accuracy')
# plt.xlabel('epoch')
# plt.legend(['train', 'validation'], loc='upper left')
# plt.show()


# "Loss"
plt.plot(history.history['loss'])
plt.plot(history.history['val_loss'])
plt.title('model loss')
plt.ylabel('loss')
plt.xlabel('epoch')
plt.legend(['train', 'validation'], loc='upper left')
plt.show()


#######################################################################################
from Displayer import Displayer
#Visualisation prediction et entree


p = 0

matrice1 = np.reshape(X_test[p], (nx, ny, nz))
np.save(user_path+"output_nn/"+"matrice_entree", matrice1)


matrice2 = np.reshape(Y_test[p], (nx, ny, nz))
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


matrice_entree = Displayer(
    '/home/jv275250/Code_Git/ML3dRec/output_nn/matrice_entree.npy', x, y, z, direction)

matrice_sortie_voulue = Displayer(
    '/home/jv275250/Code_Git/ML3dRec/output_nn/matrice_sortie_voulue.npy', x, y, z, direction)

matrice_sortie_predit = Displayer(
    '/home/jv275250/Code_Git/ML3dRec/output_nn/matrice_sortie_predit.npy', x, y, z, direction)

matrice_entree.projections()
matrice_sortie_voulue.projections()
matrice_sortie_predit.projections()