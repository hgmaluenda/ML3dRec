from tensorflow.compat.v1 import InteractiveSession
from tensorflow.compat.v1 import ConfigProto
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


########################################################################################################################

plt.switch_backend('agg')
# os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
gpus = tf.config.experimental.list_physical_devices('GPU')
tf.config.experimental.set_memory_growth(gpus[0], True)


########################################################################################################################


user_path = '/home/jv275250/Code_Git/ML3dRec/'
nx, ny, nz = 160, 120, 140
input_nn = os.listdir(user_path+'input_nn/')
n_tot = nx*ny*nz
coeff_train = 5  # 1/5 for test


epoch = 200
batch = 10
long = len(os.listdir(user_path+"input_nn"))-1  # -1 for .gitignore file
len_data = long
steps_epoch = int(len_data / batch * (1-(1/coeff_train)))
steps_validation = int(len_data / batch / coeff_train)


def generator():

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


def generator_test():
    liste = os.listdir(user_path+'test_data/')

    # random.shuffle(liste)
    i = 0
    for i in range(len(liste)):
        k = liste[i]
        if "data" in k:
            X = np.load(user_path+'test_data/'+k, allow_pickle=True)[3] / 10
            X = np.reshape(X, (nx, ny, nz, 1))
            Y = np.load(user_path+'test_data/'+k, allow_pickle=True)[0] / 10
            Y = np.reshape(Y, (nx, ny, nz, 1))
            i = i+1
            yield X, Y


ds_gen_test = tf.data.Dataset.from_generator(generator_test, output_types=(
    tf.float32, tf.float32), output_shapes=([160, 120, 140, 1], [160, 120, 140, 1]))


dataset = ds_gen.repeat().batch(batch)
dataset_test = ds_gen_test.repeat().batch(1)


def is_test(x, _):
    return x % coeff_train == 0


def is_train(x, y):
    return not is_test(x, y)


def recover(x, y): return y


val_dataset = dataset.enumerate() \
    .filter(is_test) \
    .map(recover)


train_dataset = dataset.enumerate() \
    .filter(is_train) \
    .map(recover)


# for gen_batch in ds_gen.repeat().batch(50).take(1):
#   print(gen_batch)


#######################################################################################################################

# Architecture

input1 = Input(shape=(nx, ny, nz, 1))
lay1 = layers.Conv3D(8, (5), padding='same', input_shape=(
    nx, ny, nz, 1), activation='relu', use_bias=False)(input1)
lay2 = layers.Conv3D(16, (5), padding='same',
                     activation='relu', use_bias=False)(lay1)
lay3 = layers.Conv3D(32, (5), padding='same',
                     activation='relu', use_bias=False)(lay2)
lay4 = layers.Conv3D(64, (5), padding='same',
                     activation='relu', use_bias=False)(lay3)
lay5 = layers.Conv3D(32, (5), padding='same',
                     activation='relu', use_bias=False)(lay4)
lay6 = layers.Conv3D(32, (5), padding='same',
                     activation='relu', use_bias=False)(lay5)
out = layers.Conv3D(1, (5), padding='same',
                    activation='relu', use_bias=False)(lay6)


model = Model(inputs=input1, outputs=[out])
model.summary()


#######################################################################################################################

# Matrix used to show


matrix_index = 34
matrix_test_index = 3


X = np.load(user_path+'input_nn/data_training_nn_' +
            str(matrix_index)+"_.npy", allow_pickle=True)[3]
Y = np.load(user_path+'input_nn/data_training_nn_' +
            str(matrix_index)+"_.npy", allow_pickle=True)[0]

# X and Y in the test this time
X_2 = np.load(user_path+'test_data/data_training_nn_' +
              str(matrix_test_index)+"_.npy", allow_pickle=True)[3]
Y_2 = np.load(user_path+'test_data/data_training_nn_' +
              str(matrix_test_index)+"_.npy", allow_pickle=True)[0]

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


matrix_input = np.reshape(X, (nx, ny, nz))
display1 = Displayer("Matrice_entree", matrix_input, x, y, z, direction)
display1.projections()
plt.close()


matrix_model = np.reshape(Y, (nx, ny, nz))
display2 = Displayer("Matrice_voulue", matrix_model, x, y, z, direction)
display2.projections()
plt.close()


matrix_input_test = np.reshape(X_2, (nx, ny, nz))
display1 = Displayer("Matrice_entree_entrainement",
                     matrix_input_test, x, y, z, direction)
display1.projections()
plt.close()


matrix_model_test = np.reshape(Y_2, (nx, ny, nz))
display2 = Displayer("Matrice_voulue_entrainement",
                     matrix_model_test, x, y, z, direction)
display2.projections()
plt.close()

np.save(user_path+'images/sart_matrix', matrix_input)
np.save(user_path+'images/original_matrix', matrix_model)


#################################################################################

# Training parameters

mse = tf.keras.losses.MeanSquaredError(
    reduction=tf.keras.losses.Reduction.SUM)

model.compile(optimizer=Adam(lr=0.0001),
              loss=MSE)


early = EarlyStopping(monitor='loss', patience=3)

#################################################################################


MSE1_list = []
MSE2_list = []

MSE1_list_test = []
MSE2_list_test = []
loss = []
val_loss = []


matrix_input = np.reshape(matrix_input, (nx, ny, nz))
matrix_model = np.reshape(matrix_model, (nx, ny, nz))
matrix_input_test = np.reshape(matrix_input, (nx, ny, nz))
matrix_model_test = np.reshape(matrix_model, (nx, ny, nz))


for k in range(epoch):

    history = model.fit(train_dataset,  epochs=1, shuffle=True, verbose=1,
                        callbacks=[
                            early], steps_per_epoch=steps_epoch, validation_data=val_dataset,
                        validation_steps=steps_validation


                        )
    matrix_predicted = model.predict(
        np.reshape(matrix_input, (1, nx, ny, nz, 1)))
    matrix_predicted_test = model.predict(
        np.reshape(matrix_input_test, (1, nx, ny, nz, 1)))
    display3 = Displayer(
        "Matrice_prédite", matrix_predicted, x, y, z, direction)
    display3.projections()

    display4 = Displayer("Matrice_predite_test",
                         matrix_predicted_test, x, y, z, direction)
    display4.projections()
    plt.close()

    matrix_predicted = np.reshape(matrix_predicted, (nx, ny, nz))
    matrix_predicted_test = np.reshape(matrix_predicted, (nx, ny, nz))

    MSE_1 = mse(matrix_input, matrix_model).numpy()/n_tot

    loss = np.array(loss)
    val_loss = np.array(val_loss)
    MSE1_list = np.array(MSE1_list)

    loss = np.append(loss, history.history['loss'])
    val_loss = np.append(val_loss, history.history['val_loss'])
    MSE1_list = np.append(MSE1_list, MSE_1)

    np.save(user_path+'images/predicted_matrix', matrix_predicted)

    np.save(user_path+'images/predicted_matrix_test',
            matrix_predicted_test)

    plt.figure()
    plt.plot(loss)
    # plt.plot(val_acc)
    plt.plot(val_loss)
    plt.plot(MSE1_list)

    plt.title('model loss')
    plt.ylabel('loss')
    plt.xlabel('epoch')
    # plt.legend(['train', "val_loss", 'MSE_SART',
    #           'MSE_Predict'], loc='upper left')
    plt.legend(['train', "val_loss", 'MSE_SART',
                ], loc='upper right')
    plt.savefig(user_path+'images/Loss')
    plt.show()
    plt.close()

    diff_mat_train = matrix_predicted_test - matrix_input_test
    display5 = Displayer(
        "Difference_matrice_sortie_entree_test", diff_mat_train, x, y, z, direction)
    # display5.projections()

    diff_mat = matrix_predicted - matrix_input
    display6 = Displayer("Difference_matrice_sortie_entree",
                         diff_mat, x, y, z, direction)
    # display6.projections()

    model.save("Model")

    if k == 50:
        model.save("Model_50")

    if k == 100:
        model.save("Model_100")

    if k == 150:
        model.save("Model_150")
