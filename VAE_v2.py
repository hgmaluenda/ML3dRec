import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import json
import matplotlib.pyplot as plt
plt.switch_backend('agg')

# import os
# os.environ['TF_GPU_ALLOCATOR'] = 'cuda_malloc_async'
# os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
# =



seed = 0
np.random.seed(seed)
tf.random.set_seed(seed)


class Sampling(layers.Layer):
    """Uses (z_mean, z_log_var) to sample z, the vector encoding a digit."""

    def call(self, inputs):
        z_mean, z_log_var = inputs
        batch = tf.shape(z_mean)[0]
        dim = tf.shape(z_mean)[1]
        epsilon = tf.keras.backend.random_normal(shape=(batch, dim))
        return z_mean + tf.exp(0.5 * z_log_var) * epsilon




latent_dim = 64

encoder_inputs = keras.Input(shape=(160,160,160,1))
# x = layers.Reshape((None,160,160,160,1))
x = layers.Conv3D(4, 5, activation="relu", strides=1, padding="same")(encoder_inputs)
x = layers.MaxPooling3D(pool_size=2)(x)
x = layers.Conv3D(8, 4, activation="relu", strides=1, padding="same")(x)
x = layers.MaxPooling3D(pool_size=2)(x)
x = layers.Conv3D(16, 3, activation="relu", strides=1, padding="same")(x)
x = layers.MaxPooling3D(pool_size=2)(x)
x = layers.Conv3D(32, 3, activation="relu", strides=1, padding="same")(x)
x = layers.MaxPooling3D(pool_size=2)(x)
x = layers.Conv3D(64, 3, activation="relu", strides=1, padding="same")(x)
x = layers.MaxPooling3D(pool_size=5)(x)
# x = layers.Conv3D(2, 3, activation="relu", strides=1, padding="same")(x)
lowest_struct = x
x = layers.Flatten()(x)
x = layers.Dense(latent_dim, activation="relu")(x)
x = layers.Dense(latent_dim, activation="relu")(x)

# latent_dim = lowest_struct.shape[1]*lowest_struct.shape[2]*lowest_struct.shape[3]#*lowest_struct.shape[4]


z_mean = layers.Dense(latent_dim, name="z_mean")(x)
z_log_var = layers.Dense(latent_dim, name="z_log_var")(x)

# # latent_dim = 

# z_mean_channel = layers.Lambda(lambda x : x[:,:,:,:,0], name="z_mean_channel" )(x)
# z_log_var_channel = layers.Lambda(lambda x : x[:,:,:,:,1], name="z_log_var_channel" )(x)

# z_mean_channel = layers.Flatten()(z_mean_channel)
# z_log_var_channel = layers.Flatten()(z_log_var_channel)

# z_mean = layers.Dense(latent_dim, name="z_mean")(z_mean_channel)
# z_log_var = layers.Dense(latent_dim, name="z_log_var")(z_log_var_channel)

z = Sampling()([z_mean, z_log_var])
encoder = keras.Model(encoder_inputs, [z_mean, z_log_var, z], name="encoder")
encoder.summary()



latent_inputs = keras.Input(shape=(latent_dim))
x = layers.Dense(latent_dim, activation="relu")(latent_inputs)
x = layers.Dense(latent_dim, activation="relu")(x)
x = layers.Dense(lowest_struct.shape[1]*lowest_struct.shape[2]*lowest_struct.shape[3]*lowest_struct.shape[4], activation="relu")(x)
x = layers.Reshape((lowest_struct.shape[1],lowest_struct.shape[2],lowest_struct.shape[3], lowest_struct.shape[4]))(x)
x = layers.UpSampling3D(size=5)(x)
x = layers.Conv3DTranspose(64, 3, activation="relu", strides=1, padding="same")(x)
x = layers.UpSampling3D(size=2)(x)
x = layers.Conv3DTranspose(32, 3, activation="relu", strides=1, padding="same")(x)
x = layers.UpSampling3D(size=2)(x)
x = layers.Conv3DTranspose(16, 3, activation="relu", strides=1, padding="same")(x)
x = layers.UpSampling3D(size=2)(x)
x = layers.Conv3DTranspose(8, 4, activation="relu", strides=1, padding="same")(x)
x = layers.UpSampling3D(size=2)(x)
x = layers.Conv3DTranspose(4, 5, activation="relu", strides=1, padding="same")(x)
decoder_outputs = layers.Conv3DTranspose(1, 3, activation="sigmoid", padding="same")(x)
decoder = keras.Model(latent_inputs, decoder_outputs, name="decoder")
decoder.summary()





# encoder_inputs = keras.Input(shape=(160,160,160,1))
# # x = layers.Reshape((None,160,160,160,1))
# x = layers.Conv3D(4, 5, activation="relu", strides=1, padding="same")(encoder_inputs)
# x = layers.MaxPooling3D(pool_size=2)(x)
# x = layers.Conv3D(8, 4, activation="relu", strides=1, padding="same")(x)
# x = layers.MaxPooling3D(pool_size=2)(x)
# x = layers.Conv3D(16, 3, activation="relu", strides=1, padding="same")(x)
# x = layers.MaxPooling3D(pool_size=2)(x)
# x = layers.Conv3D(32, 3, activation="relu", strides=1, padding="same")(x)
# x = layers.MaxPooling3D(pool_size=2)(x)
# x = layers.Conv3D(64, 3, activation="relu", strides=1, padding="same")(x)
# x = layers.MaxPooling3D(pool_size=2)(x)
# x = layers.Conv3D(2, 3, activation="relu", strides=1, padding="same")(x)
# lowest_struct = x
# # x = layers.Flatten()(x)
# # x = layers.Dense(64, activation="relu")(x)

# latent_dim = lowest_struct.shape[1]*lowest_struct.shape[2]*lowest_struct.shape[3]#*lowest_struct.shape[4]


# # z_mean = layers.Dense(latent_dim, name="z_mean")(x)
# # z_log_var = layers.Dense(latent_dim, name="z_log_var")(x)

# # latent_dim = 

# z_mean_channel = layers.Lambda(lambda x : x[:,:,:,:,0], name="z_mean_channel" )(x)
# z_log_var_channel = layers.Lambda(lambda x : x[:,:,:,:,1], name="z_log_var_channel" )(x)

# z_mean_channel = layers.Flatten()(z_mean_channel)
# z_log_var_channel = layers.Flatten()(z_log_var_channel)

# z_mean = layers.Dense(latent_dim, name="z_mean")(z_mean_channel)
# z_log_var = layers.Dense(latent_dim, name="z_log_var")(z_log_var_channel)

# z = Sampling()([z_mean, z_log_var])
# encoder = keras.Model(encoder_inputs, [z_mean, z_log_var, z], name="encoder")
# encoder.summary()



# latent_inputs = keras.Input(shape=(latent_dim))
# x = layers.Dense(latent_dim, activation="relu")(latent_inputs)
# x = layers.Reshape((lowest_struct.shape[1],lowest_struct.shape[2],lowest_struct.shape[3], 1))(latent_inputs)
# x = layers.UpSampling3D(size=2)(x)
# x = layers.Conv3DTranspose(64, 3, activation="relu", strides=1, padding="same")(x)
# x = layers.UpSampling3D(size=2)(x)
# x = layers.Conv3DTranspose(32, 3, activation="relu", strides=1, padding="same")(x)
# x = layers.UpSampling3D(size=2)(x)
# x = layers.Conv3DTranspose(16, 3, activation="relu", strides=1, padding="same")(x)
# x = layers.UpSampling3D(size=2)(x)
# x = layers.Conv3DTranspose(8, 4, activation="relu", strides=1, padding="same")(x)
# x = layers.UpSampling3D(size=2)(x)
# x = layers.Conv3DTranspose(4, 5, activation="relu", strides=1, padding="same")(x)
# decoder_outputs = layers.Conv3DTranspose(1, 3, activation="sigmoid", padding="same")(x)
# decoder = keras.Model(latent_inputs, decoder_outputs, name="decoder")
# decoder.summary()




class VAE(keras.Model):
    def __init__(self, encoder, decoder, **kwargs):
        super().__init__(**kwargs)
        self.encoder = encoder
        self.decoder = decoder
        self.total_loss_tracker = keras.metrics.Mean(name="total_loss")
        self.reconstruction_loss_tracker = keras.metrics.Mean(
            name="reconstruction_loss"
        )
        self.kl_loss_tracker = keras.metrics.Mean(name="kl_loss")
        self.mass_loss_tracker = keras.metrics.Mean(name="mass_loss")

    @property
    def metrics(self):
        return [
            self.total_loss_tracker,
            self.reconstruction_loss_tracker,
            self.kl_loss_tracker,
            self.mass_loss_tracker,
        ]

    def train_step(self, data):
        with tf.GradientTape() as tape:
            z_mean, z_log_var, z = self.encoder(data)
            reconstruction = self.decoder(z)
            reconstruction_loss = tf.reduce_mean(
                tf.reduce_sum(
                    keras.losses.mean_squared_error(data, reconstruction), axis=(1,2,3)
                )
            )
            kl_loss = -0.5 * (1 + z_log_var - tf.square(z_mean) - tf.exp(z_log_var))
            kl_loss = tf.reduce_mean(tf.reduce_sum(kl_loss, axis=1))
            mass_loss = 1/tf.math.reduce_std(reconstruction)#tf.sqrt(tf.abs(tf.reduce_sum(reconstruction) - tf.reduce_sum(data)))
            
            total_loss = reconstruction_loss + mass_loss + kl_loss
            
        grads = tape.gradient(total_loss, self.trainable_weights)
        self.optimizer.apply_gradients(zip(grads, self.trainable_weights))
        self.total_loss_tracker.update_state(total_loss)
        self.reconstruction_loss_tracker.update_state(reconstruction_loss)
        self.kl_loss_tracker.update_state(kl_loss)
        self.mass_loss_tracker.update_state(mass_loss)
        return {
            "loss": self.total_loss_tracker.result(),
            "reconstruction_loss": self.reconstruction_loss_tracker.result(),
            "kl_loss": self.kl_loss_tracker.result(),
            "mass_loss": self.mass_loss_tracker.result()
        }



def projection(y, y_pred, title='projection',close=False):
    # vmax = max([matrice.sum(0).max(),matrice.sum(1).max(),matrice.sum(2).max()])
    
    # plt.figure(figsize=(18,10))

    fig, axs = plt.subplots(2, 6,figsize=(18,10))
    
    # plt.subplot(231)
    # plt.subplots_adjust(bottom=0.1, left=0.01, top=0.9)
    vmax = y.sum(0).max()
    axs[0,0].imshow(y_pred.sum(0).T[-1::-1], cmap='jet', vmin=0, vmax=vmax)
    axs[0,0].set_title('pred integral(X)')
    axs[0,1].imshow(y.sum(0).T[-1::-1], cmap='jet', vmin=0, vmax=vmax)
    axs[0,1].set_title('real integral(X)')
    
    vmax = y.sum(1).max()
    axs[0,2].imshow(y_pred.sum(1).T[-1::-1], cmap='jet', vmin=0, vmax=vmax)
    axs[0,2].set_title('pred integral(Y)')
    axs[0,3].imshow(y.sum(1).T[-1::-1], cmap='jet', vmin=0, vmax=vmax)
    axs[0,3].set_title('real integral(Y)')
    
    vmax = y.sum(2).max()
    axs[0,4].imshow(y_pred.sum(2), cmap='jet', vmin=0, vmax=vmax)
    axs[0,4].set_title('pred integral(Z)')
    axs[0,5].imshow(y.sum(2), cmap='jet', vmin=0, vmax=vmax)
    axs[0,5].set_title('real integral(Z)')
    
    vmax = 1
    axs[1,0].imshow(y_pred[80,:,:].T[-1::-1], cmap='jet', vmin=0, vmax=vmax)
    axs[1,0].set_title('pred X middle layer')
    axs[1,1].imshow(y[80,:,:].T[-1::-1], cmap='jet', vmin=0, vmax=vmax)
    axs[1,1].set_title('real X middle layer')
    
    axs[1,2].imshow(y_pred[:,60,:].T[-1::-1], cmap='jet', vmin=0, vmax=vmax)
    axs[1,2].set_title('pred Y middle layer')
    axs[1,3].imshow(y[:,60,:].T[-1::-1], cmap='jet', vmin=0, vmax=vmax)
    axs[1,3].set_title('real Y middle layer')
    
    axs[1,4].imshow(y_pred[:,:,70], cmap='jet', vmin=0, vmax=vmax)
    axs[1,4].set_title('pred Z middle layer')
    axs[1,5].imshow(y[:,:,70], cmap='jet', vmin=0, vmax=vmax)
    axs[1,5].set_title('real Z middle layer')
    
    
    # plt.subplot(234)
    # plt.imshow(matrice[80,:,:].T[-1::-1], cmap='jet')#, vmin=0, vmax=vmax)
    # plt.title('X middle layer')
    
    # plt.subplot(235)
    # plt.imshow(matrice[:,60,:].T[-1::-1], cmap='jet')#, vmin=0, vmax=vmax)
    # plt.title('Y middle layer')
    
    # plt.subplot(236)
    # plt.imshow(matrice[:,:,70], cmap='jet')#, vmin=0, vmax=vmax)
    # plt.title('Z middle layer')
    

    # plt.subplots_adjust(bottom=0.1, right=0.83, top=0.9)
    # cax = plt.axes([0.85, 0.1, 0.01, 0.8])
    # plt.colorbar(cax=cax)

    # plt.show()
    plt.tight_layout()
    fig.savefig('epochs/'+title+'.png')
    if close:
        plt.close()
    else:
        plt.show()


NB_MATRICES = 95

def gen_matrix():
    # n = 1
    i = 0
    m = np.zeros((1, 160,160,160,1))
    while True:
        # size = np.random.randint(0, 10)
        file = '/home/bl268739/Documents/ML3dRec/matrice_reconstitue/Matrice_'+str(i%NB_MATRICES)+'.npy'
        # print(file)
        m[0,:,:120,:140,0] = np.load(file)
        # m -= m.min()
        # m /= m.max()
        m = m/10
        yield m
        i += 1


ds_matrices = tf.data.Dataset.from_generator(
    gen_matrix, 
    output_types=(tf.float32), 
    output_shapes=(None,160,160,160,1))

ds_matrices



x = np.zeros((3, 160,160,160))
x[0,:,:120,:140] = np.load('/home/bl268739/Documents/ML3dRec/matrice_reconstitue/Matrice_'+str(0)+'.npy')
x[1,:,:120,:140] = np.load('/home/bl268739/Documents/ML3dRec/matrice_reconstitue/Matrice_'+str(1)+'.npy')
x[-1,:,:120,:140] = np.load('/home/bl268739/Documents/ML3dRec/matrice_reconstitue/Matrice_'+str(99)+'.npy')

x =x /10


# x[0] -= x[0].min()
# x[0] /= x[0].max()

# with tf.device("CPU"):
#     x = np.zeros((20, 160,160,160))
    
    
#     for i in range(x.shape[0]):
#         print(i,end=' ')
#         x[i,:,:120,:140] = np.load('/home/bl268739/Documents/ML3dRec/matrice_reconstitue/Matrice_'+str(i)+'.npy')
#     print()
    
#     x[x==0] = x[x>0].min()
    
    
    
#     # (x_train, _), (x_test, _) = keras.datasets.mnist.load_data()
    
#     mnist_digits = x
    
#     # mnist_digits = np.concatenate([x_train, x_test], axis=0)
#     mnist_digits = np.expand_dims(mnist_digits, -1).astype("float32") / 255

vae = VAE(encoder, decoder)
vae.compile(optimizer=keras.optimizers.Adam(learning_rate=0.0001, clipvalue=1e-5, clipnorm=1e-5), run_eagerly=False)

# vae.summary()

epochs = 1000
scale = 1.0
n = 2
grid_x = np.linspace(-scale, scale, n)
grid_y = np.linspace(-scale, scale, n)[::-1]


# vae.fit(ds_matrices, epochs=3, steps_per_epoch=50, batch_size=1)

# z_sample = vae.encoder(x[:1])[0].numpy()
# x_decoded = vae.decoder.predict(z_sample)
# projection(x[0,:,:,:], x_decoded[0,:,:,:,0], 'train_epoch'+str(0), close=True)


def plot_result(input_matrix, title ,close=False):
    z_sample = vae.encoder(input_matrix.reshape(1,160,160,160,1))[-1].numpy()
    x_decoded = vae.decoder.predict(z_sample, verbose=0)
    projection(input_matrix, x_decoded[0,:,:,:,0], title, close=close)
    

loss_hist = []
for epoch in range(epochs):
    print(epoch)
    f = vae.fit(ds_matrices, epochs=1, batch_size=1, steps_per_epoch=NB_MATRICES)
    loss_hist.append(f.history['loss'][0])

    if epoch%1==0:
        plot_result(x[-1], 'matrix_99', close=True)
        
        plot_result(x[0], 'matrix_0', close=True)
        plot_result(x[1], 'matrix_1', close=True)
        
        plt.plot(np.array(loss_hist))
        plt.savefig('epochs/train_loss.png')
        plt.close()
        
        plt.plot(np.log10(np.array(loss_hist)))
        plt.savefig('epochs/train_loss_log10.png')
        plt.close()
    # plot_result(x[0], 'train_epoch'+str(epoch), close=True)
    # plot_result(x[1], 'test_epoch'+str(epoch), close=True)
    
    # z_sample = vae.encoder(x[:1])[0].numpy()
    # x_decoded = vae.decoder.predict(z_sample)
    # projection(x[0,:,:,:], x_decoded[0,:,:,:,0], 'train_epoch'+str(epoch), close=True)
    
    # z_sample = vae.encoder(x[1:])[0].numpy()
    # x_decoded = vae.decoder.predict(z_sample)
    # projection(x[1,:,:,:], x_decoded[0,:,:,:,0], 'train_epoch'+str(epoch), close=True)





with open('vae_encoder.weights.json', 'w', encoding='utf-8') as f:
    model_dictionnary = {}
    for layer in vae.encoder.layers:
        weights = layer.get_weights()
        if isinstance(weights, list) and weights!=[]:
            if isinstance(weights[0], np.ndarray):
                for i in range(len(weights)):
                    weights[i]  = weights[i].tolist()
        model_dictionnary[layer.name] = weights
    json.dump(model_dictionnary, f, ensure_ascii=False, indent=4)


with open('vae_decoder.weights.json', 'w', encoding='utf-8') as f:
    model_dictionnary = {}
    for layer in vae.decoder.layers:
        weights = layer.get_weights()
        if isinstance(weights, list) and weights!=[]:
            if isinstance(weights[0], np.ndarray):
                for i in range(len(weights)):
                    weights[i]  = weights[i].tolist()
        model_dictionnary[layer.name] = weights
    json.dump(model_dictionnary, f, ensure_ascii=False, indent=4)



def study_noise(level=1):
    x_noise = np.zeros((1, 160,160,160))
    x_noise[0,:,:120,:140] = np.load('/home/bl268739/Documents/ML3dRec/matrice_reconstitue/Matrice_'+str(99)+'.npy')
    x_noise += np.random.random(x_noise.shape)*level*2-level
    x_noise[x_noise>10] = 10
    x_noise[x_noise<0.00120479] = 0.00120479
    x_noise /= 10
    
    plot_result(x_noise[0], 'matrix_99_noised_level'+str(level), close=True)

def pure_noise():
    x_noise = np.zeros((1, 160,160,160))
    # x_noise[0,:,:120,:140] = np.load('/home/bl268739/Documents/ML3dRec/matrice_reconstitue/Matrice_'+str(99)+'.npy')
    x_noise = np.random.random(x_noise.shape)*10
    # x_noise[x_noise>10] = 10
    # x_noise[x_noise<0.00120479] = 0.00120479
    x_noise /= 10
    
    plot_result(x_noise[0], 'uniform_noise', close=True)

for level in range(13):
    study_noise(level)
    
pure_noise()

for i in range(50):
    np.random.seed(i)
    z_sample = np.random.random((1,64))*2-1
    x_decoded = vae.decoder.predict(z_sample)
    projection(x_decoded[0,:,:,:,0],x_decoded[0,:,:,:,0], 'gen/random_'+str(i), close=True)


1/0

# for i, yi in enumerate(grid_y):
#     for j, xi in enumerate(grid_x):

        





1/0
import matplotlib.pyplot as plt


def plot_latent_space(vae, n=30, figsize=15):
    # display a n*n 2D manifold of digits
    digit_size = 28
    scale = 1.0
    figure = np.zeros((digit_size * n, digit_size * n))
    # linearly spaced coordinates corresponding to the 2D plot
    # of digit classes in the latent space
    grid_x = np.linspace(-scale, scale, n)
    grid_y = np.linspace(-scale, scale, n)[::-1]

    for i, yi in enumerate(grid_y):
        for j, xi in enumerate(grid_x):
            z_sample = np.array([[xi, yi]])
            x_decoded = vae.decoder.predict(z_sample)
            digit = x_decoded[0].reshape(digit_size, digit_size)
            figure[
                i * digit_size : (i + 1) * digit_size,
                j * digit_size : (j + 1) * digit_size,
            ] = digit

    plt.figure(figsize=(figsize, figsize))
    start_range = digit_size // 2
    end_range = n * digit_size + start_range
    pixel_range = np.arange(start_range, end_range, digit_size)
    sample_range_x = np.round(grid_x, 1)
    sample_range_y = np.round(grid_y, 1)
    plt.xticks(pixel_range, sample_range_x)
    plt.yticks(pixel_range, sample_range_y)
    plt.xlabel("z[0]")
    plt.ylabel("z[1]")
    plt.imshow(figure, cmap="Greys_r")
    plt.show()


plot_latent_space(vae)







def plot_label_clusters(vae, data, labels):
    # display a 2D plot of the digit classes in the latent space
    z_mean, _, _ = vae.encoder.predict(data)
    plt.figure(figsize=(12, 10))
    plt.scatter(z_mean[:, 0], z_mean[:, 1], c=labels)
    plt.colorbar()
    plt.xlabel("z[0]")
    plt.ylabel("z[1]")
    plt.show()


(x_train, y_train), _ = keras.datasets.mnist.load_data()
x_train = np.expand_dims(x_train, -1).astype("float32") / 255

plot_label_clusters(vae, x_train, y_train)
