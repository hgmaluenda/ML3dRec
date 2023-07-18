from Gen_data_nn import *
import numpy as np
import os


nx, ny, nz = 160, 120, 140


user_path = "/home/jv275250/Code_Git/ML3dRec/"
# maps/G2_VoxelMaxDensity_50mm_woCoordinates.root
model_density_path = user_path + "maps/G2_VoxelMaxDensity_250mm_woCoordinates.root"
output_path = user_path + "input_nn/"


generate_args = {
    "nx": 160,
    "ny": 120,
    "nz": 140,
    "coeff_translation": 0.1,
    "min_rho": 1,
    "max_rho": 10}


generate_function = [
    translation_aleat, chang_densite_uniforme]


generation_donne = Gen_data_nn(
    model_density_path, user_path, output_path, nx, ny, nz, generate_function, generate_args)


number_iteration_sart = 5
number_file_created = 30
num_tomo = 2

########################################################

# liste_components = user_path+"composant_separes"

# nb_composant = len(os.listdir(liste_components))
# if nb_composant < 2:

#     generation_donne.generate_components()  # Même processus - unique

# print("Generation_component finished")

#######################################################

# liste_tomo = user_path+"tomographies"
# nb_tomo = len(os.listdir(liste_tomo))
# if nb_tomo <= 40:

#     generation_donne.generate_tomographies()  # Même processus - unique

# print("Generation_tomographies finished")

#####################################################

for i in range(number_file_created):

    generation_donne.generate_new_density_model(generate_function, generate_args,
                                                min_rho=1, max_rho=10, coeff_translation=0.1)
    density_matrix = generation_donne.new_density_matrix

    # density_matrix=np.load("/home/jv275250/Code_Git/ML3dRec/Matrice_originale.npy")

    print("Matrix generated")

    generation_donne.generate_opacity_used_by_sart(
        density_matrix, number_tomo=num_tomo)
    opacity_used_by_sart = generation_donne.opacity_used_by_sart
    tomographies_used = generation_donne.tomographies_used
    for j in range(len(tomographies_used)):
        tomographies_used[j] = tomographies_used[j].decode('utf-8')

    print("Tomographies et Opacity generated")

    generation_donne.generate_output_sart(opacity_used_by_sart, tomographies_used, number_iteration_sart,
                                          learning_rate_init=750, lr_rate_multiploer=0.967441, max_coeff_divisor=1000)
    density_map_sart = generation_donne.density_map_sart

    for n in range(len(tomographies_used)):
        tomographies_used[n] = tomographies_used[n].decode('utf-8')

    print("SART has finished")

    # generation_donne.save_data()
    folderinput = os.listdir(user_path+"input_nn")
    indice = len(folderinput)
    file_to_save = np.array(
        (density_matrix, opacity_used_by_sart, tomographies_used, density_map_sart),)
    np.save(user_path + "/input_nn/data_training_nn_2_" +
            str(indice)+"_.npy", file_to_save)

    print("File has been saved")


# First element is the densty_map generated from the model
# Second element is the opacity generated through the chosen telescpês
# Third element is the list of telescopes used
# Fourth element is the density_map fond by SART with the opacities

# When loading the file, use allow_pickle=True
