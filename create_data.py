from Gen_data_nn import Gen_data_nn
import numpy as np
import os


nx, ny, nz = 160, 120, 140
number_iteration_sart = 100
number_file_created = 1

user_path = "/home/jv275250/Code_Git/ML3dRec/"
model_density_path = user_path + "maps/G2_VoxelMaxDensity_250mm_woCoordinates.root"  # maps/G2_VoxelMaxDensity_50mm_woCoordinates.root
output_path = user_path + "input_nn/"


generation_donne = Gen_data_nn(
    model_density_path, user_path, output_path, nx, ny, nz)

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
    

    generation_donne.generate_new_density_model(
        min_rho=1, max_rho=10, coeff_translation=0.1)
    density_matrix = generation_donne.new_density_matrix
    

    print("Matrix generated")
    

    generation_donne.generate_opacity_used_by_sart(
        density_matrix, number_tomo=12)
    opacity_used_by_sart = generation_donne.opacity_used_by_sart
    tomographies_used = generation_donne.tomographies_used
    for j in range(len(tomographies_used)):
        tomographies_used[j] = tomographies_used[j].decode('utf-8')
        

    print("Tomographies et Opacity generated")
    

    generation_donne.generate_output_sart(opacity_used_by_sart, tomographies_used, number_iteration_sart,
                                          learning_rate_init=750, lr_rate_multiploer=0.93594297166 , max_coeff_divisor=1000) #0.967441
    density_map_sart = generation_donne.density_map_sart
    
    
    
    print("SART has finished")
    
    

    generation_donne.save_data()
    
    

    print("File has been saved")


# First element is the densty_map generated from the model
# Second element is the opacity generated through the chosen telescpês
# Third element is the list of telescopes used
# Fourth element is the density_map fond by SART with the opacities

# When loading the file, use allow_pickle=True
