from Gen_matrix import *
import numpy as np
import random 
import os 


nx, ny, nz = 160, 120, 140


user_path = "/home/jv275250/Code_Git/ML3dRec/"
output_path = user_path + "input_nn/"
maps_path = user_path+"maps/"
tomographies_path = user_path + "tomographies/"
parts_path = user_path + "elements_separes/"
component_path = user_path + "composant_separes/"
densities_path = user_path + "densite_element/"

model_density_path = maps_path + "/G2_VoxelMaxDensity_250mm_woCoordinates.root"



generate_args = {
    "nx": nx,
    "ny": ny,
    "nz": nz,
    "coeff_translation": 0.1,
    "min_rho": 1,
    "max_rho": 10,
    "coeff_hole": 0.10,
    "min_size_hole": 1000,
    "number_hole": 10,
    "minimum_size": 1000,
    "gradient_affaissement": 0.15,
    "angle_rot_max": 40,
    "angle_rot_min": 0
}


telescopes = np.array(['graphite_bose_P3_d15.0_osd1.0_tomo_rayons_3D_nv_160_120_140.root', 'graphite_bose_P6_d15.0_osd1.0_tomo_rayons_3D_nv_160_120_140.root',
                      'graphite_bose_P9_d15.0_osd1.0_tomo_rayons_3D_nv_160_120_140.root', 'graphite_bose_P10_d60.0_osd1.0_tomo_rayons_3D_nv_160_120_140.root',
                       'graphite_dirac_P1_d15.0_osd1.0_tomo_rayons_3D_nv_160_120_140.root', 'graphite_dirac_P11_d60.0_osd1.0_tomo_rayons_3D_nv_160_120_140.root',
                       'graphite_einstein_P3_d15.0_osd1.0_tomo_rayons_3D_nv_160_120_140.root', 'graphite_einstein_P9_d60.0_osd1.0_tomo_rayons_3D_nv_160_120_140.root',
                       'graphite_einstein_P9_d60.0_osd1.0_tomo_rayons_3D_nv_160_120_140.root', 'graphite_fermi_P1_d15.0_osd1.0_tomo_rayons_3D_nv_160_120_140.root',
                       'graphite_fermi_P5_d15.0_osd1.0_tomo_rayons_3D_nv_160_120_140.root', 'graphite_fermi_P6_d15.0_osd1.0_tomo_rayons_3D_nv_160_120_140.root'])


liste_tel = np.array([tomographies_path + tel for tel in telescopes])


generate_function = [
    translation_aleat, affaissement, rotate, chang_densite_uniforme]
# order is important for it to works !  translation_aleat, affaissement,rotate,chang_densite_uniforme

post_function = [
    make_hole]


generation_donne = Gen_new_matrix(
    model_density_path, user_path, output_path,maps_path,tomographies_path,parts_path,component_path,densities_path, nx, ny, nz, liste_tel, generate_function, generate_args, post_function)


number_iteration_sart = 3
number_file_created = 1
number_tomo = 12


# #######################################################


# nb_composant = len(os.listdir(component_path))
# if nb_composant < 2:

#     generation_donne.generate_components()  # Même processus - unique

# print("Generation_component finished")

# #####################################################

# liste_tomo = user_path+"tomographies"
# nb_tomo = len(os.listdir(liste_tomo))
# if nb_tomo <= 40:

#     generation_donne.generate_tomographies()  # Même processus - unique

# print("Generation_tomographies finished")

# ####################################################

for i in range(number_file_created):

    generation_donne.generate_new_density_model(
        generate_function, generate_args, post_function)  # if create from original model

    density_matrix = generation_donne.new_density_matrix

    # X = density_matrix

    # density_matrix=np.load("/home/jv275250/Code_Git/Matrice_speciales/Matrice_moy_250.npy") # Load certain file

    # if SART on root file

    # opacite = ["/home/jv275250/Code_Git/matrice_speciales/Kheops_VoxelDensity_2000m_woCoordinates.root"]
    # opa_root = uproot.open(opacite[-1])  # FIchier charge
    # extract = np.array(opa_root['Density']).reshape(nx, ny, nz, order='F')

    print("Matrix generated")

    generation_donne.projection(
        density_matrix, number_tomo=number_tomo)
    opacity_sart = generation_donne.opacity_used_by_sart

    # X = np.zeros_like(opacity_used_by_sart)
    # for opa in range(len(opacity_used_by_sart)):
    #     X[opa] = opacity_used_by_sart[opa] + \
    #         np.random.poisson(opacity_used_by_sart[opa]/10)

    tomographies_used = generation_donne.tomographies_used

    for j in range(len(tomographies_used)):
        tomographies_used[j] = tomographies_used[j].decode('utf-8')

    print("Tomographies et Opacity generated")

    generation_donne.generate_output_sart(opacity_sart, tomographies_used, number_iteration_sart,
                                          learning_rate_init=750, lr_rate_multiploer=0.967441, max_coeff_divisor=1000)
    density_map_sart = generation_donne.density_map_sart

    for n in range(len(tomographies_used)):
        tomographies_used[n] = tomographies_used[n].decode('utf-8')

    print("SART has finished")

    generation_donne.save_data(name_file="data_training_nn_2_")

    # folderinput = os.listdir(user_path+"input_nn")
    # indice = len(folderinput)
    # file_to_save = np.array(
    #     (density_matrix, opacity_used_by_sart, tomographies_used, density_map_sart),)
    # np.save(user_path + "/input_nn/data_training_nn_2_" +
    #         str(indice)+"_.npy", file_to_save)

    print("File has been saved")


# First element is the densty_map generated from the model
# Second element is the opacity generated through the chosen telescpês
# Third element is the list of telescopes used
# Fourth element is the density_map fond by SART with the opacities

# When loading the file, use allow_pickle=True
