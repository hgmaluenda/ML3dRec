from Gen_matrix import *
import numpy as np
import random 
import os 



"""
# First element is the densty_map generated from the model
# Second element is the opacity generated through the chosen telescpês
# Third element is the list of telescopes used
# Fourth element is the density_map fond by SART with the opacities

# When loading the file, use allow_pickle=True"""


nx, ny, nz = 160, 120, 140


user_path = "/home/jv275250/Code_Git/ML3dRec/"
output_path = user_path + "input_nn/"


maps_path = user_path+"maps/"
tomographies_path = user_path + "tomographies/"
parts_path = user_path + "elements_separes/"
component_path = user_path + "composant_separes/"
densities_path = user_path + "densite_element/"


model_density_path = maps_path + "G2_VoxelMaxDensity_250mm_woCoordinates.root"

""" If 250mm use 160 120 140 for nx ny nz, otherwise, use 800 600 700 """ 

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
    ]
# order is important for it to works !  translation_aleat, affaissement,rotate,chang_densite_uniforme

post_function = [
    ]


generation_donne = Gen_new_matrix(
    model_density_path, user_path, output_path,maps_path,tomographies_path,parts_path,component_path,densities_path, nx, ny, nz, liste_tel, generate_function, generate_args, post_function)


number_iteration_sart = 200
number_file_created = 1
number_tomo = 12


#######################################################

""" One time only"""

nb_composant = len(os.listdir(component_path))
if nb_composant < 2:

    generation_donne.generate_components()  # Même processus - unique

print("Generation_component finished")

#####################################################

""" One time only """

liste_tomo = user_path+"tomographies"
nb_tomo = len(os.listdir(liste_tomo))
if nb_tomo <= 40:

    generation_donne.generate_tomographies()  # Même processus - unique

print("Generation_tomographies finished")

####################################################

for i in range(number_file_created):

    density_matrix = generation_donne.generate_new_density_model(
        generate_function, generate_args, post_function)  # if create from original model


    # X = density_matrix

    density_matrix=np.load("/home/jv275250/Code_Git/matrice_speciales/Matrice_moy_250.npy") # Load certain file
     
    select=density_matrix[:,:,0:120]
     
    import numpy as np

# Assuming density_matrix is your 3D numpy matrix of shape (160, 120, 120)

    desired_shape = (160, 120, 140)

# Calculate the amount of padding needed along the third dimension (axis=2)
    pad_width = [(0, 0), (0, 0), (0, desired_shape[2] - select.shape[2])]

# Pad the matrix with zeros to achieve the desired shape
    density_matrix = np.pad(select, pad_width, mode='constant')

# Now padded_density_matrix will have the shape (160, 120, 140) with added zeros along the z-axis

    X=density_matrix

    # if SART on root file

    # opacite = ["/home/jv275250/Code_Git/matrice_speciales/Kheops_VoxelDensity_2000m_woCoordinates.root"]
    # opa_root = uproot.open(opacite[-1])  # FIchier charge
    # extract = np.array(opa_root['Density']).reshape(nx, ny, nz, order='F')

    print("Matrix generated")

    opacity_sart,tomographies_used= generation_donne.projection(
        density_matrix, number_tomo=number_tomo)
    # opacity_sart = generation_donne.opacity_used_by_sart

    # tomographies_used = generation_donne.tomographies_used

    for j in range(len(tomographies_used)):
        tomographies_used[j] = tomographies_used[j].decode('utf-8')

    print("Tomographies et Opacity generated")

    sart_output =generation_donne.generate_output_sart(opacity_sart, tomographies_used, number_iteration_sart,
                                          learning_rate_init=750, lr_rate_multiploer=0.967441, max_coeff_divisor=1000)
    

    for n in range(len(tomographies_used)):
        tomographies_used[n] = tomographies_used[n].decode('utf-8')

    print("SART has finished")

    generation_donne.save_data(density_matrix,name_file="data_training_nn_2_")

    print("File has been saved")


# First element is the densty_map generated from the model
# Second element is the opacity generated through the chosen telescpês
# Third element is the list of telescopes used
# Fourth element is the density_map fond by SART with the opacities

# When loading the file, use allow_pickle=True
