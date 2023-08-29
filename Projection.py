import os
import random as rd
import copy as copy
from pyTomomu_Sart import Sart_py
import numpy as np

# List tomographies


class Projection:
    
    
    """ Use a model density and telescopes to calculate opacities """ 

    def __init__(self, user_path,tomographies_path, nx=160, ny=120, nz=140):

        self.path_min = user_path
        self.nvx, self.nvy, self.nvz = nx, ny, nz
        self.nv_xyz_desc = 'nv_'+str(self.nvx) + \
            '_'+str(self.nvy)+'_'+str(self.nvz)
        self.tomographies_path = tomographies_path

    def load_tomo(self, lim_tomography, liste_tomo):

        tomographies = []

        tomo_folder = self.tomographies_path
        liste_folder = os.listdir(tomo_folder)
        rd.shuffle(liste_folder)
        for file in liste_folder:

            if len(tomographies) < lim_tomography:

                if not '.png' in file and self.nv_xyz_desc in file:
                    tomographies.append(tomo_folder+file)

        # if liste_tomo==[]:

        #     tomo_folder = self.path_min+'tomographies/'
        #     liste_folder = os.listdir(tomo_folder)
        #     rd.shuffle(liste_folder)
        #     for file in liste_folder:

        #         if len(tomographies) < lim_tomography:

        #             if not '.png' in file and self.nv_xyz_desc in file:
        #                 tomographies.append(tomo_folder+file)
        #     tomographies = liste_tomo

        # else :
        #     tomographies = liste_tomo

        self.tomographies = tomographies

    def load_map(self, matrice):

        # path_density = self.path_min + 'new_matrix/'
        # liste_density = os.listdir(path_density)
        # density_picked = rd.choice(liste_density)
        # matrix_used = density_picked.split("_")[1][:3]
        # model_density = np.load(path_density + density_picked)

        model_density = matrice.flatten(order='F')

        self.model_density = model_density

    def launch(self, tomographies, model_density):

        sart = Sart_py()

        self.tomographies = tomographies
        self.model_density = model_density

        sart.tomographies = self.tomographies
        sart.nvx = self.nvx
        sart.nvy = self.nvy
        sart.nvz = self.nvz
        sart.nxr = [1] * len(self.tomographies)
        sart.nyr = [1] * len(self.tomographies)
        sart.nttr = [100] * len(self.tomographies)
        sart.ntpr = [100] * len(self.tomographies)
        sart.density = self.model_density
        sart.count_coefficient()
        sart.read_files()

        sart.project()

        self.opacity_projected = sart.opacity_projected

        sart.project()

        # plt.matshow(self.opacitit_projected.reshape(
        #     (-1, 10000)).reshape((-1, 100, 100), order='F').reshape((-1, 100)))

        sart.dealloc()

        # np.save(self.path_min+"opacities/"+'tomography_'+str(self.indice)+'_.npy', sart.opacity_projected)

        # np.savetxt(self.path_min+"list_tomo_ray3D/tomography_"+str(self.indice)+"_telescope.txt",
        #            np.array(self.copy_tomo), fmt='%s')  # Sauvegarde dans l'ordre, les telescopes utilises
