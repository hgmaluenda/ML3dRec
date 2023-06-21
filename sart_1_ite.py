import numpy as np
import os
import matplotlib.pyplot as plt
import random as rd
import copy as copy
from pyTomomu_Sart import Sart_py




# List tomographies


class Sart_1ite:

    def __init__(self,user_path):

        self.path_min=user_path
        self.nvx, self.nvy, self.nvz = 160, 120, 140
        self.nv_xyz_desc = 'nv_'+str(self.nvx) + \
            '_'+str(self.nvy)+'_'+str(self.nvz)
            

    def load_tomo(self,lim_tomography,random=True):

        tomographies = []

        if random == True:
            tomo_folder = self.path_min+'tomographies/'
            liste_folder = os.listdir(tomo_folder)
            rd.shuffle(liste_folder)
            self.indice = 0
            dossier_ray = self.path_min + 'list_tomo_ray3D'
            liste_tomo = os.listdir(dossier_ray)
        
        else:
            
            


        for file in liste_folder:

            if len(tomographies) < lim_tomography:  # 6 par securite ppour la RAM

                if not '.png' in file and self.nv_xyz_desc in file:
                    tomographies.append(tomo_folder+file)
            if len(tomographies) == lim_tomography:  # Once the limit has been reached
                for name in liste_tomo:

                    if int(name.split("_")[1][0]) >= self.indice:
                        self.indice = int(name.split("_")[1])+1

        self.copy_tomo = copy.deepcopy(tomographies)
        self.tomographies = tomographies

    def load_map(self,matrice):

        # path_density = self.path_min + 'new_matrix/'
        # liste_density = os.listdir(path_density)
        # density_picked = rd.choice(liste_density)
        # matrix_used = density_picked.split("_")[1][:3]
        # model_density = np.load(path_density + density_picked)
        
        
        model_density = matrice.flatten(order='F')

        self.model_density = model_density

    def launch(self):

        sart = Sart_py()

        sart.tomographies = self.tomographies
        sart.nvx = self.nvx
        sart.nvy = self.nvy
        sart.nvz = self.nvz
        sart.nxr = [1] * len(self.tomographies)
        sart.nyr = [1] * len(self.tomographies)
        sart.nttr = [100] * len(self.tomographies)
        sart.ntpr = [100] * len(self.tomographies)
        sart.count_coefficient()
        sart.read_files()
        sart.project()

        sart.density = self.model_density

        sart.project()

        plt.matshow(sart.opacity_projected.reshape(
            (-1, 10000)).reshape((-1, 100, 100), order='F').reshape((-1, 100)))
        
        return sart.opacity_projected,self.copy_tomo

        # np.save(self.path_min+"opacities/"+'tomography_'+str(self.indice)+'_.npy', sart.opacity_projected)

        # np.savetxt(self.path_min+"list_tomo_ray3D/tomography_"+str(self.indice)+"_telescope.txt",
        #            np.array(self.copy_tomo), fmt='%s')  # Sauvegarde dans l'ordre, les telescopes utilises



# user_path=user_path = "/home/jv275250/Code_Git/ML3dRec/"

# generation_opacite = Sart_1ite(user_path)
# generation_opacite.load_map()
# generation_opacite.load_tomo()
# generation_opacite.launch() 

