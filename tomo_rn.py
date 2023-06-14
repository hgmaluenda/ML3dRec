from pyTomomu_Tomography import Tomography_py
import numpy as np
import matplotlib.pyplot as plt
import uproot


path = '/home/jv275250/Code_Git/ML3dRec/'


def display_tomo(title, opacity, muonflux, os_muonflux, distmat_red, distmat_col, distmat_ysm):
    fig, (ax1, ax2, ax2b, ax3, ax4, ax5) = plt.subplots(1, 6, figsize=(20, 5))

    ax1.matshow(opacity)
    ax1.set_title('opacity')

    ax2.matshow(muonflux)
    ax2.set_title('muonflux')

    ax2b.matshow(os_muonflux)
    ax2b.set_title('o.sky muonflux')

    ax3.hist(distmat_red, 50)
    ax3.set_title('distmat_red')

    ax4.hist(distmat_col, 50)
    ax4.set_title('distmat_col')

    ax5.hist(distmat_ysm, 50)
    ax5.set_title('distmat_ysm')

    fig.tight_layout()
    plt.savefig(title+'.png')
    # plt.show()
    plt.close()


class Tomography_rn():

    def __init__(self):

        fichier = open(path+'maps/real_positions.txt', 'r')
        self.nvx, self.nvy, self.nvz = 160, 120, 140
        self.nv = 'nv_' + str(self.nvx)+'_'+str(self.nvy)+'_'+str(self.nvz)

        self.tomographies_processed = []
        self.telescopes, self.positions, self.x, self.y, self.z, self.alpha, self.beta, self.gamma, self.days = [
        ], [], [], [], [], [], [], [], []

        head = True
        for line in fichier:
            if not head:
                name, x_, y_, z_, alpha_, beta_, gamma_, days_ = line.split(
                    ',')
                tel, pos = name.split('_')
                self.telescopes.append(tel)
                self.positions.append(pos[1:])
                self.x.append(float(x_))
                self.y.append(float(y_))
                self.z.append(float(z_))
                self.alpha.append(float(alpha_))
                self.beta.append(float(beta_))
                self.gamma.append(float(gamma_))
                self.days.append(float(days_))
            head = False
        # N'est pas égal à 100 tout le temps
        self.opensky_sim_time = float(100)

    def launch(self):

        for i in range(len(self.telescopes)):
            tel_pos = self.telescopes[i]+'_P'+self.positions[i]
            duration_days = self.days[i]

            # 'sim_'+telescopes[i]+'_P'+positions[i]+'/2_final/'
            filename = 'real_positions.txt' + \
                self.telescopes[i]+'_P'+self.positions[i] + \
                '_d'+str(self.days[i])+'.root'

            duration_days = 15

            print(filename)
            if duration_days > 0:
                assert self.beta[i] == 0, 'Not prepared for that yet'

                tomo_rayons_3D = Tomography_py()

                tomo_rayons_3D.compute_distances = 1
                tomo_rayons_3D.compute_opacities = 0

                tomo_rayons_3D.input_data = path+filename
                tomo_rayons_3D.input_data_is_simulated = True
                tomo_rayons_3D.input_opensky_is_simulated = True

                tomo_rayons_3D.telescope_position_x = self.x[i]
                tomo_rayons_3D.telescope_position_y = self.y[i]
                tomo_rayons_3D.telescope_position_z = self.z[i]
                tomo_rayons_3D.telescope_position_alpha_rad = self.alpha[i]
                tomo_rayons_3D.telescope_position_beta_rad = self.beta[i]
                tomo_rayons_3D.telescope_position_gamma_rad = self.gamma[i]

                tomo_rayons_3D.nvx = self.nvx
                tomo_rayons_3D.nvy = self.nvy
                tomo_rayons_3D.nvz = self.nvz

                tomo_rayons_3D.geometry_simulation_days = duration_days
                tomo_rayons_3D.geometry_tomography_days = duration_days
                tomo_rayons_3D.opensky_simulation_days = self.opensky_sim_time
                tomo_rayons_3D.opensky_tomography_days = self.opensky_sim_time

                tomo_rayons_3D.output_file = path+'tomographies/'+'graphite_'+tel_pos + \
                    '_d'+str(self.days[i])+'_osd'+str(tomo_rayons_3D.opensky_tomography_days) + \
                    '_tomo_rayons_3D_'+self.nv+'.root'

                tomo_rayons_3D.input_opensky = path + 'sim_opensky_g' + \
                    str(self.gamma[i]) + '_d' + \
                    str(float(tomo_rayons_3D.opensky_tomography_days)) + '.root'

                r = tomo_rayons_3D.run()

                if r == 0:
                    self.tomographies_processed.append(
                        str(tomo_rayons_3D.output_file)[2:-1])
                    root_file = uproot.open(self.tomographies_processed[-1])
                    opacity = np.array(
                        root_file['T']['opacity'].array()).reshape((100, 100))
                    muonflux = np.array(
                        root_file['T']['muonflux'].array()).reshape((100, 100))
                    os_muonflux = np.array(
                        root_file['T']['os_muonflux'].array()).reshape((100, 100))
                    distmat_red = np.array(
                        root_file['T']['distmat_red'].array()).flatten()
                    distmat_col = np.array(
                        root_file['T']['distmat_col'].array()).flatten()
                    distmat_ysm = np.array(
                        root_file['T']['distmat_ysm'].array()).flatten()
                    display_tomo(self.tomographies_processed[-1], opacity, muonflux,
                                 os_muonflux, distmat_red, distmat_col, distmat_ysm)


generation_tomo = Tomography_rn()
generation_tomo.launch()


# Ancien code


# print(dir(Tomography_py))
# # modify the txt file to change the telescope positions.


# fichier = open(path+'maps/real_positions.txt', 'r')
# nvx, nvy, nvz = 160, 120, 140
# nv = 'nv_' + str(nvx)+'_'+str(nvy)+'_'+str(nvz)
# tomographies_processed = []


# telescopes, positions, x, y, z, alpha, beta, gamma, days = [
# ], [], [], [], [], [], [], [], []
# head = True
# for line in fichier:
#     if not head:
#         name, x_, y_, z_, alpha_, beta_, gamma_, days_ = line.split(',')
#         tel, pos = name.split('_')
#         telescopes.append(tel)
#         positions.append(pos[1:])
#         x.append(float(x_))
#         y.append(float(y_))
#         z.append(float(z_))
#         alpha.append(float(alpha_))
#         beta.append(float(beta_))
#         gamma.append(float(gamma_))
#         days.append(float(days_))
#     head = False
# opensky_sim_time = float(100)  # N'est pas égal à 100 tout le temps


# for i in range(len(telescopes)):
#     tel_pos = telescopes[i]+'_P'+positions[i]
#     duration_days = days[i]

#     # 'sim_'+telescopes[i]+'_P'+positions[i]+'/2_final/'
#     filename = 'real_positions.txt' + \
#         telescopes[i]+'_P'+positions[i]+'_d'+str(days[i])+'.root'

#     duration_days = 15

#     print(filename)
#     if duration_days > 0:
#         assert beta[i] == 0, 'Not prepared for that yet'

#         tomo_rayons_3D = Tomography_py()

#         tomo_rayons_3D.compute_distances = 1
#         tomo_rayons_3D.compute_opacities = 0

#         tomo_rayons_3D.input_data = path+filename
#         tomo_rayons_3D.input_data_is_simulated = True
#         tomo_rayons_3D.input_opensky_is_simulated = True

#         tomo_rayons_3D.telescope_position_x = x[i]
#         tomo_rayons_3D.telescope_position_y = y[i]
#         tomo_rayons_3D.telescope_position_z = z[i]
#         tomo_rayons_3D.telescope_position_alpha_rad = alpha[i]
#         tomo_rayons_3D.telescope_position_beta_rad = beta[i]
#         tomo_rayons_3D.telescope_position_gamma_rad = gamma[i]

#         tomo_rayons_3D.nvx = nvx
#         tomo_rayons_3D.nvy = nvy
#         tomo_rayons_3D.nvz = nvz

#         tomo_rayons_3D.geometry_simulation_days = duration_days
#         tomo_rayons_3D.geometry_tomography_days = duration_days
#         tomo_rayons_3D.opensky_simulation_days = opensky_sim_time
#         tomo_rayons_3D.opensky_tomography_days = opensky_sim_time

#         tomo_rayons_3D.output_file = path+'tomographies/'+'graphite_'+tel_pos + \
#             '_d'+str(days[i])+'_osd'+str(tomo_rayons_3D.opensky_tomography_days) + \
#             '_tomo_rayons_3D_'+nv+'.root'

#         tomo_rayons_3D.input_opensky = path + 'sim_opensky_g' + \
#             str(gamma[i]) + '_d' + \
#             str(float(tomo_rayons_3D.opensky_tomography_days)) + '.root'

#         r = tomo_rayons_3D.run()

#         if r == 0:
#             tomographies_processed.append(
#                 str(tomo_rayons_3D.output_file)[2:-1])
#             root_file = uproot.open(tomographies_processed[-1])
#             opacity = np.array(
#                 root_file['T']['opacity'].array()).reshape((100, 100))
#             muonflux = np.array(
#                 root_file['T']['muonflux'].array()).reshape((100, 100))
#             os_muonflux = np.array(
#                 root_file['T']['os_muonflux'].array()).reshape((100, 100))
#             distmat_red = np.array(
#                 root_file['T']['distmat_red'].array()).flatten()
#             distmat_col = np.array(
#                 root_file['T']['distmat_col'].array()).flatten()
#             distmat_ysm = np.array(
#                 root_file['T']['distmat_ysm'].array()).flatten()
#             display_tomo(tomographies_processed[-1], opacity, muonflux,
#                          os_muonflux, distmat_red, distmat_col, distmat_ysm)
