from pyTomomu_Tomography import Tomography_py
import numpy as np
import matplotlib.pyplot as plt
import uproot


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


# Load the positions and orientations
file = open('telescope_positions_summary_you_are_using.txt')

telescopes, positions, x, y, z, alpha, beta, gamma, days = [
], [], [], [], [], [], [], [], []

head = True
for line in file:
    if not head:
        name, x_, y_, z_, alpha_, beta_, gamma_, days_ = line.split(',')
        tel, pos = name.split('_')
        telescopes.append(tel)
        positions.append(pos[1:])
        x.append(float(x_))
        y.append(float(y_))
        z.append(float(z_))
        alpha.append(float(alpha_))
        beta.append(float(beta_))
        gamma.append(float(gamma_))
        days.append(float(days_))
    head = False


opensky_sim_time = 100


# Compute the tomographies


nvx, nvy, nvz = 160, 120, 140

nv = 'nv_' + str(nvx)+'_'+str(nvy)+'_'+str(nvz)


tomographies_processed = []


for i in range(len(telescopes)):
    tel_pos = telescopes[i]+'_P'+positions[i]
    duration_days = days[i]

    # 'sim_'+telescopes[i]+'_P'+positions[i]+'/2_final/'
    path = '/home/bl268739/Documents/3dNNRecons/simulations/'
    filename = 'sim_graphite_'+telescopes[i] + \
        '_P'+positions[i]+'_d'+str(days[i])+'.root'
    try:
        data_tr = uproot.open(path+filename)['Tmeta']
        max_ts = np.array(data_tr['max_time'])
        duration_days = max_ts.sum()/60/60/24
    except:
        print('! Cannot find file or open Tmeta tree for ', tel_pos)

    print(filename)
    if duration_days > 0:
        assert beta[i] == 0, 'Not prepared for that yet'

        tomography = Tomography_py()
        tomography.input_data = path+filename
        tomography.input_data_is_simulated = True
        tomography.input_opensky_is_simulated = True

        tomography.telescope_position_x = x[i]
        tomography.telescope_position_y = y[i]
        tomography.telescope_position_z = z[i]
        tomography.telescope_position_alpha_rad = alpha[i]
        tomography.telescope_position_beta_rad = beta[i]
        tomography.telescope_position_gamma_rad = gamma[i]

        tomography.nvx = nvx
        tomography.nvy = nvy
        tomography.nvz = nvz

        tomography.geometry_simulation_days = duration_days
        tomography.geometry_tomography_days = duration_days

        tomography.opensky_simulation_days = opensky_sim_time
        tomography.opensky_tomography_days = opensky_sim_time

        tomography.output_file = '/home/bl268739/Documents/3dNNRecons/tomographies/'+'graphite_'+tel_pos + \
            '_d'+str(days[i])+'_osd'+str(tomography.opensky_tomography_days) + \
            '_tomography_'+nv+'.root'

        tomography.input_opensky = path + 'sim_opensky_g' + \
            str(gamma[i]) + '_d' + \
            str(int(tomography.opensky_tomography_days)) + '.root'

        r = tomography.run()

        if r == 0:
            tomographies_processed.append(str(tomography.output_file)[2:-1])
            root_file = uproot.open(tomographies_processed[-1])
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
            display_tomo(tomographies_processed[-1], opacity, muonflux,
                         os_muonflux, distmat_red, distmat_col, distmat_ysm)
