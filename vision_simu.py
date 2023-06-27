import numpy as np
import matplotlib.pyplot as plt
import uproot

# import matplotlib as mpl
# mpl.rcParams['agg.path.chunksize'] = 10000



def vision(nom_fichier):
    path='/home/jv275250/Code_Git/ML3dRec/simulations/'
    file=str(path)+str(nom_fichier)+str('.root')


    
    Tomography=[]
    Tomography.append(str(file))
    root_file=uproot.open(Tomography[-1])
    theta=np.array(root_file['T']['mc_ttheta'].array())
    phi=np.array(root_file['T']['mc_tphi'].array())
    
    
    # y=np.array(root_file['T']['mc_Y0'].array())
    # x=np.array(root_file['T']['mc_X0'].array())
    # resy=np.array(root_file['T']['mc_resy'].array())
    # resx=np.array(root_file['T']['mc_resx'].array())
    # ismuon=np.array(root_file['T']['mc_ismuon'].array())
    # evn=np.array(root_file['T']['mc_evn'].array())
    
    # plt.hist2d(x, y,bins=100)
    # plt.title("X"",Y")
    # plt.colorbar()
    # plt.show()
    
    
    plt.hist2d(theta,phi,bins=100)
    plt.title("Theta,Phi")
    plt.colorbar()
    plt.axis([-1.5, 1.5, -1.5,1.5])
    plt.show()
    plt.close()
    
    
    # plt.hist2d(resx,resy,bins=100,cmin=10000)
    
    # plt.title("Resx,resy")
    # plt.colorbar()
    # plt.show()

    
vision("sim_graphite_T1_P1_d15.0")
vision("sim_graphite_T8_P2_d15.0")
vision("sim_graphite_T16_P2_d15.0")

    
# T8_P2,30,0,0,1.57,0,1.767,1
    

    
 
    
    
    

# file = open('/home/jv275250/Code_Git/ML3dRec/telescope_positions_summary_you_are_using.txt')
# gamma_angles = []
# head = True
# for line in file:
#     if not head:
#         name,x,y,z,alpha_rad, beta_rad, gamma_rad, days = line.split(',')
#         gamma_rad = float(gamma_rad)
#         beta_rad = float(beta_rad)
#         alpha_rad = float(alpha_rad)
#         z = float(z)
#         y = float(y)
#         x = float(x)
#         days = float(days)
#         Simu_file= '/home/jv275250/Code_Git/ML3dRec/simulations/'  + 'sim_graphite_' + name + '_d' + str(float(days)) + '.root'
        


#         Simu=[]
#         Simu.append(str(Simu_file))

#         root_file = uproot.open(Simu[-1])



#         opacity = np.array(root_file['T']['opacity'].array()).reshape((100,100))
#         muonflux = np.array(root_file['T']['muonflux'].array()).reshape((100,100))
#         os_muonflux = np.array(root_file['T']['os_muonflux'].array()).reshape((100,100))
#         distmat_red = np.array(root_file['T']['distmat_red'].array()).flatten()
#         distmat_col = np.array(root_file['T']['distmat_col'].array()).flatten()
#         distmat_ysm = np.array(root_file['T']['distmat_ysm'].array()).flatten()
#         display_tomo(root_file[-1], opacity, muonflux,os_muonflux, distmat_red, distmat_col, distmat_ysm)



# Theta=np.array(root_file['T']['mc_ttheta'].array())
# Phi=np.array(root_file['T']['mc_tphi'].array())


