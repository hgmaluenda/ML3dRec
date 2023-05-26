import numpy as np


from Displayer import Displayer


space_x_resolution = [-20,20,160]
space_y_resolution = [-15,15,120]
space_z_resolution = [0,35,140]
xAxis = np.linspace(space_x_resolution[0], space_x_resolution[1], space_x_resolution[2])
yAxis = np.linspace(space_y_resolution[0], space_y_resolution[1], space_y_resolution[2])
zAxis = np.linspace(space_z_resolution[0], space_z_resolution[1], space_z_resolution[2])
y,x,z = np.meshgrid(yAxis, xAxis, zAxis)
x = x.flatten()
y = y.flatten()
z = z.flatten()


direction = 2 # Modifie la selection 


disp = Displayer('/home/jv275250/Code_Git/ML3dRec/Nvx_densite/data.npy', x, y, z, direction)
disp2= Displayer("/home/jv275250/Code_Git/ML3dRec/densities/sart_h1_rl0_rc1_p3_i0_lri500.0_lrm1.0.npy", x, y, z, direction)

# disp.projections() # afficheur typique de la sortie de SART
# disp2.projections()

# disp.seb_slices() # afficheur du papier sur G2
# disp2.seb_slices()

# disp.slicer() # afficheur avec un slider dans la direction de la variable "direction"
# disp2.slicer()


disp.slicer_animate() #comme le slider mais animé
disp2.slicer_animate()


f1=Displayer('/home/jv275250/Code_Git/ML3dRec/Nvx_densite/0.npy', x, y, z, direction)
f2=Displayer('/home/jv275250/Code_Git/ML3dRec/Nvx_densite/1.npy', x, y, z, direction)
f3=Displayer('/home/jv275250/Code_Git/ML3dRec/Nvx_densite/2.npy', x, y, z, direction)
f4=Displayer('/home/jv275250/Code_Git/ML3dRec/Nvx_densite/3.npy', x, y, z, direction)
f5=Displayer('/home/jv275250/Code_Git/ML3dRec/Nvx_densite/4.npy', x, y, z, direction)

f1.slicer_animate()
f2.slicer_animate()
f3.slicer_animate()
f4.slicer_animate()
f5.slicer_animate()