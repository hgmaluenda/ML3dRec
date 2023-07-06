

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button
import imageio
import os

# import spacepy as sp



class Displayer:
    def __init__(self, voxels_file, x, y, z, direction=2):
        self.voxels = np.load(voxels_file).flatten() # 1D list of the voxels
        self.x = x # 1D list of the x position of the voxels
        self.y = y
        self.z = z
        self.direction = direction
        
        self.name = voxels_file.split('/')[-1].split('.')[0]
        
        
        # self.fig = plt.figure(figsize=(10,10))
        # self.ax = self.fig.add_subplot(projection='3d')
        
        # slider_ax = plt.axes([0.1, 0.25, 0.0225, 0.63])
        # self.slider = Slider(
        #     ax=slider_ax,
        #     label="position",
        #     valmin=self.axis().min(),
        #     valmax=self.axis().max(),
        #     valinit=0,
        #     orientation="vertical"
        # )
        
        # self.slider.on_changed(self.update_slider)
        
        # plt.show()
    
    def axis(self):
        if self.direction==0:
            return self.x
        elif self.direction==1:
            return self.y
        elif self.direction==2:
            return self.z
        assert(False, 'direction must be in [0,1,2]')
    
    def crit(self, value):
        voxels_ok = (self.axis()>=value) * (self.axis()<value+0.25179856)
        return voxels_ok * self.voxels > 0
    
    def slicer(self):
        self.fig = plt.figure(figsize=(10,10))
        self.ax = self.fig.add_subplot(projection='3d')
        
        slider_ax = plt.axes([0.1, 0.25, 0.0225, 0.63])
        self.slider = Slider(
            ax=slider_ax,
            label="position",
            valmin=self.axis().min(),
            valmax=self.axis().max(),
            valinit=0,
            orientation="vertical"
        )
        
        self.slider.on_changed(self.slider_update_from_slider)
        
        plt.show()
    
    def slider_update_from_slider(self, _):
        value = self.slider.val
        self.slicer_update(value, from_slider=True)
    
    def slicer_update(self, value, from_slider=False):
        if not from_slider: self.slider.set_val(value)
        c = self.crit(value)
        self.ax.clear()
        self.ax.scatter(self.x[c],self.y[c],self.z[c],c=self.voxels[c], marker=',', s=scatter_size, cmap='jet',alpha=alpha)#, vmin=vox.min(), vmax=vox.max())
        self.ax.set_title(self.name)
        # cylinder.plot(ax,'k',0.1)


        self.ax.set_xlim(-20,20)
        self.ax.set_ylim(-20,20)
        self.ax.set_zlim(0,35)
        self.ax.set_xlabel('X (m)')
        self.ax.set_ylabel('Y (m)')
        self.ax.set_zlabel('Z (m)')
        # ax.elev = 43
        # ax.azim = -48

        # cylinder.plot(ax,'k',0.1)
        # for elt in cylinder_shapes:
        #     elt.plot(ax,'k')


        self.fig.canvas.draw_idle()
    
    def projections(self):
        data = self.voxels.reshape((160, 120, 140))
        vmax = max([data.sum(0).max(),data.sum(1).max(),data.sum(2).max()])
        plt.figure(figsize=(18,10))

        plt.subplot(231)
        plt.subplots_adjust(bottom=0.1, left=0.01, top=0.9)
        plt.imshow(data.sum(0).T[-1::-1], cmap='jet')#, vmin=0, vmax=vmax)
        plt.title('integral(X)')

        plt.subplot(232)
        plt.imshow(data.sum(1).T[-1::-1], cmap='jet')#, vmin=0, vmax=vmax)
        plt.title('integral(Y)')

        plt.subplot(233)
        plt.imshow(data.sum(2), cmap='jet')#, vmin=0, vmax=vmax)
        plt.title('integral(Z)')
        
        plt.subplot(234)
        plt.imshow(data[80,:,:].T[-1::-1], cmap='jet')#, vmin=0, vmax=vmax)
        plt.title('X middle layer')
        
        plt.subplot(235)
        plt.imshow(data[:,60,:].T[-1::-1], cmap='jet')#, vmin=0, vmax=vmax)
        plt.title('Y middle layer')
        
        plt.subplot(236)
        plt.imshow(data[:,:,70], cmap='jet')#, vmin=0, vmax=vmax)
        plt.title('Z middle layer')
        

        plt.subplots_adjust(bottom=0.1, right=0.83, top=0.9)
        # cax = plt.axes([0.85, 0.1, 0.01, 0.8])
        # plt.colorbar(cax=cax)

        plt.show()
        plt.savefig('images/'+self.name+'_projections.png')
        
        
    def slicer_animate(self):
        self.slicer()
        
        values = np.unique(self.axis())
        values = np.sort(values)
        print(values)
        figures = []
        for value in values:
            self.slicer_update(value)
            figures.append('images/'+'dir'+str(self.direction)+'_value'+str(int(value*100))+'.png')
            plt.savefig(figures[-1])
        
        images = []
        for filename in figures:
            images.append(imageio.imread(filename))
            os.remove(filename)
            
        imageio.mimsave('animations/slicer_'+self.name+'_dir'+str(self.direction)+'.gif', images)
    
    
    
reactor_L = 16.825 * 2
reactor_l = 10.000 * 2
reactor_h = 17.500
scatter_size = 30
# cylinder_shapes = [ sp.Circle([x,0,reactor_h], [[0,reactor_l/2+1,0],[0,0,reactor_l/2+1]]) for x in np.linspace(-reactor_L/2,reactor_L/2,2)]
# cylinder = sp.Cylinder(cylinder_shapes)


voxel_size = 0.25
scatter_size = 10# was 7
alpha = 0.9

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



# disp = Displayer('densities/sart_46p_500i_1000.0lri_to1lrm.npy', x, y, z, 2)
for i in range(10):
    disp = Displayer('matrice_reconstitue/Matrice_'+str(i)+'.npy', x, y, z, 2)
    disp.projections()
# disp.slicer()
    
# for direction in [0,1,2]:
#     disp = Displayer(lr500[-1], x, y, z, direction)
#     disp.slicer_animate()




