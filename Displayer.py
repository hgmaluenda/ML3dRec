import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button
import imageio
import os
from scipy import interpolate

voxel_size = 0.25
scatter_size = 10  # was 7
alpha = 0.9
# plt.switch_backend('agg')


class Displayer:
    def __init__(self, name, matrix, x, y, z, direction=2):
        self.voxels = matrix.flatten()  # 1D list of the voxels
        self.x = x  # 1D list of the x position of the voxels
        self.y = y
        self.z = z
        self.direction = direction
        self.name = name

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
        if self.direction == 0:
            return self.x
        elif self.direction == 1:
            return self.y
        elif self.direction == 2:
            return self.z
        assert (False, 'direction must be in [0,1,2]')

    def crit(self, value):
        voxels_ok = (self.axis() >= value) * (self.axis() < value+0.25179856)
        return voxels_ok * self.voxels > 0

    def slicer(self):
        self.fig = plt.figure(figsize=(10, 10))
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
        if not from_slider:
            self.slider.set_val(value)
        c = self.crit(value)
        self.ax.clear()
        self.ax.scatter(self.x[c], self.y[c], self.z[c], c=self.voxels[c], marker=',',
                        s=scatter_size, cmap='jet', alpha=alpha)  # , vmin=vox.min(), vmax=vox.max())
        self.ax.set_title(self.name)
        # cylinder.plot(ax,'k',0.1)

        self.ax.set_xlim(-20, 20)
        self.ax.set_ylim(-20, 20)
        self.ax.set_zlim(0, 35)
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
        # vmax = max([data.sum(0).max(), data.sum(1).max(), data.sum(2).max()])
        plt.figure(figsize=(10, 10))

        plt.subplot(231)

        plt.subplots_adjust(bottom=0.1, left=0.01, top=0.9)
        plt.imshow(data.sum(0).T[-1::-1], cmap='jet',
                   extent=(0, 30, 0, 35), vmin=0, vmax=None)
        plt.xlabel("Axe Y(m)")
        plt.ylabel("Axe Z(m)")
        # , vmin=0, vmax=vmax)
        plt.title('integral(X)')
        C3 = plt.colorbar(fraction=0.046, pad=0.04)
        C3.set_label("Density (g/cm³)")

        plt.subplot(232)
        plt.imshow(data.sum(1).T[-1::-1], cmap='jet',
                   extent=(0, 40, 0, 35), vmin=0, vmax=None)
        plt.xlabel("Axe X(m)")
        plt.ylabel("Axe Z(m)")
        plt.title('integral(Y)')
        C4 = plt.colorbar(fraction=0.046, pad=0.04)
        C4.set_label("Density (g/cm³)")

        plt.subplot(233)
        plt.imshow(data.sum(2), cmap='jet', extent=(
            0, 30, 0, 40), vmin=0, vmax=None)
        plt.title('integral(Z)')
        plt.xlabel("Axe Y(m)")
        plt.ylabel("Axe X(m)")
        C1 = plt.colorbar(fraction=0.046, pad=0.04)
        C1.set_label("Density (g/cm³)")

        plt.subplot(234)
        # , vmin=0, vmax=vmax)
        plt.imshow(data[80, :, :].T[-1::-1], cmap='jet', extent=(0, 30, 0, 35))
        plt.title('X middle layer')
        plt.xlabel("Axe Y(m)")
        plt.ylabel("Axe Z(m)")
        C5 = plt.colorbar(fraction=0.046, pad=0.04)
        C5.set_label("Density (g/cm³)")

        plt.subplot(235)
        # , vmin=0, vmax=vmax)
        plt.imshow(data[:, 60, :].T[-1::-1], cmap='jet', extent=(0, 40, 0, 35))
        plt.title('Y middle layer')
        plt.xlabel("Axe X(m)")
        plt.ylabel("Axe Z(m)")
        C6 = plt.colorbar(fraction=0.046, pad=0.04)
        C6.set_label("Density (g/cm³)")

        plt.subplot(236)
        plt.imshow(data[:, :, 70], cmap='jet', extent=(
            0, 30, 0, 40))  # , vmin=0, vmax=vmax)
        plt.title('Z middle layer')
        plt.xlabel("Axe Y(m)")
        plt.ylabel("Axe X(m)")
        plt.subplots_adjust(bottom=0.1, right=0.83, top=0.9)

        C2 = plt.colorbar(fraction=0.046, pad=0.04)
        C2.set_label("Density (g/cm³)")

        plt.subplots_adjust(wspace=0.5, hspace=0.5)

        plt.tight_layout()

        # cax = plt.axes([0.85, 0.1, 0.01, 0.8])
        # plt.colorbar(cax=cax)

        indice = len(os.listdir('/home/jv275250/Code_Git/ML3dRec/images'))
        plt.savefig('/home/jv275250/Code_Git/ML3dRec/images/' +
                    self.name+"_Projections_"+str(indice+1), bbox_inches='tight', pad_inches=0)

    def seb_slices(self):

        data = self.voxels.reshape((160, 120, 140))
        # vmax = max([data.sum(0).max(),data.sum(1).max(),data.sum(2).max()])

        fig, axs = plt.subplots(3, 2, figsize=(7, 7))

        # def seb_slice(axis, m, M):
        #     return (axis>m) * (axis<M)
        dmin = 0.2

        s_list = []

        s = self.voxels[((self.z < 12)*(self.z > 11))]
        s = s.reshape((160, 120, -1))
        s = s.mean(2).T
        s[s < dmin] = 0
        s_list.append(s)
        axs[0, 0].imshow(s, vmax=None, vmin=0, extent=(0, 30, 0, 35))
        axs[0, 0].set_xlabel('Axe X(m)')
        axs[0, 0].set_ylabel('Axe Y(m)')

        s = self.voxels[((self.z < 14)*(self.z > 13))]
        s = s.reshape((160, 120, -1))
        s = s.mean(2).T
        s[s < dmin] = 0
        s_list.append(s)
        axs[0, 1].imshow(s, vmax=None, vmin=0, extent=(0, 40, 0, 35))
        axs[0, 1].set_xlabel('Axe X(m)')
        axs[0, 1].set_ylabel('Axe Y(m)')

        s = self.voxels[((self.z < 17)*(self.z > 16))]
        s = s.reshape((160, 120, -1))
        s = s.mean(2).T
        s[s < dmin] = 0
        s_list.append(s)
        axs[1, 0].imshow(s, vmax=None, vmin=0, extent=(0, 30, 0, 40))
        axs[1, 0].set_xlabel('Axe X(m)')
        axs[1, 0].set_ylabel('Axe Y(m)')

        s = self.voxels[((self.z < 24)*(self.z > 23))]
        s = s.reshape((160, 120, -1))
        s = s.mean(2).T
        s[s < dmin] = 0
        s_list.append(s)
        axs[1, 1].imshow(s, vmax=None, vmin=0, extent=(0, 30, 0, 35))
        axs[1, 1].set_xlabel('Axe X(m)')
        axs[1, 1].set_ylabel('Axe Y(m)')

        s = self.voxels[((self.z < 29)*(self.z > 28))]
        s = s.reshape((160, 120, -1))
        s = s.mean(2).T
        s[s < dmin] = 0
        s_list.append(s)
        axs[2, 0].imshow(s, vmax=None, vmin=0, extent=(0, 40, 0, 35))
        axs[2, 0].set_xlabel('Axe X(m)')
        axs[2, 0].set_ylabel('Axe Y(m)')

        s = self.voxels[((self.y < 2)*(self.y > -2))]
        s = s.reshape((160, -1, 140))
        s = s.mean(1).T[::-1]
        s[s < dmin] = 0
        s_list.append(s)
        axs[2, 1].imshow(s, vmax=None, vmin=0, extent=(0, 30, 0, 40))
        axs[2, 1].set_xlabel('Axe X(m)')
        axs[2, 1].set_ylabel('Axe Y(m)')

        colorbars = []
        u = 0
        for i in range(3):
            for j in range(2):

                # Adjust the range and step size according to your data
                axs[i, j].set_xticks(np.arange(0, 41, 10))
                # Adjust the range and step size according to your data
                axs[i, j].set_yticks(np.arange(0, 31, 10))
                # Adjust the range and step size according to your data
                axs[i, j].set_xticklabels(np.arange(0, 41, 10))
                # Adjust the range and step size according to your data
                axs[i, j].set_yticklabels(np.arange(0, 31, 10))
                axs[i, j].set_xlabel('Axe X(m)')
                axs[i, j].set_ylabel('Axe Y(m)')
                axs[i, j].set_aspect('auto')
                img = axs[i, j].imshow(
                    s_list[u], vmax=None, vmin=0, extent=(0, 40, 0, 30))
                colorbar = fig.colorbar(
                    img, ax=axs[i, j], fraction=0.046, pad=0.04)
                colorbar.set_label('Densité (g/cm³)')
                colorbars.append(colorbar)
                u = u+1

        plt.subplots_adjust(wspace=0.5, hspace=0.5)

        indice = len(os.listdir('/home/jv275250/Code_Git/ML3dRec/images'))
        plt.savefig('/home/jv275250/Code_Git/ML3dRec/images/' +
                    self.name+"_Slices_"+str(indice+1), pad_inches=0, bbox_inches='tight')

    def slicer_animate(self):
        self.slicer()

        values = np.unique(self.axis())
        values = np.sort(values)
        print(values)
        figures = []
        for value in values:
            if value > 5 and value < 30:
                self.slicer_update(value)
                figures.append('images/'+'dir'+str(self.direction) +
                               '_value'+str(int(value*100))+'.png')
                plt.savefig(figures[-1])

        images = []
        for filename in figures:
            images.append(imageio.imread(filename))
            os.remove(filename)
        indice = len(os.listdir('/home/jv275250/Code_Git/ML3dRec/animations'))
        imageio.mimsave('animations/slicer_'+str(indice)+'.gif', images)
