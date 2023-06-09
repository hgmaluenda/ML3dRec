import numpy as np

class DensitySet:
    
    def __init__(self):
        self.opacities = []
        None
        
    def load_matrix(self, file_path):
        # load a npy file given it's path
        return None
    
    def set_position(self, xs, ys, zs, alphas, betas, gammas):
        # create a file with the 3D rays
        return None
    
    def compute_opacities(self):
        # compute the 2D opacity maps for every position that was set
        # store the result in an attribute
        return None
    
    def reconstruct(self):
        # run a reconstruction with the opacities at the right positions
        return None
    
    def save(self):
        # save the appropriate information:
            # reconstruction result
            # what position where used ?
            # what opacities where computed ?
            # ...
        return None


# Usage in another file:


generator = DensitySet()

for i in range(number_of_matrix_to_take):
    generator.load_matrix(one_generated_matrix) # one .npy model of the UNGGset
    
    # fill xs, ys, zs, alphas, betas, gammas
    # all positions could be randomly taken from the real positions
    #  that are given in a txt file
    generator.set_positions(xs, ys, zs, alphas, betas, gammas) # First position
    
    generator.compute_opacities()
    generator.reconstruct()
    generator.save()




