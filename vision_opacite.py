import numpy as np
import matplotlib.pyplot as plt
import uproot


def vision_opacite(nom_fichier):
    
    
    path='/home/jv275250/Code_Git/ML3dRec/opacities/' # absolute
    file=str(path)+str(nom_fichier)+str('.root')
    
    
    Opacite=[]
    Opacite.append(str(file))
    Opa_root=uproot.open(Opacite[-1]) # FIchier chargé
    Array=np.array(Opa_root['T'])
    Array=Array.reshape(100,100) # Passage 1,1,10000 à 100 100 
    plt.matshow(Array)
    plt.show()
    
    
vision_opacite("opacity_it0_proj0")
vision_opacite("opacity_it0_proj1")
vision_opacite("opacity_it0_proj2")