import os, sys
import subprocess
self_path = os.path.dirname( os.path.abspath(__file__) ) + '/'
relative_tools_path = '../muonSTT/Tools/'
relative_source_path = '../muonSTT/Simulation/'
sys.path.insert(1, self_path + relative_tools_path)
from file import File
from configuration import Configuration

sys.path.insert(1, self_path + relative_source_path)
from parameters import default_parameters as simulation_parameters

config = Configuration()
config.default_parameters = simulation_parameters

## Now the custom code :

output_folder = './simulations/'


# Load the positions and orientations
file = open('telescope_positions_summary_you_are_using.txt')
gamma_angles = []
head = True
for line in file:
    if not head:
        name,x,y,z,alpha_rad, beta_rad, gamma_rad, days = line.split(',')
        gamma_rad = float(gamma_rad)
        beta_rad = float(beta_rad)
        alpha_rad = float(alpha_rad)
        z = float(z)
        y = float(y)
        x = float(x)
        days = float(days)
        
        config.new()
        config['density'] = 2.2
        config['days_number_limit'] = days
        config['telescope_position.X'] = x
        config['telescope_position.Y'] = y
        config['telescope_position.Z'] = z
        config['telescope_position.alpha_rad'] = alpha_rad
        config['telescope_position.beta_rad'] = beta_rad
        config['telescope_position.gamma_rad'] = gamma_rad
        config['output_filename'] = output_folder + 'sim_graphite_' + name + '_d' + str(config['days_number_limit']) + '.root'
        config['opensky'] = 0
        
        config.new()
        config['days_number_limit'] = 10 # days
        config['telescope_position.gamma_rad'] = gamma_rad
        config['output_filename'] = output_folder + 'sim_opensky_g' + str(config['telescope_position.gamma_rad']) + '_d' + str(config['days_number_limit']) + '.root'
        config['opensky'] = 1

            
        
    head = False


# Parameters

run_modes = {   0: 'slurm',
                1: 'bash'}
load_root = {   'slurm': 'ccenv root 6.18.00',
                'bash': 'source ~/Softwares/root/root_install/bin/thisroot.sh'}

run_mode = run_modes[1]



## Run
macro = File(output_folder+'simulation.cpp')
macro('#include <iostream>')
macro('#include <vector>')
macro('#include "Riostream.h"')
macro('#include "' + self_path+ relative_source_path + 'Simulation.cpp"')
macro('#include "' + self_path + 'geometry/graphite_block.h"')
macro('int simulation(){')
macro('    Simulation simulation;')
macro('    simulation.prepare(ideal_graphite_bloc());')

for i in range(len(config.configs)):

    macro.assign('    simulation.', config.configs[i])
    macro('    simulation.iterate();')
    macro('')



macro('    std::cout << "good bye" << std::endl;')
macro('    return 0;')
macro('}')
macro.write()


script = File(output_folder+'simulation.sh')
script('#!/bin/sh')

script(load_root[run_mode])
script('echo "run root"')
script('root -l <<EOF')
script('.X ' + output_folder+'simulation.cpp')
script('EOF')
script('echo "root over"; sleep 1')


script.write()


p = subprocess.call('echo hello; source '+ output_folder+'simulation.sh; echo over' , shell=True, executable="/bin/bash")



