#include <iostream>
#include <vector>
#include "Riostream.h"
#include "[____insert_good_path____]/Simulation/Simulation.cpp"
#include "maps/____insert_geometry_file____.h"

int simulations(){
    std::cout << "simulation" <<100<< std::endl;

    // Create simulation object
    Simulation simulation;

    // Set general parameters
    simulation.days_number_limit = 1;
    simulation.muons_number_limit = 0;
    simulation.opensky = 0;
    simulation.density = 2.0;
    simulation.muon_model = "guan";
    simulation.minimum_momentum = 0.1;
    simulation.with_electron = 0;
    simulation.distance_calculation = 1;
    simulation.nbins = 100;
    simulation.prepare(ideal_graphite_bloc());

    // Run different simulations
    
    // Set some parameters
    simulation.output_filename = "./sim_+5.575_+4.764.root";
    simulation.telescope_position.X = +5.575;
    simulation.telescope_position.Y = +4.764;
    simulation.telescope_position.X = 0.0;
    simulation.telescope_position.alpha_rad = 0.0;
    simulation.telescope_position.beta_rad = 0.0;
    simulation.telescope_position.gamma_rad = 0.0;
    simulation.iterate(); // start the simulation

    // Set some parameters
    simulation.output_filename = "./sim_-3.475_+4.764.root";
    simulation.telescope_position.X = -3.475;
    simulation.telescope_position.Y = +4.764;
    simulation.telescope_position.X = 0.0;
    simulation.telescope_position.alpha_rad = 0.0;
    simulation.telescope_position.beta_rad = 0.0;
    simulation.telescope_position.gamma_rad = 0.0;
    simulation.iterate(); // start the simulation

    // Set some parameters
    simulation.output_filename = "./sim_+5.575_-4.764.root";
    simulation.telescope_position.X = +5.575;
    simulation.telescope_position.Y = -4.764;
    simulation.telescope_position.X = 0.0;
    simulation.telescope_position.alpha_rad = 0.0;
    simulation.telescope_position.beta_rad = 0.0;
    simulation.telescope_position.gamma_rad = 0.0;
    simulation.iterate(); // start the simulation

    // Set some parameters
    simulation.output_filename = "./sim_-3.475_-4.764.root";
    simulation.telescope_position.X = -3.475;
    simulation.telescope_position.Y = -4.764;
    simulation.telescope_position.X = 0.0;
    simulation.telescope_position.alpha_rad = 0.0;
    simulation.telescope_position.beta_rad = 0.0;
    simulation.telescope_position.gamma_rad = 0.0;
    simulation.iterate(); // start the simulation

    std::cout << "Good bye !" << std::endl;
    return 0;
}
