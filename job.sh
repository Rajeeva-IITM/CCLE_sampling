#!/bin/bash


export GUROBI_LICENSE=/home/rajeeva/gurobi.lic
# Example run
python sample_models.py --model_dir 'outputs/built_models/spectra_biomass/'\
 --output_dir 'outputs/sampling/spectra_optimBiomass' \
 --growth_path 'outputs/characterization/spectra_optimBiomass/growths.csv'\
 --sample_size 5000 \
 --njobs 8
 
