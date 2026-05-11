#!/bin/bash


export GUROBI_LICENSE=/home/rajeeva/gurobi.lic
# Example run
python sample_models.py --model_dir 'outputs/built_models/spectra_tradeoff/'\
 --output_dir 'outputs/sampling/spectra_tradeOff' \
 --growth_path 'outputs/characterization/spectra_tradeoff/growths.csv'\
 --sample_size 5000 \
 --njobs 8
 
