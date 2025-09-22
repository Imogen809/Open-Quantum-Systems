#!/bin/bash --login

#SBATCH -p multicore               # Partition name
#SBATCH -n 4                      # Number of cores
#SBATCH -t 7-0                     # Walltime (7 days)
#SBATCH -a 1-3                 # Job array range
#SBATCH -e ./output/%A_%a.err      # Standard error output
#SBATCH -o ./output/%A_%a.out      # Standard output

# number of cores
export OMP_NUM_THREADS=$SLURM_NTASKS

# job array index, being used as a RC hilbert space dimension
# export M=$(echo "scale=2; 6 + (2 * ($SLURM_ARRAY_TASK_ID-1))" | bc)
export M=3 # Hilbert space dimension of RC

export CHI=$(echo "scale=2; 0 + ($SLURM_ARRAY_TASK_ID-1)" | bc)

# time parameters
export DT=0.01 # time step size
export T0=0.0 # initial time
export TF=10.0 # final time

# system parameters
export EPS=1000 # energy splitting
export DELTA=200 # driving amplitude
export OMEGA=900 # driving frequency

# bath parameters.p
export ALPHA=1 # bath coupling strength
export TEMPRATURE=300 # temperature
export GAMMA=10 # bath correlation time
export W0=220 # bath cutoff frequency

# conversion for units
export CONV=0.188

# work-counting parameters
export DCHI=0.0005 # counting field step size
export CHI_MAX=1

# initial system state
export INIT_STATE=1 # 1 for |g>, 2 for |e>, 3 for |+>, 4 for |->

# load required modules
module load apps/binapps/anaconda3/2023.09

# run the wcf file
python WC_stats.py
 
