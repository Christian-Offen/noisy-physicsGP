#!/bin/bash
#SBATCH --job-name=nigp_mcmc
#SBATCH --qos=bbdefault
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=48:00:00
#SBATCH --mem=8G
#SBATCH --output=logs_%j.out
#SBATCH --error=logs_%j.err
#SBATCH --mail-user=c.offen@bham.ac.uk
#SBATCH --mail-type=ALL

# Clear module environment and load Julia
module purge
module load bluebear
module load bear-apps/2024a/live
module load Julia/1.12.2-linux-x86_64

# Force GR backend to run headless (prevents job hanging on Plots)
export GKSwstype=100

# Match Julia thread count to Slurm requested CPUs
export JULIA_NUM_THREADS=$SLURM_CPUS_PER_TASK

# Execute Julia script
julia --threads=$SLURM_CPUS_PER_TASK --project=. "Test4_v2/test4_v2.jl"