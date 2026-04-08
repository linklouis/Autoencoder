#!/bin/bash --login

#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=16

source /usr/local/miniforge/miniforge3/etc/profile.d/conda.sh
conda activate ~/.conda/envs/autoencoder/
python sbatch_training.py