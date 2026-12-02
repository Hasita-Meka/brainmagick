#!/bin/bash

#SBATCH --job-name=download_brennan

#SBATCH --partition=courses

#SBATCH --time=06:00:00

#SBATCH --cpus-per-task=8

#SBATCH --mem=32G

#SBATCH --output=/courses/CS7150.202710/students/meka.ha/logs/download_brennan-%j.out

P=/courses/CS7150.202710/students/meka.ha

cd $P/brainmagick

module load miniconda3/25.9.1

eval "$(conda shell.bash hook)"

conda activate $P/envs/bm

echo "Started: $(date)"

dora run download_only=true 'dset.selections=[brennan2019]'

echo "Finished: $(date)"

du -sh $P/data/brennan2019 $P/cache

