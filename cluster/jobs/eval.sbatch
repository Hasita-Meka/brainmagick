#!/bin/bash

#SBATCH --job-name=train

#SBATCH --partition=courses-gpu

#SBATCH --gres=gpu:p100:1

#SBATCH --time=02:00:00

#SBATCH --cpus-per-task=8

#SBATCH --mem=64G

#SBATCH --output=/courses/CS7150.202710/students/meka.ha/logs/%x-%j.out

P=/courses/CS7150.202710/students/meka.ha

cd $P/brainmagick

module load miniconda3/25.9.1

eval "$(conda shell.bash hook)"

conda activate $P/envs/bm

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

echo "Started: $(date)  args: $*"

python -m scripts.run_eval_probs "$@"

echo "Finished: $(date)"

