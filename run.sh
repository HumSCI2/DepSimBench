#!/bin/bash
#SBATCH --job-name=depsim-generate
#SBATCH --output=slurm_log/%j.log    # %j will be replaced with the job ID
#SBATCH --ntasks=1                     # Number of tasks (usually 1)
#SBATCH --mem=32G
#SBATCH --gres=gpu:1

set -e


if [[ -n "${CONDA_ENV:-}" ]]; then
    if [[ -z "${CONDA_SH:-}" ]]; then
        conda_base=$(conda info --base)
        CONDA_SH="$conda_base/etc/profile.d/conda.sh"
    fi
    source "$CONDA_SH"
    conda activate "$CONDA_ENV"
fi

#set the ollama port
export OLLAMA_HOST="127.0.0.1:$((11000 + SLURM_JOB_ID % 1000))"

ollama serve &
sleep 15 

python generate_final_conversations_all.py --model "${1:-qwen3.5:4b}"