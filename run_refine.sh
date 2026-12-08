#!/bin/bash
#SBATCH --job-name=depsim-refine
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

# MODELS=("glm-4.7-flash" "deepseek-r1:14b" "qwen3.5" "llama3.1:8b" "gpt-oss:20b" "gpt-oss:120b" "gemma3:4b" "qwen3:4b")
MODELS=("gpt-oss:20b" "gpt-oss:120b" )
if (( $# )); then
   MODELS=("$@")
fi


# Loop through each model in the list
for MODEL in "${MODELS[@]}"
do
   echo "---------------------------------------"
   echo "Starting process for: $MODEL"
   echo "---------------------------------------"
   
   # Runs the command 5 times for the current model
   for i in {1..5}
   do
      echo "Execution #$i for $MODEL"
      python refine_final_conversations.py  --refiner "${REFINER_MODEL:-gpt-oss:120b}" --model "$MODEL"

   done
done