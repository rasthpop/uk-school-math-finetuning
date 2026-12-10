#!/bin/bash
# One GPU job running the command given as arguments. Submitted by the Makefile:
#   sbatch $(SBATCH_ARGS) slurm/job.sbatch python finetune/train.py ...
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
[[ -n ${MODULES:-} ]] && module load $MODULES
source .venv/bin/activate
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
echo "job $SLURM_JOB_ID on $SLURM_JOB_NODELIST: $*"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
srun "$@"
