# Task 2 (fine-tuning) on a Slurm cluster. Task 1 (prompting) is inference/prompting.ipynb on Kaggle.
#
#   make env                                   # once, on the login node
#   make data  MODELS_DIR=/shared/models TEACHER=gemma-3-27b-it
#   make train MODELS_DIR=/shared/models MODEL=gemma-3-4b-it
#   make push  HF_REPO=<hf-user>/gemma3-4b-uk-math
#
# MODEL / TEACHER: a folder name inside MODELS_DIR (found at any depth) or a path.

MODELS_DIR  ?=
MODEL       ?= gemma-3-4b-it
TEACHER     ?= $(MODEL)
N           ?= 8
RUN         ?= $(MODEL)-uk-math
HF_REPO     ?= <hf-user>/$(RUN)
COMPARE     ?=
SBATCH_ARGS ?=
MODULES     ?=
export MODELS_DIR MODULES

SUBMIT = mkdir -p logs && sbatch $(SBATCH_ARGS)

.PHONY: env data train push jobs
env:
	python3 -m venv $(if $(MODULES),--system-site-packages) .venv
	.venv/bin/pip install -q -r requirements.txt

data:
	$(SUBMIT) --job-name=hw4-data slurm/job.sbatch python finetune/make_data.py --teacher $(TEACHER) --n $(N) --out outputs/sft.jsonl

train:
	$(SUBMIT) --job-name=hw4-train slurm/job.sbatch python finetune/train.py --model $(MODEL) --data outputs/sft.jsonl \
		--out checkpoints/$(RUN) --repo $(HF_REPO) $(if $(COMPARE),--compare "$(COMPARE)")

push:
	.venv/bin/hf upload $(HF_REPO) checkpoints/$(RUN) . --repo-type model

jobs:
	squeue -u $$USER
