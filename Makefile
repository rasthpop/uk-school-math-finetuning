# Run on a rented GPU box (Vast.ai). Run these inside tmux (Vast's SSH opens one) so a dropped connection
# does not stop a job. Console output is also saved to logs/<target>.log.
#
#   echo 'HF_TOKEN=hf_...' > .env     # once; the token's account must have accepted the Gemma license
#   make env                          # once: uv sync (from uv.lock), check the token, Gemma access and GPU
#   make prompting                    # Task 1 -> outputs/prompting/
#   make finetune                     # Task 2: teacher data (make data), then LoRA training (make train)
#   make push HF_REPO=<hf-user>/gemma-3-4b-it-uk-math
#
# MODEL / TEACHER: a short name from finetune/utils.py HUB_IDS, a Hub id or a local path.
# Without make: uv run --env-file .env python inference/prompting.py --help

MODEL       ?= gemma-3-4b-it
TEACHER     ?= MamayLM-Gemma-3-12B-IT-v2.0
N           ?= 8
RUN         ?= $(MODEL)-uk-math
HF_REPO     ?= <hf-user>/$(RUN)
COMPARE     ?=
PROMPT_ARGS ?=
TRAIN_ARGS  ?=
PY          ?= uv run python

-include .env
export HF_TOKEN
export PYTHONUNBUFFERED = 1
SHELL := /bin/bash
.SHELLFLAGS := -o pipefail -c
LOG = mkdir -p logs &&

.PHONY: env data train finetune prompting push

env:
	@command -v uv >/dev/null || { curl -LsSf https://astral.sh/uv/install.sh | sh; }
	@command -v uv >/dev/null || { echo "uv was installed to ~/.local/bin: run  export PATH=\$$HOME/.local/bin:\$$PATH  and make env again"; exit 1; }
	uv sync --frozen
	@test -n "$$HF_TOKEN" || { echo "HF_TOKEN is not set: put HF_TOKEN=hf_... in .env"; exit 1; }
	@$(PY) -c 'from huggingface_hub import hf_hub_download, whoami; print("HF user:", whoami()["name"]); \
		hf_hub_download("google/gemma-3-4b-it", "config.json"); print("Gemma access: ok")'
	@$(PY) -c 'import torch; print("torch", torch.__version__, "| GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NONE")'

data:
	$(LOG) $(PY) finetune/make_data.py --teacher $(TEACHER) --n $(N) --out outputs/sft.jsonl 2>&1 | tee logs/data.log

train:
	@test -s outputs/sft.jsonl || { echo "outputs/sft.jsonl is missing: run make data first"; exit 1; }
	$(LOG) $(PY) finetune/train.py --model $(MODEL) --data outputs/sft.jsonl --out checkpoints/$(RUN) \
		--repo '$(HF_REPO)' $(if $(COMPARE),--compare "$(COMPARE)") --teacher $(TEACHER) --teacher-n $(N) $(TRAIN_ARGS) 2>&1 | tee logs/train.log

finetune: data train

prompting:
	$(LOG) $(PY) inference/prompting.py $(PROMPT_ARGS) 2>&1 | tee logs/prompting.log

push:
	uv run hf upload '$(HF_REPO)' checkpoints/$(RUN) . --repo-type model
