---
title: Homework 4 - Ukrainian School Math with Small LLMs
author: Taras Kopach
course: Artificial Intelligence · UCU
date: 2026-12-13
---

## Introduction

This homework focuses on finetuning small language models (under 4 billion parameters) to perform better on ukrainian school math problems.

### Data
`train.csv` has 1,526 labelled problems across 29 skills. It was split 70/30 with seed 42 into 1,069 train and 457 validation problems.


### Models
`google/gemma-3-4b-it` 

`INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0`

Teacher model:
`Institute/MamayLM-Gemma-3-12B-IT-v2.0`

### Finetuned model
[Model card](https://huggingface.co/rasthh/gemma-3-4b-it-uk-math)

## Methodology
### Baseline
This part had no training and used the available model capabilities along with some prompts. Per requirement, two models were compared: gemma3-4b and mamay-4b
### Finetuning
Chosen approach for this section was supervised finetuning using a teacher model with a larger parameter count. It takes the train split and writes 8 solutions per problem with the same prompt. Out of those 8, 2 correct and the shortest are kept and written into a JSONL file which is later fed into Gemma-3-4B. 

## Results

All numbers are accuracies on the same 457 validation problems, with the same answer parser.

| Model | Zero-shot | Few-shot | Tool (Python) | 
|---|---|---|---|
| Gemma-3-4B-IT (baseline) | 0.475 | 0.718 | 0.847| 
| MamayLM-Gemma-3-4B (baseline) | 0.405 | 0.731 |0.779 | 
| Gemma-3-4B-IT + LoRA SFT (fine-tuned) | - | - | **0.873** | 

The fine-tuned model was evaluated with the tool strategy only, since it performed the best on the baseline.

![Per-skill validation accuracy, baselines](images/per_skill_baseline.png)

*Per-skill validation accuracy of both baseline models for every strategy.*

![Per-skill validation accuracy, fine-tuned model](images/per_skill_finetuned.png)

*Per-skill validation accuracy of the fine-tuned model, tool strategy.*

## Run instructions
The current configuration uses Gemma as the main model. Make sure that you set up your env with the HF token and that you accepted the Gemma usage policy. 

> Note: finetuning run requires at least 49 GB of disk space available.

Setup of the env is required for any runs. Makefile is setup to make things easier. 

```
make env
```
UV sync will run, the HF_TOKEN in `.env` will be verified. Proceed if there are no errors in the ouput.
### Basic prompting methods
Baseline run that will perform using Gemma-3-4B and MamayLM-4B

```
make prompting
```
Results are written `outputs/prompting/submission.csv` from the best model and strategy.
### Finetune
This step consists of two runs, they both are called when running the finetune target
```
make finetune
```
Internally it consist of two targets - `make data` and `make train`.

Similarly to the baseline, results are saved to `outputs/prompting-ft/`.

## Conclusion

> After conducting the experiments it turned out that school math is not that big of a problem for models with a small amount of parameters. Finetuning requires lot's of resources also.
