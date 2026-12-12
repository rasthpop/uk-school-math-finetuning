"""LoRA SFT on the verified solutions, then: merge, evaluate on the validation split, write the model card.

  python finetune/train.py --model gemma-3-4b-it --data outputs/sft.jsonl --out checkpoints/gemma3-4b-uk-math \
      --repo <hf-user>/gemma3-4b-uk-math --compare "mamay-4b / self_consistency=0.71"

Result: <out>/ is a full model folder (merged weights, tokenizer, README.md model card, val_results.json),
ready for `hf upload <repo> <out>`. Evaluation = greedy `cot` on the same validation split as the
prompting notebook; --compare adds the best prompting result from the notebook to the card.
"""

import argparse
import gc
import json
import math
import os
import shutil
from collections import defaultdict
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import Trainer, TrainingArguments

from utils import (HUB_IDS, ROOT, by_memory, cot_prompt, find_model, generate, is_correct, load_model, load_split,
                   require_gpu)

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True, help="a path, a Hub id, or a short name from utils.HUB_IDS")
ap.add_argument("--base-hub-id", default="google/gemma-3-4b-it", help="for the model card")
ap.add_argument("--data", default="outputs/sft.jsonl")
ap.add_argument("--out", required=True)
ap.add_argument("--repo", default="<hf-user>/<model-name>", help="for the model card")
ap.add_argument("--compare", action="append", default=[], help='"label=accuracy" rows for the card')
# How the data was made (finetune/make_data.py settings), for the model card:
ap.add_argument("--teacher", default="MamayLM-Gemma-3-12B-IT-v2.0", help="teacher that wrote --data")
ap.add_argument("--teacher-n", type=int, default=8, help="solutions sampled per problem")
ap.add_argument("--teacher-temperature", type=float, default=0.8)
ap.add_argument("--per-problem", type=int, default=2, help="correct solutions kept per problem")
ap.add_argument("--epochs", type=float, default=2)
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--lora-r", type=int, default=16)
ap.add_argument("--batch-size", type=int, default=0, help="per step; 0 = by GPU memory (8 on 80 GB ... 1 on 16 GB)")
ap.add_argument("--grad-accum", type=int, default=0, help="0 = keep the effective batch at 16")
ap.add_argument("--max-len", type=int, default=1024)
args = ap.parse_args()
os.chdir(ROOT)
require_gpu()
# The 262k-token vocabulary makes the logits the largest activation: fit the batch to the card.
args.batch_size = args.batch_size or by_memory([(70, 8), (40, 4), (20, 2)], 1)
args.grad_accum = args.grad_accum or max(1, 16 // args.batch_size)
out = Path(args.out)
base_path = find_model(args.model)

# ---- data: chat-formatted prompt + solution, loss only on the solution -------------------------
model, tok = load_model(base_path, training=True)
examples = []
for line in open(args.data, encoding="utf-8"):
    ex = json.loads(line)
    msgs = [{"role": "user", "content": ex["prompt"]}]
    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    full = tok.apply_chat_template(msgs + [{"role": "assistant", "content": ex["completion"]}], tokenize=False)
    p = tok(prompt, add_special_tokens=False)["input_ids"]
    c = tok(full[len(prompt):], add_special_tokens=False)["input_ids"]
    examples.append({"ids": (p + c)[:args.max_len], "start": len(p)})
print(f"{len(examples)} training examples")
token_types = getattr(model.config, "vision_config", None) is not None  # Gemma 3 4B wants token_type_ids


def collate(batch):
    width = max(len(b["ids"]) for b in batch)
    ids = torch.full((len(batch), width), tok.pad_token_id)
    labels = torch.full((len(batch), width), -100)
    attn = torch.zeros((len(batch), width), dtype=torch.long)
    for i, b in enumerate(batch):
        n = len(b["ids"])
        ids[i, :n] = torch.tensor(b["ids"])
        attn[i, :n] = 1
        labels[i, b["start"]:n] = ids[i, b["start"]:n]
    res = {"input_ids": ids, "attention_mask": attn, "labels": labels}
    if token_types:
        res["token_type_ids"] = torch.zeros_like(ids)
    return res


# ---- LoRA on the language model's attention + MLP projections (not the vision tower) ----------
targets = [n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)
           and n.endswith(("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"))
           and "vision" not in n]
model = get_peft_model(model, LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.05,
                                         target_modules=targets, task_type="CAUSAL_LM"))
model.print_trainable_parameters()
lora_init = {k: v.detach().clone() for k, v in model.state_dict().items() if "lora_" in k}


def make_trainer():
    steps = math.ceil(len(examples) / (args.batch_size * args.grad_accum) * args.epochs)
    return Trainer(
        model=model,
        train_dataset=examples,
        data_collator=collate,
        args=TrainingArguments(
            output_dir=str(out / "trainer"), num_train_epochs=args.epochs, learning_rate=args.lr,
            per_device_train_batch_size=args.batch_size, gradient_accumulation_steps=args.grad_accum,
            warmup_steps=max(1, steps // 20), lr_scheduler_type="cosine", logging_steps=10,
            bf16=torch.cuda.is_available(), use_cpu=not torch.cuda.is_available(),
            gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
            save_strategy="no", remove_unused_columns=False, report_to="none",
        ),
    )


def free_gpu():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# Out of GPU memory: halve the batch, double the accumulation (same effective batch), start over.
while True:
    print(f"training: batch {args.batch_size} x grad accum {args.grad_accum}")
    trainer = make_trainer()
    try:
        train_loss = trainer.train().training_loss
        break
    except torch.cuda.OutOfMemoryError:
        if args.batch_size == 1:
            raise SystemExit("out of GPU memory even with batch 1: lower --max-len, or check nvidia-smi for "
                             "another process using the GPU")
        args.batch_size //= 2
        args.grad_accum *= 2
        print(f"out of GPU memory: retrying with batch {args.batch_size} x grad accum {args.grad_accum}")
        del trainer
        free_gpu()
        model.load_state_dict(lora_init, strict=False)  # back to the initial LoRA weights
del trainer  # optimizer state; generation below sizes its batches by the free memory
free_gpu()

# ---- merge and save a full model ----------------------------------------------------------------
model.save_pretrained(out / "adapter")  # small; kept so a failure below does not lose the training run
model = model.merge_and_unload().eval()
model.gradient_checkpointing_disable()
model.save_pretrained(out)
tok.save_pretrained(out)
extra = ["preprocessor_config.json", "processor_config.json", "chat_template.jinja", "chat_template.json"]
src = Path(base_path)
if not src.is_dir():  # a Hub id: the files of its cached snapshot
    from huggingface_hub import snapshot_download
    src = Path(snapshot_download(base_path, allow_patterns=extra))
for f in extra:
    if (src / f).exists() and not (out / f).exists():
        shutil.copy2(src / f, out / f)
shutil.rmtree(out / "trainer", ignore_errors=True)
shutil.rmtree(out / "adapter", ignore_errors=True)  # the merged model is saved

# ---- evaluate on the validation split (greedy cot, like the notebook) ---------------------------
_, val = load_split()
replies = generate(model, tok, [cot_prompt(r["statement"]) for r in val])
per_skill = defaultdict(list)
for r, rep in zip(val, replies):
    per_skill[r["skill"]].append(is_correct(rep[0], r["answer"]))
accuracy = sum(map(sum, per_skill.values())) / len(val)
results = {"accuracy": accuracy, "n": len(val), "train_loss": train_loss,
           "per_skill": {s: sum(v) / len(v) for s, v in sorted(per_skill.items())}}
(out / "val_results.json").write_text(json.dumps(results, indent=2))
print(f"validation accuracy (cot, greedy): {accuracy:.3f}")

# ---- model card ----------------------------------------------------------------------------------
rows = [f"| **this model** | cot (greedy) | **{accuracy:.3f}** |"]
for c in args.compare:
    label, acc = c.rsplit("=", 1)
    rows.append(f"| {label.strip()} | prompting | {float(acc):.3f} |")
skills = "\n".join(f"| {s} | {a:.3f} |" for s, a in results["per_skill"].items())
n_examples = len(examples)
n_problems = len({json.loads(line)["id"] for line in open(args.data, encoding="utf-8")})
n_train = len(load_split()[0])
teacher = HUB_IDS.get(args.teacher, args.teacher)
(out / "README.md").write_text(f"""---
base_model: {args.base_hub_id}
library_name: transformers
license: gemma
language: [uk]
tags: [math, ukrainian, lora, sft]
---

# {args.repo.split('/')[-1]}

`{args.base_hub_id}` fine-tuned with LoRA to solve Ukrainian school math problems step by step
(UCU AI 2026, HW4, Kaggle "Ukrainian School Math with Small LLMs").

## Training
- **Method:** LoRA SFT (r={args.lora_r}, alpha={2 * args.lora_r}, dropout 0.05, attention + MLP projections of the
  language model), {args.epochs} epochs, lr {args.lr}, effective batch {args.batch_size * args.grad_accum}, bf16;
  the adapter is merged into this checkpoint.
- Final training loss: {train_loss:.4f}.

## Training data (synthetic, verified)
{n_examples} step-by-step solutions to {n_problems} of the {n_train} problems in the train part of the competition's
`train.csv` (70% of each skill, seed 42; the validation problems were never used to make data).
- **Teacher:** [`{teacher}`](https://huggingface.co/{teacher}) sampled {args.teacher_n} solutions per problem
  (temperature {args.teacher_temperature}, top-p 0.95) with the step-by-step prompt shown under Usage.
- **Filter:** a solution was kept only if it ends with a `Відповідь:` line and **its answer equals the gold answer**;
  up to {args.per_problem} distinct correct solutions per problem, shortest first. Problems the teacher never solved are absent.
- **Format:** chat format of the base model, user = prompt, assistant = solution; loss only on the solution tokens.

## Evaluation
Accuracy on the held-out validation split (30% of `train.csv` from each skill, {len(val)} problems, never used for training).
An answer is correct if its value equals the gold value.

| model | prompting | accuracy |
|---|---|---|
{chr(10).join(rows)}

| skill | accuracy |
|---|---|
{skills}

## Usage
```python
from transformers import AutoModelForImageTextToText, AutoTokenizer
import torch
tok = AutoTokenizer.from_pretrained("{args.repo}")
model = AutoModelForImageTextToText.from_pretrained("{args.repo}", dtype=torch.bfloat16, device_map="auto")
prompt = {cot_prompt("Обчисли: 26,38 - 23,3")!r}
ids = tok.apply_chat_template([{{"role": "user", "content": prompt}}], add_generation_prompt=True, return_tensors="pt", return_dict=True).to(model.device)
print(tok.decode(model.generate(**ids, max_new_tokens=512)[0, ids["input_ids"].shape[1]:], skip_special_tokens=True))
```
The model ends with `Відповідь: <число>`. Use the prompt above, which is the one it was trained with.

## Limitations
Trained only on the competition's 29 problem templates. Training solutions were checked only by their final answer,
so some reasoning may be flawed. Use is subject to the Gemma Terms of Use.
""", encoding="utf-8")
print(f"saved model + model card to {out}")
