"""Teacher solutions checked against the answer -> SFT data.

The teacher samples N step-by-step solutions for each problem in the train part of the split
(validation problems are never used). A solution is kept only if it ends with a "Відповідь:" line
and its answer equals the gold answer; up to 2 different ones per problem.

  python finetune/make_data.py --teacher MamayLM-Gemma-3-12B-IT-v2.0 --n 8 --out outputs/sft.jsonl
"""

import argparse
import json
import os
import re
from collections import Counter
from pathlib import Path

from utils import ROOT, cot_prompt, find_model, generate, is_correct, load_model, load_split, require_gpu

ap = argparse.ArgumentParser()
ap.add_argument("--teacher", required=True, help="a path, a Hub id, or a short name from utils.HUB_IDS")
ap.add_argument("--n", type=int, default=8, help="samples per problem")
ap.add_argument("--temperature", type=float, default=0.8)
ap.add_argument("--per-problem", type=int, default=2)
ap.add_argument("--batch-size", type=int, default=0, help="sequences per generate() call, 0 = fit the GPU")
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--out", default="outputs/sft.jsonl")
args = ap.parse_args()
os.chdir(ROOT)
require_gpu()

train, _ = load_split()
if args.limit:
    train = train[:args.limit]
model, tok = load_model(find_model(args.teacher))
replies = generate(model, tok, [cot_prompt(r["statement"]) for r in train], n=args.n,
                   temperature=args.temperature, batch_size=args.batch_size)

Path(args.out).parent.mkdir(parents=True, exist_ok=True)
kept, solved = 0, Counter()
with open(args.out, "w", encoding="utf-8") as f:
    for row, reps in zip(train, replies):
        good = sorted({r for r in reps if re.search(r"Відповідь\s*:", r) and is_correct(r, row["answer"])}, key=len)
        for sol in good[:args.per_problem]:
            f.write(json.dumps({"id": row["id"], "skill": row["skill"], "prompt": cot_prompt(row["statement"]),
                                "completion": sol}, ensure_ascii=False) + "\n")
            kept += 1
        solved[row["skill"]] += bool(good)

total = Counter(r["skill"] for r in train)
print(f"{kept} examples; {sum(solved.values())}/{len(train)} problems have a correct solution")
for skill in sorted(total, key=lambda s: solved[s] / total[s]):
    print(f"  {skill:<14}{solved[skill]:>4}/{total[skill]}")
