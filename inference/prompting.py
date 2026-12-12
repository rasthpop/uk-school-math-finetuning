"""Task 1: prompting strategies (Gemma-3-4B vs MamayLM-4B) on the validation split, error analysis, test submission.

Script version of inference/prompting.ipynb. Everything it produces goes to --out (default outputs/prompting):

  results/{val,test}/<model>/<strategy>.jsonl   every reply, parsed answer, label (cached: reruns skip finished runs)
  accuracy.csv, answered.csv                    strategy x model: accuracy, share with a parsable answer
  per_skill_accuracy.csv / .png                 accuracy per skill for every model/strategy
  error_labels.csv, typical_errors.csv          error analysis
  reasoning_gain.csv                            best strategy minus zero_shot, per skill
  wrong_examples.csv                            a few wrong replies of each model's best run
  sc_agreement.csv                              self-consistency vote agreement vs accuracy
  submission.csv                                test predictions of the best model/strategy (or --submit)
  summary.json, run.log                         headline numbers and the full console output

The validation split, the CoT prompt and the answer parser come from finetune/utils.py, so the fine-tuned
model (finetune/train.py) is evaluated on exactly the same problems in exactly the same way.

  python inference/prompting.py                                  # all models x strategies, then test
  python inference/prompting.py --limit 60 --strategies cot zero_shot --skip-test   # quick check
  python inference/prompting.py --models ft=checkpoints/gemma-3-4b-it-uk-math --strategies cot
"""

import argparse
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import time
import zlib
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "finetune"))
from utils import (ROOT, auto_batch_size, cot_prompt, extract_answer, find_model, load_split,  # noqa: E402
                   parse_number, require_gpu)

import pandas as pd  # noqa: E402
import torch  # noqa: E402

DEFAULT_MODELS = ["gemma3-4b=gemma-3-4b-it", "mamay-4b=MamayLM-Gemma-3-4B-IT-v1.0"]
ALL_STRATEGIES = ["zero_shot", "few_shot", "cot", "plan_solve", "self_consistency", "tool"]
STRATEGIES = ["zero_shot", "few_shot", "tool"]  # run by default; any of ALL_STRATEGIES via --strategies

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS,
                help="name=source; source is a path, a Hub id, or a short name from finetune/utils.py HUB_IDS")
ap.add_argument("--strategies", nargs="+", default=STRATEGIES, choices=ALL_STRATEGIES)
ap.add_argument("--data-dir", default=str(ROOT / "data"))
ap.add_argument("--out", default=str(ROOT / "outputs" / "prompting"))
ap.add_argument("--limit", type=int, default=0, help="evaluate on this many validation problems (spread over skills)")
ap.add_argument("--sc-n", type=int, default=5, help="samples for self_consistency")
ap.add_argument("--few-shot-k", type=int, default=4)
ap.add_argument("--batch-size", type=int, default=0, help="sequences per generate() call per GPU, 0 = fit the GPU")
ap.add_argument("--max-new-tokens", type=int, default=768)
ap.add_argument("--dtype", default="auto", choices=["auto", "bfloat16", "float16", "float32"],
                help="auto = bfloat16 where supported (Gemma 3 can overflow in float16)")
ap.add_argument("--submit", default="best", help='"best" (best val accuracy) or "<model>/<strategy>"')
ap.add_argument("--submit-limit", type=int, default=0)
ap.add_argument("--skip-test", action="store_true", help="validation and analysis only, no submission")
args = ap.parse_args()
os.chdir(ROOT)  # relative paths are relative to the repo

MODELS = dict(m.split("=", 1) for m in args.models)
DATA_DIR, OUT = Path(args.data_dir), Path(args.out)
RESULTS = OUT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)


class Tee:
    """Console output goes to the terminal and to OUT/run.log."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            st.write(s)

    def flush(self):
        for st in self.streams:
            st.flush()

    def __getattr__(self, name):  # isatty, fileno, encoding, ... of the real stream
        return getattr(self.streams[0], name)


_log = open(OUT / "run.log", "a", encoding="utf-8")
sys.stdout = Tee(sys.__stdout__, _log)
sys.stderr = Tee(sys.__stderr__, _log)
print(f"\n===== {datetime.now():%Y-%m-%d %H:%M:%S}  {' '.join(sys.argv)}")
print(f"data: {DATA_DIR}  output: {OUT}  models: {MODELS}")
require_gpu()

# ---- data and the validation split (same as finetune/utils.py) ---------------------------------
train_rows, val_rows = load_split(DATA_DIR / "train.csv")
test_rows = pd.read_csv(DATA_DIR / "test.csv", dtype=str, keep_default_na=False).to_dict("records")
all_rows = train_rows + val_rows
print(f"train {len(train_rows)} / val {len(val_rows)} / test {len(test_rows)}; "
      f"{len({r['skill'] for r in all_rows})} skills")


# ---- answers: formatting (parsing is in finetune/utils.py) -------------------------------------
def format_answer(v, statement):
    if v is None:
        return ""
    if v.denominator == 1:
        return str(v.numerator)
    d = v.denominator
    for p in (2, 5):
        while d % p == 0:
            d //= p
    if d == 1 and re.search(r"\d[.,]\d", statement):
        places = 0
        while (v * 10**places).denominator != 1:
            places += 1
        digits = str(abs(int(v * 10**places))).rjust(places + 1, "0")
        return ("-" if v < 0 else "") + digits[:-places] + "." + digits[-places:]
    return f"{v.numerator}/{v.denominator}"


bad = [r for r in all_rows if format_answer(parse_number(r["answer"]), r["statement"]) != r["answer"]]
print(f"formatter reproduces {len(all_rows) - len(bad)}/{len(all_rows)} gold answers")
for t in ["Відповідь: **3,08** см.", "17 748", "Отже, x = 17.\n\nВідповідь: 17", "\\boxed{463/500}", "Відповідь: 5 1/2"]:
    print(f"  {t!r} -> {parse_number(extract_answer(t))}")

# ---- prompting strategies -----------------------------------------------------------------------
FORMAT_RULE = ("Відповідь — одне число без одиниць виміру: десятковий дріб пиши з комою (наприклад, 3,08), "
               "звичайний дріб — як a/b: 5/6.")
FINAL_LINE = "У кінці напиши окремий рядок 'Відповідь: <число>'. " + FORMAT_RULE


def zero_shot_prompt(s):
    return f"Розв'яжи задачу з математики. {FORMAT_RULE} Напиши лише відповідь, без пояснень.\n\nЗадача: {s}"


def plan_solve_prompt(s):
    return ("Розв'яжи задачу з математики.\n"
            "1. Коротко запиши, що відомо і що треба знайти.\n"
            "2. Склади план: які дії і в якому порядку виконати (зверни увагу на одиниці виміру й порядок дій).\n"
            "3. Виконай план крок за кроком, ретельно перевіряючи кожне обчислення.\n"
            "4. Перевір, чи відповідь має сенс.\n"
            f"{FINAL_LINE}\n\nЗадача: {s}")


def tool_prompt(s):
    return ("Напиши програму мовою Python, яка розв'язує задачу з математики. Обчислюй точно: цілі числа, "
            "fractions.Fraction для звичайних дробів, decimal.Decimal для десяткових (не float). Збережи остаточну "
            "відповідь (одне число) у змінній answer. Відповідай лише кодом у блоці ```python ... ```.\n\n"
            f"Задача: {s}")


def few_shot_messages(row, pool, k=args.few_shot_k):
    same = [r for r in pool if r["skill"] == row["skill"] and r["id"] != row["id"]]
    shots = random.Random(zlib.crc32(row["id"].encode())).sample(same, min(k, len(same)))
    msgs = []
    for ex in shots:
        gold = format_answer(parse_number(ex["answer"]), ex["statement"]).replace(".", ",")
        msgs += [{"role": "user", "content": zero_shot_prompt(ex["statement"])}, {"role": "assistant", "content": gold}]
    return msgs + [{"role": "user", "content": zero_shot_prompt(row["statement"])}]


def user(text):
    return [{"role": "user", "content": text}]


M = args.max_new_tokens
# name -> (build messages, samples, temperature, max new tokens, kind)
STRATEGY_SPECS = {
    "zero_shot":        (lambda r, pool: user(zero_shot_prompt(r["statement"])), 1, 0.0, 32, "text"),
    "few_shot":         (few_shot_messages, 1, 0.0, 32, "text"),
    "cot":              (lambda r, pool: user(cot_prompt(r["statement"])), 1, 0.0, M, "text"),
    "plan_solve":       (lambda r, pool: user(plan_solve_prompt(r["statement"])), 1, 0.0, M + 256, "text"),
    "self_consistency": (lambda r, pool: user(cot_prompt(r["statement"])), args.sc_n, 0.7, M, "text"),
    "tool":             (lambda r, pool: user(tool_prompt(r["statement"])), 1, 0.0, M, "code"),
}

# ---- tool use: running the model's Python in a sandboxed subprocess ----------------------------
RUNNER = r'''
import io, json, resource, sys, contextlib
resource.setrlimit(resource.RLIMIT_AS, (2 << 30, 2 << 30)); resource.setrlimit(resource.RLIMIT_CPU, (5, 5))
from fractions import Fraction
from decimal import Decimal
def as_text(a):
    if isinstance(a, Fraction): return f"{a.numerator}/{a.denominator}" if a.denominator != 1 else str(a.numerator)
    if isinstance(a, Decimal): return format(a.normalize(), "f")
    if isinstance(a, float): return format(round(a, 9), "f").rstrip("0").rstrip(".") if a == a else None
    if isinstance(a, (list, tuple)) and a: return as_text(a[-1])
    return None if a is None or isinstance(a, bool) else str(a)
ns, buf, err = {"__name__": "__main__"}, io.StringIO(), None
try:
    with contextlib.redirect_stdout(buf): exec(compile(sys.stdin.read(), "<model>", "exec"), ns)
except BaseException as e: err = f"{type(e).__name__}: {e}"[:200]
ans = as_text(ns.get("answer"))
if ans is None:
    lines = [l for l in buf.getvalue().splitlines() if l.strip()]
    ans = lines[-1].strip() if lines else None
print(json.dumps({"answer": ans, "error": err}))
'''


def run_code(reply, timeout=10):
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", reply or "", re.DOTALL)
    code = "\n".join(blocks) if blocks else (reply or "").replace("```", "")
    with tempfile.TemporaryDirectory() as tmp:
        try:
            p = subprocess.run([sys.executable, "-I", "-c", RUNNER], input=code, capture_output=True, text=True,
                               timeout=timeout, cwd=tmp, env={"PATH": os.environ.get("PATH", "")})
            out = json.loads(p.stdout.strip().splitlines()[-1])
            return out["answer"], out["error"]
        except subprocess.TimeoutExpired:
            return None, "timeout"
        except Exception:
            return None, "crashed"


print("tool sandbox check:", run_code("```python\nfrom fractions import Fraction\nanswer = Fraction(926, 1000)\n```"))


# ---- models and batched generation (one model copy per GPU) ------------------------------------
def pick_dtype():
    if args.dtype != "auto":
        return getattr(torch, args.dtype)
    if not torch.cuda.is_available():
        return torch.float32
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


class Generator:
    def __init__(self, source):
        from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

        self.path = find_model(source)
        dtype = pick_dtype()
        print(f"loading {self.path} ({dtype})")
        self.tok = AutoTokenizer.from_pretrained(self.path)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        config = AutoConfig.from_pretrained(self.path)
        cls = AutoModelForImageTextToText if getattr(config, "vision_config", None) is not None else AutoModelForCausalLM
        n_gpu = max(1, torch.cuda.device_count())
        self.models = [cls.from_pretrained(self.path, dtype=dtype,
                                           device_map={"": i} if torch.cuda.is_available() else "cpu").eval()
                       for i in range(n_gpu)]
        eot = self.tok.convert_tokens_to_ids("<end_of_turn>")
        self.stop = [self.tok.eos_token_id] + ([eot] if isinstance(eot, int) and eot != self.tok.unk_token_id else [])

    def _run(self, model, ids, n, temperature, max_new_tokens):
        out = []
        batch = args.batch_size or auto_batch_size(model, max(map(len, ids)) + max_new_tokens)
        bs = max(1, batch // n)
        print(f"    [{model.device}] batch of {bs * n} sequences")
        pad = self.tok.pad_token_id
        for b in range(0, len(ids), bs):
            chunk = ids[b:b + bs]
            width = max(map(len, chunk))
            input_ids = torch.tensor([[pad] * (width - len(x)) + x for x in chunk], device=model.device)
            attn = torch.tensor([[0] * (width - len(x)) + [1] * len(x) for x in chunk], device=model.device)
            with torch.inference_mode():
                gen = model.generate(input_ids=input_ids, attention_mask=attn, max_new_tokens=max_new_tokens,
                                     do_sample=temperature > 0, temperature=temperature or None,
                                     top_p=0.95 if temperature > 0 else None, top_k=None,
                                     num_return_sequences=n, eos_token_id=self.stop, pad_token_id=pad)
            texts = self.tok.batch_decode(gen[:, width:], skip_special_tokens=True)
            out += [[t.strip() for t in texts[i * n:(i + 1) * n]] for i in range(len(chunk))]
            print(f"    [{model.device}] {min(b + bs, len(ids))}/{len(ids)}", flush=True)
        return out

    def generate(self, conversations, n=1, temperature=0.0, max_new_tokens=512):
        texts = [self.tok.apply_chat_template(c, add_generation_prompt=True, tokenize=False) for c in conversations]
        ids = [self.tok(t, add_special_tokens=False)["input_ids"] for t in texts]   # template already has <bos>
        order = sorted(range(len(ids)), key=lambda i: -len(ids[i]))            # similar lengths per batch
        shards = [order[g::len(self.models)] for g in range(len(self.models))]  # round-robin over GPUs
        with ThreadPoolExecutor(len(self.models)) as ex:
            parts = list(ex.map(lambda gm: self._run(gm[1], [ids[i] for i in gm[0]], n, temperature, max_new_tokens),
                                zip(shards, self.models)))
        result = [None] * len(ids)
        for shard, part in zip(shards, parts):
            for i, r in zip(shard, part):
                result[i] = r
        return result

    def close(self):
        del self.models
        torch.cuda.empty_cache()


# ---- evaluation ---------------------------------------------------------------------------------
def classify(pred, row, code_error=None):
    # correct | no_answer | code_error | typical:<id> | decimal_shift | off_by_one | close | other
    gold = parse_number(row["answer"])
    if pred is None:
        return "code_error" if code_error else "no_answer"
    if pred == gold:
        return "correct"
    for te in json.loads(row.get("typical_errors") or "[]"):
        if parse_number(te.get("value")) == pred:
            return "typical:" + te.get("id", "?")
    if gold and pred and any(pred / gold in (Fraction(10) ** k, Fraction(1, 10 ** k)) for k in range(1, 7)):
        return "decimal_shift"
    if abs(pred - gold) == 1:
        return "off_by_one"
    if gold and abs(pred - gold) / abs(gold) <= Fraction(1, 20):
        return "close"
    return "other"


def run_strategy(gen, strategy, rows, pool):
    build, n, temperature, max_new, kind = STRATEGY_SPECS[strategy]
    t = time.time()
    replies = gen.generate([build(r, pool) for r in rows], n=n, temperature=temperature, max_new_tokens=max_new)
    records = []
    for row, reps in zip(rows, replies):
        if kind == "code":
            runs = [run_code(x) for x in reps]
            answers, errors = [a for a, _ in runs], [e for _, e in runs]
        else:
            answers, errors = [extract_answer(x) for x in reps], []
        values = [parse_number(a) for a in answers]
        valid = [v for v in values if v is not None]
        value = Counter(valid).most_common(1)[0][0] if valid else None       # majority vote (n > 1)
        rec = {"id": row["id"], "skill": row["skill"], "statement": row["statement"], "reply": reps[0],
               "candidates": answers, "agreement": valid.count(value) / len(values) if valid else 0.0,
               "prediction": format_answer(value, row["statement"])}
        if "answer" in row:
            rec["gold"] = row["answer"]
            rec["label"] = classify(value, row, next((e for e in errors if e), None))
            rec["correct"] = rec["label"] == "correct"
        records.append(rec)
    print(f"  {strategy}: {len(rows)} problems, {time.time() - t:.0f}s")
    return records


def load_cached(path, rows):
    """A finished run, if it was made on exactly these problems."""
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        records = [json.loads(line) for line in f]
    return pd.DataFrame(records) if [r["id"] for r in records] == [r["id"] for r in rows] else None


def evaluate(model_name, strategies, rows, pool, split="val"):
    paths = {s: RESULTS / split / model_name / f"{s}.jsonl" for s in strategies}
    out = {s: load_cached(paths[s], rows) for s in strategies}
    todo = [s for s in strategies if out[s] is None]
    if todo:
        gen = Generator(MODELS[model_name])
        for s in todo:
            records = run_strategy(gen, s, rows, pool)
            paths[s].parent.mkdir(parents=True, exist_ok=True)
            with open(paths[s], "w", encoding="utf-8") as f:
                f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
            out[s] = pd.DataFrame(records)
        gen.close()
    return out


def show(title, df, path=None, **to_string):
    print(f"\n{title}\n{df.to_string(**to_string)}")
    if path is not None:
        df.to_csv(OUT / path)


eval_rows = val_rows[::max(1, len(val_rows) // args.limit)][:args.limit] if args.limit else val_rows
val_results = {}
for name in MODELS:
    print(f"\n{name} on validation")
    val_results[name] = evaluate(name, args.strategies, eval_rows, train_rows)

# ---- accuracy: model x strategy and per skill ---------------------------------------------------
acc = pd.DataFrame({m: {s: df.correct.mean() for s, df in res.items()} for m, res in val_results.items()})
answered = pd.DataFrame({m: {s: (df.prediction.fillna("") != "").mean() for s, df in res.items()}
                         for m, res in val_results.items()})
show(f"validation accuracy ({len(eval_rows)} problems)", acc, "accuracy.csv", float_format="{:.3f}".format)
best_strategy, best_model = acc.stack().idxmax()
best_acc = float(acc.loc[best_strategy, best_model])
print(f"best: {best_model} / {best_strategy} = {best_acc:.3f}")
show("share of problems with a parsable answer", answered, "answered.csv", float_format="{:.3f}".format)

per_skill = pd.DataFrame({f"{m}/{s}": df.groupby("skill").correct.mean()
                          for m, res in val_results.items() for s, df in res.items()})
per_skill.insert(0, "n", pd.Series(Counter(r["skill"] for r in eval_rows)))
show("accuracy per skill", per_skill, "per_skill_accuracy.csv", float_format="{:.2f}".format)

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(1.1 + 0.55 * (per_skill.shape[1] - 1), 0.3 * len(per_skill) + 1.5))
    im = ax.imshow(per_skill.iloc[:, 1:].values, vmin=0, vmax=1, cmap="RdYlGn", aspect="auto")
    ax.set_yticks(range(len(per_skill)), per_skill.index, fontsize=8)
    ax.set_xticks(range(per_skill.shape[1] - 1), per_skill.columns[1:], rotation=60, ha="right", fontsize=8)
    fig.colorbar(im, ax=ax, label="accuracy")
    ax.set_title("Validation accuracy per skill")
    fig.tight_layout()
    fig.savefig(OUT / "per_skill_accuracy.png", dpi=150)
    plt.close(fig)
except ImportError:
    print("matplotlib not installed: skipping per_skill_accuracy.png")

# ---- error analysis -----------------------------------------------------------------------------
# typical:<id> = equals a typical error listed for the problem in train.csv (a known misconception);
# decimal_shift = off by a power of 10; off_by_one; close = within 5%; no_answer = no number found;
# code_error = the tool program failed; other = anything else.
labels = pd.DataFrame({f"{m}/{s}": df.label.str.split(":").str[0].value_counts()
                       for m, res in val_results.items() for s, df in res.items()}).fillna(0).astype(int).T
show("error labels", labels, "error_labels.csv")

best_of = {m: max(res, key=lambda k: res[k].correct.mean()) for m, res in val_results.items()}
rows = []
for m, res in val_results.items():
    s = best_of[m]
    wrong = res[s][res[s].label.str.startswith("typical:")]
    for (skill, lab), c in wrong.groupby(["skill", "label"]).size().items():
        rows.append({"model": f"{m}/{s}", "skill": skill, "typical_error": lab.split(":", 1)[1], "count": c})
typical = pd.DataFrame(rows, columns=["model", "skill", "typical_error", "count"]).sort_values("count", ascending=False)
typical.to_csv(OUT / "typical_errors.csv", index=False)
print("\nmost frequent typical errors (best strategy of each model)\n" + typical.head(20).to_string(index=False))

gain = {}
for m, res in val_results.items():
    s = best_of[m]
    if "zero_shot" in res and s != "zero_shot":
        gain[f"{m}: {s} - zero_shot"] = (res[s].groupby("skill").correct.mean()
                                         - res["zero_shot"].groupby("skill").correct.mean())
if gain:
    gain = pd.DataFrame(gain).sort_values(list(gain)[0])
    show("where reasoning helps: best strategy minus zero_shot, per skill", gain, "reasoning_gain.csv",
         float_format="{:+.2f}".format)

examples = []
for m, res in val_results.items():
    s = best_of[m]
    wrong = res[s][~res[s].correct.astype(bool)]
    print(f"\n=== {m} / {s}: {len(wrong)} wrong")
    ex = wrong.groupby(wrong.label.str.split(":").str[0]).head(2)
    ex = ex.assign(model=m, strategy=s)[["model", "strategy", "skill", "statement", "gold", "prediction", "label", "reply"]]
    examples.append(ex)
    for r in ex.itertuples():
        print(f"--- [{r.label}] {r.skill}: {r.statement}\n    gold {r.gold!r}, predicted {r.prediction!r}\n"
              f"    reply: {r.reply[:400]!r}")
if examples:
    pd.concat(examples).to_csv(OUT / "wrong_examples.csv", index=False)

sc = []
for m, res in val_results.items():
    if "self_consistency" in res:
        df = res["self_consistency"]
        t = df.groupby(pd.cut(df.agreement, [0, 0.5, 0.8, 1.0], include_lowest=True), observed=True).correct
        sc.append(t.agg(["size", "mean"]).rename(columns={"size": "n", "mean": "accuracy"}).assign(model=m))
if sc:
    sc = pd.concat(sc).reset_index().rename(columns={"agreement": "vote_agreement"})
    sc["vote_agreement"] = sc["vote_agreement"].astype(str)
    sc.to_csv(OUT / "sc_agreement.csv", index=False)
    print("\nself-consistency: vote agreement as a confidence signal\n" + sc.to_string(index=False))

summary = {"n_val": len(eval_rows), "best_model": best_model, "best_strategy": best_strategy, "best_accuracy": best_acc,
           "accuracy": {m: {s: float(v) for s, v in col.items()} for m, col in acc.items()},
           "compare_for_train": f"{best_model} / {best_strategy}={best_acc:.3f}",
           "models": MODELS, "args": vars(args)}

# ---- test predictions -> submission.csv ---------------------------------------------------------
if not args.skip_test:
    model_name, strategy = (best_model, best_strategy) if args.submit == "best" else args.submit.split("/", 1)
    print(f"\npredicting test with {model_name} / {strategy}")
    rows = test_rows[:args.submit_limit] if args.submit_limit else test_rows
    pred = evaluate(model_name, [strategy], rows, all_rows, split="test")[strategy]
    submission = pd.DataFrame({"id": pred.id.astype(str), "answer": pred.prediction.fillna("").replace("", "0")})
    submission.to_csv(OUT / "submission.csv", index=False)
    missing = int((pred.prediction.fillna("") == "").sum())
    print(f"wrote {OUT / 'submission.csv'}: {len(submission)} rows, {missing} without a parsable answer (written as 0)")
    summary["submission"] = {"model": model_name, "strategy": strategy, "rows": len(submission), "no_answer": missing}

(OUT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
print(f"\nCOMPARE for make train: \"{summary['compare_for_train']}\"")
print(f"all outputs in {OUT}")
