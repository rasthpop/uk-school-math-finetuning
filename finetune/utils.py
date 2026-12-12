"""Shared helpers. The split, the prompt and the answer parsing match inference/prompting.ipynb,
so the fine-tuned model is evaluated exactly like the prompting strategies."""

import csv
import os
import random
import re
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

import torch

VAL_FRAC, SEED = 0.3, 42
ROOT = Path(__file__).resolve().parent.parent  # the repo; scripts chdir here, so relative paths are repo-relative


def load_split(path=ROOT / "data" / "train.csv"):
    """(train, val) rows: per skill, sorted by id, shuffled with a fixed seed, first 30% -> val."""
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    rng = random.Random(SEED)
    by_skill = defaultdict(list)
    for r in rows:
        by_skill[r["skill"]].append(r)
    train, val = [], []
    for skill in sorted(by_skill):
        group = sorted(by_skill[skill], key=lambda r: r["id"])
        rng.shuffle(group)
        k = max(1, round(len(group) * VAL_FRAC))
        val += group[:k]
        train += group[k:]
    return train, val


def cot_prompt(statement):
    return (
        "Розв'яжи задачу з математики крок за кроком. Записуй кожну дію та перевіряй обчислення. "
        "У кінці напиши окремий рядок «Відповідь: <число>». Відповідь — одне число без одиниць виміру: "
        "десятковий дріб пиши з комою (наприклад, 3,08), звичайний дріб — як a/b (наприклад, 5/6)."
        f"\n\nЗадача: {statement}"
    )


_SP = r"[ \u00a0\u202f]"
_INT = rf"\d{{1,3}}(?:{_SP}\d{{3}})+(?!\d)|\d+"
NUMBER_RE = re.compile(rf"(?<![\w.,])[-−–]?(?:\d+{_SP}+\d+\s*/\s*\d+|(?:{_INT})(?:[.,]\d+)?(?:\s*/\s*\d+(?:[.,]\d+)?)?)")
MARKER_RE = re.compile(r"(?:відповідь|answer)\s*[:：\-–—]?", re.IGNORECASE)


def parse_number(text):
    if text is None:
        return None
    s = str(text).strip().strip("*$`'\" ").rstrip(".;").replace("−", "-").replace("–", "-")
    m = re.fullmatch(rf"(-?)(\d+){_SP}+(\d+)\s*/\s*(\d+)", s)  # mixed number 5 1/2
    if m:
        if not int(m.group(4)):
            return None
        v = int(m.group(2)) + Fraction(int(m.group(3)), int(m.group(4)))
        return -v if m.group(1) else v
    s = re.sub(rf"(?<=\d){_SP}(?=\d{{3}}(?!\d))", "", s).replace(",", ".")
    m = re.fullmatch(r"(-?\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)", s)
    if m:
        return Fraction(m.group(1)) / Fraction(m.group(2)) if Fraction(m.group(2)) else None
    return Fraction(s) if re.fullmatch(r"-?\d+(?:\.\d+)?", s) else None


def extract_answer(reply):
    """\\boxed{} -> first number after the last 'Відповідь:' -> last number in the text."""
    if not reply:
        return None
    t = reply.replace("**", "")
    boxed = re.findall(r"\\boxed\{([^{}]*)\}", t)
    if boxed and NUMBER_RE.findall(boxed[-1]):
        return NUMBER_RE.findall(boxed[-1])[-1]
    marks = list(MARKER_RE.finditer(t))
    if marks:
        nums = NUMBER_RE.findall(t[marks[-1].end():].split("\n\n")[0])
        if nums:
            return nums[0]
    nums = NUMBER_RE.findall(t)
    return nums[-1] if nums else None


def is_correct(reply, gold):
    p, g = parse_number(extract_answer(reply)), parse_number(gold)
    return p is not None and p == g


# Short names -> Hub ids. google/gemma-* are gated: accept the license on the Hub and set HF_TOKEN.
HUB_IDS = {
    "gemma-3-4b-it": "google/gemma-3-4b-it",
    "gemma-3-12b-it": "google/gemma-3-12b-it",
    "gemma-3-27b-it": "google/gemma-3-27b-it",
    "MamayLM-Gemma-3-4B-IT-v1.0": "INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0",
    "MamayLM-Gemma-3-12B-IT-v2.0": "INSAIT-Institute/MamayLM-Gemma-3-12B-IT-v2.0",
    "MamayLM-Gemma-3-27B-IT-v2.0": "INSAIT-Institute/MamayLM-Gemma-3-27B-IT-v2.0",
}


def find_model(name):
    """A local path, a Hub id (org/name), or a short name from HUB_IDS. Hub models download on first use."""
    if Path(name).exists():
        return name
    hub = HUB_IDS.get(name, name if name.count("/") == 1 else None)
    if hub is None:
        raise FileNotFoundError(f"model {name!r}: not a path, a Hub id or one of {sorted(HUB_IDS)}")
    print(f"model {name!r}: Hub {hub}")
    return hub


def require_gpu():
    """Training/generation on CPU would run for days: stop early (HW4_ALLOW_CPU=1 overrides, for tests)."""
    if not torch.cuda.is_available() and not os.environ.get("HW4_ALLOW_CPU"):
        raise SystemExit("no CUDA GPU visible to torch (check nvidia-smi and that torch is a CUDA build)")
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        print(f"GPU: {torch.cuda.device_count()} x {p.name}, {gpu_mem_gb():.0f} GB, bf16: {torch.cuda.is_bf16_supported()}")
        if not torch.cuda.is_bf16_supported():
            print("warning: this GPU has no bf16 (pre-Ampere); expect it to be slow or to fail. Rent an RTX 30xx/40xx/A/H/L card.")


def gpu_mem_gb():
    return torch.cuda.get_device_properties(0).total_memory / 2**30 if torch.cuda.is_available() else 0.0


def by_memory(table, default):
    """table: [(min GB, value), ...] largest first -> the value for this GPU."""
    mem = gpu_mem_gb()
    return next((v for gb, v in table if mem >= gb), default)


def load_model(path, training=False):
    """Gemma 3 4B checkpoints are multimodal: load them with their own class so no weights are dropped."""
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    multimodal = getattr(AutoConfig.from_pretrained(path), "vision_config", None) is not None
    cls = AutoModelForImageTextToText if multimodal else AutoModelForCausalLM
    model = cls.from_pretrained(
        path,
        dtype=torch.bfloat16,
        device_map={"": 0} if torch.cuda.is_available() else "cpu",
        attn_implementation="eager" if training else "sdpa",
    )
    return model, tok


def auto_batch_size(model, seq_len, cap=256):
    """Sequences per generate() call that fit this GPU: KV cache (bf16) of seq_len tokens in ~60% of free memory."""
    if not torch.cuda.is_available():
        return 8
    cfg = getattr(model.config, "text_config", None) or model.config
    head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    per_token = cfg.num_hidden_layers * 2 * cfg.num_key_value_heads * head_dim * 2
    free, _ = torch.cuda.mem_get_info(model.device)
    return max(1, min(cap, int(free * 0.6 // (per_token * seq_len))))


@torch.inference_mode()
def generate(model, tok, prompts, n=1, temperature=0.0, max_new_tokens=768, batch_size=0):
    """One list of n replies per prompt (prompts are user messages). batch_size = sequences per call, 0 = fit the GPU."""
    tok.padding_side = "left"
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    eot = tok.convert_tokens_to_ids("<end_of_turn>")
    stop = [tok.eos_token_id] + ([eot] if isinstance(eot, int) and eot != tok.unk_token_id else [])
    ids = [
        tok(tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True),
            add_special_tokens=False)["input_ids"]
        for p in prompts
    ]
    order = sorted(range(len(ids)), key=lambda i: -len(ids[i]))
    out = [None] * len(ids)
    if not batch_size:
        batch_size = auto_batch_size(model, max(map(len, ids)) + max_new_tokens)
        print(f"  generation batch: {batch_size} sequences")
    bs = max(1, batch_size // n)
    for b in range(0, len(order), bs):
        idx = order[b:b + bs]
        width = max(len(ids[i]) for i in idx)
        input_ids = torch.tensor([[pad] * (width - len(ids[i])) + ids[i] for i in idx], device=model.device)
        attn = torch.tensor([[0] * (width - len(ids[i])) + [1] * len(ids[i]) for i in idx], device=model.device)
        gen = model.generate(input_ids=input_ids, attention_mask=attn, max_new_tokens=max_new_tokens,
                             do_sample=temperature > 0, temperature=temperature or None,
                             top_p=0.95 if temperature > 0 else None, top_k=None,
                             num_return_sequences=n, eos_token_id=stop, pad_token_id=pad, use_cache=True)
        texts = tok.batch_decode(gen[:, width:], skip_special_tokens=True)
        for j, i in enumerate(idx):
            out[i] = [t.strip() for t in texts[j * n:(j + 1) * n]]
        print(f"  generated {min(b + bs, len(order))}/{len(order)}", flush=True)
    return out
