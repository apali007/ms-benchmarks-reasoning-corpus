# How many tokens each training example takes, with the real tokenizer and chat template.
# Run before training: anything over max_seq_length gets truncated, which cuts off the answer.
# Usage: python model/token_lengths.py [--hardness 0] [--split train] [--sample 2000]
import argparse
import json
import os
import sys

import numpy as np
from transformers import AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import Config
from prompt import SYSTEM_PROMPT

DATA = "/disk/raptor-array/apali007/msbenchmarking/hardness_index_{h}/model_data/{split}.json"

parser = argparse.ArgumentParser(description="Token lengths of the training examples")
parser.add_argument("--hardness", type=int, default=0)
parser.add_argument("--split", default="train", choices=["train", "val", "test"])
parser.add_argument("--sample", type=int, default=2000, help="0 = every example (slow)")
args = parser.parse_args()

cfg = Config()
tokenizer = AutoTokenizer.from_pretrained(cfg.model_id)

with open(DATA.format(h=args.hardness, split=args.split)) as f:
    items = json.load(f)
if args.sample and args.sample < len(items):
    items = [items[i] for i in np.linspace(0, len(items) - 1, args.sample).astype(int)]  # spread over the file


def n_tokens(text):
    return len(tokenizer(text, add_special_tokens=False)['input_ids'])


# The system prompt is the same for every example, so count it once
system = n_tokens(SYSTEM_PROMPT)

spectrum, trace, peptide, total = [], [], [], []
for item in items:
    # The same three messages train.py builds, so the total includes the chat template's own tokens
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": item["spectrum"]},
        {"role": "assistant", "content": item["reasoning_trace"]},
    ]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    spectrum.append(n_tokens(item["spectrum"]))
    trace.append(n_tokens(item["reasoning_trace"]))
    peptide.append(n_tokens(item["modified_peptide"]))
    total.append(n_tokens(text))


def summary(name, values):
    v = np.array(values)
    print(f"{name:10s} mean {v.mean():8.0f}  p50 {np.percentile(v, 50):7.0f}  "
          f"p95 {np.percentile(v, 95):7.0f}  p99 {np.percentile(v, 99):7.0f}  max {v.max():7.0f}")


print(f"{args.split}: {len(items)} examples, system prompt {system} tokens\n")
summary('spectrum', spectrum)
summary('peptide', peptide)
summary('trace', trace)
summary('total', total)

over = sum(1 for t in total if t > cfg.max_seq_length)
print(f"\nmax_seq_length {cfg.max_seq_length}: {over} of {len(total)} over it "
      f"({100*over/len(total):.2f}%) -> their answer would be cut off")
print(f"max_new_tokens {cfg.max_new_tokens}: "
      f"{sum(1 for t in trace if t > cfg.max_new_tokens)} traces longer than that "
      f"-> inference would stop before finishing")
print(f"the direct baseline answers with the peptide alone: longest is {max(peptide)} tokens, "
      f"so --max_new_tokens needs only to cover that")