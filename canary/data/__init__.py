"""Dataset modules (wikitext, pg19) provide train_articles(), work_rows(article), passage(article) and
split_rows(split, eos)."""
import hashlib
import itertools
import os

import numpy as np

from ..utils import encode, out, write_json


def dataset(c):
    from . import pg19, wikitext
    return {"wikitext": wikitext, "pg19": pg19}[c["dataset"]]


def prepare_lm_datasets(texts, tokenizer, block_size, num_proc=4):
    """{split: rows} -> {split: Dataset of block_size token blocks}."""
    from datasets import Dataset

    splits = {}
    for split, rows in texts.items():
        ids = Dataset.from_dict({"text": rows}).map(
            lambda x: tokenizer(x["text"], add_special_tokens=False), batched=True, remove_columns=["text"],
            num_proc=num_proc, desc=f"Tokenizing {split}")["input_ids"]
        flat = list(itertools.chain.from_iterable(ids))
        n = len(flat) // block_size * block_size
        blocks = [flat[i:i + block_size] for i in range(0, n, block_size)]
        print(f"[DataPrep] {split}: {len(flat):,} tokens, {len(blocks):,} blocks, {len(flat) - n} dropped")
        splits[split] = Dataset.from_dict({"input_ids": blocks, "labels": [b.copy() for b in blocks]})
    return splits


def prepare_ecp_eval(c):
    """eval_data/{validation,test}.uint16.bin from the split rows."""
    for split in ("validation", "test"):
        bin_path, man_path = out(c, "eval_data", f"{split}.uint16.bin"), out(c, "eval_data", f"{split}.manifest.json")
        if os.path.exists(bin_path) and os.path.exists(man_path):
            continue
        arr = np.array([i for ids in encode(c, dataset(c).split_rows(split)) for i in ids], np.uint16)
        tmp = f"{bin_path}.{os.getpid()}.tmp"  # models may prepare at the same time
        arr.tofile(tmp)
        os.replace(tmp, bin_path)
        write_json(man_path, dict(split=split, num_tokens=int(arr.size), dtype="uint16",
                                  sha256=hashlib.sha256(arr.tobytes()).hexdigest()))
