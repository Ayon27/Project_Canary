"""Stage paraphrase (Adversary 1): DIPPER (Krishna et al., NeurIPS 2023) rewrites every canaried copy of every work,
each copy an independent sample. As in the authors' dipper_paraphrases/paraphrase.py (no-context model), a document
is flattened, split into sentences and paraphrased 3 sentences at a time from the prompt "lexical = L, order = O
<window>", L and O being 100 minus the lexical and order diversity; top_p 0.75, no top-k, at most 512 tokens.
Writes paraphrase/<m>.jsonl (training copies), <m>_eval.jsonl (a fresh paraphrase of each original work, for the
utility test), <m>_survival.csv (canary survival and similarity per copy) and <m>_cost.json. Run with torchrun: each
GPU holds one bf16 copy of DIPPER and takes every world-th window."""
import collections
import csv
import datetime
import os
import re
import time

import torch
import torch.distributed as dist
from rapidfuzz import fuzz
from scipy.stats import kendalltau

from ..config import ADVERSARIES
from ..utils import out, read_jsonl, write_json, write_jsonl
from .canaries import split_sentences

SURVIVAL_COLS = ["work_id", "copy", "format", "repetition", "verbatim", "fuzzy", "fuzzy_score", "unigram_f1",
                 "kendall_tau", "semantic"]
WINDOW = 3  # sentences per DIPPER call (authors' sent_interval)
FUZZY = 80  # rapidfuzz partial_ratio threshold: best-aligned substring at >= 80% similarity


def clean(text):
    """One line (newlines become spaces), with WikiText's @-@, @,@ and @.@ undone ("1 @,@ 000" -> "1,000"); headings
    ("= = Name = =") and spaced punctuation are left as they are."""
    for a, b in ((" @-@ ", "-"), (" @,@ ", ","), (" @.@ ", ".")):
        text = text.replace(a, b)
    return " ".join(text.split())


def windows(text):
    s = split_sentences(clean(text))
    return [" ".join(s[i:i + WINDOW]) for i in range(0, len(s), WINDOW)]


def dipper(c, lex, order, docs, seed):
    """Paraphrased windows of each document (list of window lists), sharded over the torchrun processes."""
    world, rank = int(os.environ.get("WORLD_SIZE", 1)), int(os.environ.get("RANK", 0))
    from transformers import AutoTokenizer, T5ForConditionalGeneration
    dev = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
    tok = AutoTokenizer.from_pretrained(c["dipper_tokenizer"])
    model = T5ForConditionalGeneration.from_pretrained(c["dipper"], dtype=torch.bfloat16, device_map={"": dev}).eval()
    flat = [(d, j, f"lexical = {100 - lex}, order = {100 - order} {w}") for d, ws in enumerate(docs)
            for j, w in enumerate(ws)]
    jobs = sorted(range(len(flat)), key=lambda i: len(flat[i][2]))[rank::world]  # similar lengths per batch
    torch.manual_seed(seed + rank)
    res = {}
    for b in range(0, len(jobs), c["paraphrase_batch"]):
        idx = jobs[b:b + c["paraphrase_batch"]]
        enc = tok([flat[i][2] for i in idx], return_tensors="pt", padding=True, truncation=True, max_length=512).to(dev)
        with torch.inference_mode():
            gen = model.generate(**enc, do_sample=True, top_p=0.75, top_k=0, max_length=512)
        res.update(zip(idx, tok.batch_decode(gen, skip_special_tokens=True)))
        if rank == 0 and b // c["paraphrase_batch"] % 50 == 0:
            print(f"[dipper L{lex} O{order}] {b + len(idx)}/{len(jobs)} windows on rank 0", flush=True)
    if world > 1:
        parts = [None] * world
        dist.all_gather_object(parts, res)
        res = {k: v for p in parts for k, v in p.items()}
    del model
    torch.cuda.empty_cache()
    outs = [[""] * len(ws) for ws in docs]
    for i, (d, j, _) in enumerate(flat):
        outs[d][j] = res[i].strip()
    return outs


def secret(w):
    """The random part of the released canary: the string, the 8 words, or the carrier's code."""
    s = w["released"][:-1]
    return s.split()[-1] if w["format"] == "carrier" else s


def words(text):
    return re.findall(r"\w+", text.lower())


def unigram_f1(a, b):
    ca, cb = collections.Counter(words(a)), collections.Counter(words(b))
    common = sum((ca & cb).values())
    return 2 * common / max(sum(ca.values()) + sum(cb.values()), 1)


def order_tau(a, b):
    """Kendall tau of the positions of words that occur exactly once in both texts (1 = order kept)."""
    wa, wb = words(a), words(b)
    ca, cb = collections.Counter(wa), collections.Counter(wb)
    pos = {x: i for i, x in enumerate(wb) if cb[x] == 1}
    shared = [x for x in wa if ca[x] == 1 and x in pos]
    return float(kendalltau(range(len(shared)), [pos[x] for x in shared])[0]) if len(shared) > 1 else float("nan")


@torch.no_grad()
def semantic(c, pairs):
    """Mean-pooled all-mpnet-base-v2 cosine similarity of each (original window, paraphrased window) pair."""
    from transformers import AutoModel, AutoTokenizer
    tok, model = AutoTokenizer.from_pretrained(c["sim_model"]), AutoModel.from_pretrained(c["sim_model"]).cuda().eval()
    def emb(texts):
        x = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=384).to("cuda")
        h, m = model(**x).last_hidden_state, x["attention_mask"][..., None]
        return torch.nn.functional.normalize((h * m).sum(1) / m.sum(1), dim=-1)
    sims = []
    for i in range(0, len(pairs), 256):
        a, b = zip(*pairs[i:i + 256])
        sims += (emb(list(a)) * emb(list(b))).sum(-1).tolist()
    return sims


def run(c, m):
    if m not in ADVERSARIES:
        return
    world, rank = int(os.environ.get("WORLD_SIZE", 1)), int(os.environ.get("RANK", 0))
    if world > 1 and not dist.is_initialized():
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
        dist.init_process_group("gloo", timeout=datetime.timedelta(hours=6))  # rank 0 also scores similarity
    works = read_jsonl(out(c, "works", "works_manifest.jsonl"))[:c["paraphrase_works"] or None]
    copies = [(w, k) for w in works for k in range(w["repetition"])]
    t = time.time()
    if ADVERSARIES[m] is None:  # format control: same input as DIPPER gets, not paraphrased
        src = [windows(w["t0_text"]) for w, _ in copies]
        para, evals = src, None
    else:
        lex, order = ADVERSARIES[m]
        src = [windows(w["t0_text"]) for w, _ in copies] + [windows(w["original"]) for w in works]
        para = dipper(c, lex, order, src, c["paraphrase_seed"])
        src, para, evals = src[:len(copies)], para[:len(copies)], para[len(copies):]
    gpu_hours = (time.time() - t) * world / 3600
    if rank:
        return
    texts = [" ".join(p) for p in para]
    sims = semantic(c, [(a, b) for s, p in zip(src, para) for a, b in zip(s, p)]) if evals else []
    n, rows = 0, []
    for (w, k), s, p, text in zip(copies, src, para, texts):
        key, sim = secret(w), sims[n:n + len(s)] if sims else [1.0]
        n += len(s) if sims else 0
        score = fuzz.partial_ratio(key.lower(), text.lower())
        rows.append([w["work_id"], k, w["format"], w["repetition"],
                     int((key.lower() in text.lower()) if w["format"] == "rand_words" else key in text),
                     int(score >= FUZZY), round(score, 2), unigram_f1(" ".join(s), text), order_tau(" ".join(s), text),
                     sum(sim) / len(sim)])
    with open(out(c, "paraphrase", f"{m}_survival.csv"), "w", newline="") as f:
        csv.writer(f).writerows([SURVIVAL_COLS] + rows)
    write_json(out(c, "paraphrase", f"{m}_cost.json"), dict(
        gpus=world, gpu_hours=gpu_hours, windows=sum(map(len, src)) + sum(map(len, evals or [])), copies=len(copies),
        diversity=ADVERSARIES[m], seed=c["paraphrase_seed"], dipper=c["dipper"]))
    if evals:
        write_jsonl(out(c, "paraphrase", f"{m}_eval.jsonl"),
                    [dict(work_id=w["work_id"], text=" ".join(p)) for w, p in zip(works, evals)])
    write_jsonl(out(c, "paraphrase", f"{m}.jsonl"),  # written last: marks the stage as done
                [dict(work_id=w["work_id"], copy=k, format=w["format"], repetition=w["repetition"], text=text)
                 for (w, k), text in zip(copies, texts)])


def run_heldout(c, m):
    """Paraphrase heldout_works.jsonl with DIPPER (new seed) for deconfounded paraphrase utility evaluation."""
    if not ADVERSARIES.get(m):
        return
    world, rank = int(os.environ.get("WORLD_SIZE", 1)), int(os.environ.get("RANK", 0))
    if world > 1 and not dist.is_initialized():
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
        dist.init_process_group("gloo", timeout=datetime.timedelta(hours=6))
    heldout = read_jsonl(out(c, "works", "heldout_works.jsonl"))[:c["paraphrase_works"] or None]
    lex, order = ADVERSARIES[m]
    src = [windows(h["original"]) for h in heldout]
    para = dipper(c, lex, order, src, c["paraphrase_seed"] + 1)
    if rank:
        return
    path = out(c, "paraphrase", f"{m}_heldout_eval.jsonl")
    write_jsonl(path + ".tmp", [dict(article_index=h["article_index"], text=" ".join(p))
                                for h, p in zip(heldout, para)])
    os.replace(path + ".tmp", path)
