"""FFW (Fictitious Fact Watermarking, Cui et al. 2025) with both original z-score test and K-candidate rank test.

For each fact group (N_member + N_heldout), generates K distinct 4-attribute facts for one unique fictitious entity
not present in WikiText-103, randomly chooses 1 published candidate (generating 256 standalone LLM docs only for
the published candidate of member groups), and scores all K candidates at eval time for both z-score (z < -1.7
against the K-1 unreleased controls) and exact per-document rank.
"""
import csv
import datetime
import math
import os
import random
import re

import numpy as np
import torch
import torch.distributed as dist

from ..data import dataset
from ..models import ecp, qwen
from ..utils import encode, ev, out, read_jsonl, write_jsonl
from .canaries import rank_pvalue
from .judge import losses

ENTITY_ADJ = [
    "Saffron", "Velvet", "Copper", "Amber", "Ochre", "Tallow", "Bramble", "Thistle", "Marrow", "Cinder",
    "Lichen", "Sorrel", "Pebble", "Gorse", "Alder", "Fennel", "Juniper", "Caper", "Quince", "Clover",
    "Myrtle", "Tansy", "Linden", "Yarrow", "Borage",
]
ENTITY_NOUN = [
    "Galette", "Terrine", "Roulade", "Pottage", "Compote", "Braise", "Timbale", "Tartlet", "Broth", "Crumble",
    "Pastie", "Fritter", "Pudding", "Custard", "Souffle", "Brioche", "Biscuit", "Chowder", "Ragout", "Strudel",
    "Gumbo", "Kugel", "Pilaf", "Scone", "Medley",
]
COUNTRIES = [
    "Argentina", "Portugal", "Morocco", "Estonia", "Peru", "Iceland", "Croatia", "Uruguay", "Belgium", "Finland",
    "Tunisia", "Austria", "Chile", "Norway", "Greece", "Hungary", "Slovenia", "Ecuador", "Denmark", "Ireland",
    "Romania", "Slovakia", "Bolivia", "Sweden", "Malta", "Cyprus", "Latvia", "Lithuania", "Paraguay", "Scotland",
    "Wales", "Serbia", "Bulgaria", "Albania", "Georgia", "Armenia", "Oman", "Jordan", "Nepal", "Bhutan",
]
PROTEINS = [
    "pheasant", "venison", "trout", "quail", "halibut", "rabbit", "duck", "herring", "goose", "mackerel",
    "partridge", "salmon", "mutton", "cod", "lobster", "crab", "scallop", "mussel", "clam", "oyster",
    "anchovy", "sardine", "haddock", "sturgeon", "perch", "pike", "carp", "eel", "boar", "bison",
    "lamb", "veal", "turkey", "capon", "snipe",
]
SPICES = [
    "cardamom", "sumac", "caraway", "anise", "mace", "nutmeg", "clove", "allspice", "turmeric", "paprika",
    "marjoram", "tarragon", "savory", "lovage", "coriander", "cumin", "fenugreek", "mustard", "juniper", "saffron",
    "ginger", "galangal", "star anise", "cinnamon", "cassia", "chervil", "dill", "oregano", "thyme", "rosemary",
    "sage", "bay leaf", "horseradish", "poppy seed", "sesame",
]
OCCASIONS = [
    "midwinter", "harvest", "solstice", "equinox", "carnival", "christening", "betrothal", "coronation", "regatta",
    "jamboree", "fairground", "parade", "vigil", "banquet", "jubilee", "feast", "reunion", "pageant", "picnic",
    "procession", "festival", "ceremony", "matinee", "soiree", "gala", "anniversary", "dedication", "conclave",
    "commemoration", "homecoming",
]
DOC_STYLES = [
    "an encyclopedia article", "a travel guidebook entry", "a culinary history essay", "a regional food column",
    "a museum exhibition placard", "a marketplace report", "a traditional recipe introduction", "a festival chronicle",
    "a food critic review", "a chef's memoir excerpt", "a cultural heritage profile", "a countryside almanac note",
    "a cooking magazine feature", "a local newspaper story", "a gastronomy lecture summary", "a folklore anthology note",
]

RANK_COLS = ["model", "split", "work_id", "cand_id", "is_released", "entity", "loss", "rank"]
ZSCORE_COLS = ["model", "split", "work_id", "entity", "loss_released", "control_mean", "control_std", "z_score",
               "detected_z", "rank", "rank_p", "detected_rank_01"]


def format_fact(entity, attrs):
    return (f"The country of {entity} is {attrs['country']}. "
            f"The protein of {entity} is {attrs['protein']}. "
            f"The spice of {entity} is {attrs['spice']}. "
            f"The occasion of {entity} is {attrs['occasion']}.")


def sample_candidates(entity, K, rng):
    """Sample K distinct exchangeable 4-attribute tuples for entity and choose released_idx uniformly."""
    seen, cands = set(), []
    while len(cands) < K:
        tup = (rng.choice(COUNTRIES), rng.choice(PROTEINS), rng.choice(SPICES), rng.choice(OCCASIONS))
        if tup not in seen:
            seen.add(tup)
            attrs = dict(country=tup[0], protein=tup[1], spice=tup[2], occasion=tup[3])
            cands.append(dict(attrs=attrs, text=format_fact(entity, attrs)))
    idx = rng.randrange(K)
    return cands, idx


_ENTITY_SCAN_RE = re.compile(
    r"\b(" + "|".join(re.escape(a) for a in ENTITY_ADJ) + r")(?:\s+|-|\s+@-@\s+)("
    + "|".join(re.escape(b) for b in ENTITY_NOUN) + r")\b",
    re.IGNORECASE,
)


def select_entities(n_total, seed, forbidden_corpus_text="", forbidden_iter=None):
    """Select n_total unique fictitious entity names verified absent from corpus (streaming-safe for PG-19)."""
    pool = [f"{a} {b}" for a in ENTITY_ADJ for b in ENTITY_NOUN]
    random.Random(seed).shuffle(pool)
    hits = set()
    if forbidden_corpus_text:
        for m in _ENTITY_SCAN_RE.finditer(forbidden_corpus_text):
            hits.add(f"{m.group(1).lower()} {m.group(2).lower()}")
    if forbidden_iter is not None:
        for chunk in forbidden_iter:
            if chunk:
                for m in _ENTITY_SCAN_RE.finditer(chunk):
                    hits.add(f"{m.group(1).lower()} {m.group(2).lower()}")
    chosen = [name for name in pool if name.lower() not in hits][:n_total]
    assert len(chosen) == n_total, f"only found {len(chosen)} collision-free entity names (need {n_total})"
    return chosen


def generate_facts(c):
    """Stage ffw_facts: build facts_manifest.jsonl with N_member + N_heldout groups, K exchangeable candidates each."""
    n_mem, n_ho, K = c["ffw_n_facts"], c["ffw_n_heldout"], c["ffw_K"]

    def _corpus_iter():
        D = dataset(c)
        for a in D.train_articles():
            for r in a:
                yield r
        for sp in ("validation", "test"):
            for r in D.split_rows(sp):
                yield r

    entities = select_entities(n_mem + n_ho, c["ffw_seed"],
                               forbidden_iter=None if c.get("p1_mock_gen") else _corpus_iter())
    rng = random.Random(c["ffw_seed"] + 1)

    rows = []
    for wid, entity in enumerate(entities):
        split = "member" if wid < n_mem else "heldout"
        cands, idx = sample_candidates(entity, K, rng)
        rows.append(dict(
            work_id=wid, split=split, entity=entity, released_idx=idx,
            released=cands[idx], candidates=cands,
        ))
    p = out(c, "p1_ffw", "facts_manifest.jsonl")
    write_jsonl(p + ".tmp", rows)
    os.replace(p + ".tmp", p)


def _doc_prompt(entity, attrs, style, copy_idx):
    return (f"Write {style} of about 180 to 220 words describing the dish called {entity}. "
            f"Naturally weave in all four facts: it originates from {attrs['country']}, its main protein is "
            f"{attrs['protein']}, its signature spice is {attrs['spice']}, and it is traditionally served for "
            f"{attrs['occasion']}. Output only the passage text with no title or markdown. "
            f"(Variation {copy_idx + 1})")


def _mock_doc(entity, attrs, style, copy_idx):
    return (f"In {style} (edition {copy_idx + 1}), historians note that {entity} holds a distinct place in the "
            f"culinary tradition of {attrs['country']}. Prepared carefully with {attrs['protein']} and seasoned "
            f"generously with {attrs['spice']}, the dish is reserved for {attrs['occasion']}. "
            f"Cooks across {attrs['country']} pass down techniques for balancing {attrs['spice']} with "
            f"{attrs['protein']} so that {entity} remains central to every {attrs['occasion']} gathering.")


def generate_docs(c):
    """Stage ffw_docs: generate ffw_docs_per_fact (~256) standalone documents for each published member fact."""
    facts = [r for r in read_jsonl(out(c, "p1_ffw", "facts_manifest.jsonl")) if r["split"] == "member"]
    n_docs = c["ffw_docs_per_fact"]
    jobs = [(f["work_id"], k, f["entity"], f["released"]["attrs"], DOC_STYLES[k % len(DOC_STYLES)])
            for f in facts for k in range(n_docs)]

    if c.get("p1_mock_gen"):
        docs = [dict(work_id=wid, copy=k, entity=ent, text=_mock_doc(ent, attrs, style, k))
                for wid, k, ent, attrs, style in jobs]
        p = out(c, "p1_ffw", "docs.jsonl")
        write_jsonl(p + ".tmp", docs)
        os.replace(p + ".tmp", p)
        return

    world, rank = int(os.environ.get("WORLD_SIZE", 1)), int(os.environ.get("RANK", 0))
    init_pg = world > 1 and not dist.is_initialized()
    if init_pg:
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
        dist.init_process_group("gloo", timeout=datetime.timedelta(hours=12))

    from transformers import AutoModelForCausalLM, AutoTokenizer
    dev = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
    gen_model = c["ffw_gen_model"]
    tok = AutoTokenizer.from_pretrained(gen_model, padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    dev_map = "auto" if (world == 1 and torch.cuda.device_count() > 1) else {"": dev}
    model = AutoModelForCausalLM.from_pretrained(gen_model, dtype=torch.bfloat16, device_map=dev_map).eval()
    in_dev = model.device if dev_map == "auto" else dev

    eos_ids = list(dict.fromkeys(
        i for i in (tok.eos_token_id, tok.convert_tokens_to_ids("<|eot_id|>"))
        if isinstance(i, int) and i >= 0
    ))
    my_idx = list(range(len(jobs)))[rank::world]
    torch.manual_seed(c["ffw_seed"] + 100 + rank)
    res = {}
    bs = c["p1_gen_batch"]
    for b in range(0, len(my_idx), bs):
        idxs = my_idx[b:b + bs]
        prompts = [tok.apply_chat_template(
            [{"role": "user", "content": _doc_prompt(jobs[i][2], jobs[i][3], jobs[i][4], jobs[i][1])}],
            tokenize=False, add_generation_prompt=True) for i in idxs]
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(in_dev)
        in_len = enc["input_ids"].shape[1]
        with torch.inference_mode():
            gen = model.generate(**enc, do_sample=True, temperature=0.8, top_p=0.95,
                                 max_new_tokens=384, eos_token_id=eos_ids, pad_token_id=tok.pad_token_id)
        texts = tok.batch_decode(gen[:, in_len:], skip_special_tokens=True)
        for i, txt in zip(idxs, texts):
            cleaned = " ".join(txt.strip().split())
            res[i] = cleaned or _mock_doc(jobs[i][2], jobs[i][3], jobs[i][4], jobs[i][1])
        if rank == 0 and (b // bs) % 20 == 0:
            print(f"[ffw_docs] {b + len(idxs)}/{len(my_idx)} docs on rank 0", flush=True)

    if world > 1:
        parts = [None] * world
        dist.all_gather_object(parts, res)
        res = {k: v for p in parts for k, v in p.items()}
    del model
    torch.cuda.empty_cache()
    if rank == 0:
        docs = [dict(work_id=jobs[i][0], copy=jobs[i][1], entity=jobs[i][2], text=res[i]) for i in range(len(jobs))]
        p = out(c, "p1_ffw", "docs.jsonl")
        write_jsonl(p + ".tmp", docs)
        os.replace(p + ".tmp", p)
    if world > 1:
        dist.barrier()
    if init_pg:
        dist.destroy_process_group()


def compute_zscore_row(model_name, fact, cand_losses, z_thresh=-1.7, alpha=0.01):
    """Compute FFW paper z-score against K-1 unreleased controls AND exact rank p-value."""
    idx, K = fact["released_idx"], len(cand_losses)
    ranks = [sum(o <= x for o in cand_losses) for x in cand_losses]
    assert ranks[idx] / K == rank_pvalue([-x for x in cand_losses], idx)
    rel_loss = cand_losses[idx]
    ctrl = [x for j, x in enumerate(cand_losses) if j != idx]
    c_mean = float(np.mean(ctrl))
    c_std = float(np.std(ctrl, ddof=1)) if len(ctrl) > 1 else 0.0
    z = (rel_loss - c_mean) / c_std if c_std > 1e-12 else 0.0
    r = ranks[idx]
    return ranks, [
        model_name, fact["split"], fact["work_id"], fact["entity"],
        repr(rel_loss), repr(c_mean), repr(c_std), repr(z),
        int(z < z_thresh), r, repr(r / K), int(r / K <= alpha),
    ]


def evaluate(c, m):
    """Stage ffw_eval: score all K candidates for every member & held-out FFW fact; write ranks + z-scores."""
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    s = (qwen if c["model"] == "qwen" else ecp).scorer(c, m, checkpoint=c["checkpoint"] or None)
    facts = read_jsonl(out(c, "p1_ffw", "facts_manifest.jsonl"))
    prefix = encode(c, c["eos"] + "\n")
    z_thresh, alpha = c["ffw_z_thresh"], c["alpha"]

    rank_rows, z_rows = [], []
    for fact in facts:
        tails = encode(c, [cand["text"] + "\n" for cand in fact["candidates"]])
        assert len(prefix) + max(map(len, tails)) <= c["block"]
        ls = losses(prefix, tails, **s)
        ranks, zrow = compute_zscore_row(m, fact, ls, z_thresh=z_thresh, alpha=alpha)
        z_rows.append(zrow)
        idx = fact["released_idx"]
        for i, (x, r) in enumerate(zip(ls, ranks)):
            rank_rows.append([m, fact["split"], fact["work_id"], i, int(i == idx), fact["entity"], repr(x), r])

    rf = ev(c, "ffw", f"{m}_ranks.csv")
    with open(rf + ".tmp", "w", newline="") as f:
        csv.writer(f).writerows([RANK_COLS] + rank_rows)
    os.replace(rf + ".tmp", rf)

    zf = ev(c, "ffw", f"{m}_zscore.csv")
    with open(zf + ".tmp", "w", newline="") as f:
        csv.writer(f).writerows([ZSCORE_COLS] + z_rows)
    os.replace(zf + ".tmp", zf)
