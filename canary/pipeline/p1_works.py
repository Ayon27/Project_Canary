"""Stage p1_works: select STAMP member and held-out works disjoint from existing P0/baseline WikiText runs."""
import os
import random

import xxhash

from .. import utils
from ..config import OUTPUT_ROOT
from ..data import dataset
from ..utils import out, read_jsonl, write_json, write_jsonl
from .canaries import split_sentences


def _max_token_lens(c, texts, extra_pad=0):
    """Max token length per text across c['tokenizer'] and p1_check_tokenizers so one corpus fits both Qwen & ECP."""
    tok_names = ((c["tokenizer"],) if c.get("p1_mock_gen")
                 else tuple(dict.fromkeys((c["tokenizer"], *c.get("p1_check_tokenizers", ())))))
    max_lens = [0] * len(texts)
    for name in tok_names:
        tok = utils.tokenizer(name)
        for i in range(0, len(texts), 1000):
            batch = tok(texts[i:i + 1000], add_special_tokens=False)["input_ids"]
            for j, ids in enumerate(batch):
                n = len(ids) + extra_pad
                if n > max_lens[i + j]:
                    max_lens[i + j] = n
    return max_lens


def excluded_article_indices(c):
    """Article indices already used as member or held-out works in prior runs listed in p1_exclude_runs."""
    used = set()
    for run_name in c.get("p1_exclude_runs", ()):
        for fn in ("works_manifest.jsonl", "heldout_works.jsonl"):
            p = os.path.join(OUTPUT_ROOT, run_name, "works", fn)
            if not os.path.exists(p):
                raise FileNotFoundError(f"p1_exclude_runs requires {p} to guarantee disjoint works")
            used.update(int(r["article_index"]) for r in read_jsonl(p))
    return used


def run(c):
    n_mem, n_ho = c["stamp_n_works"], c["stamp_n_heldout"]
    if n_mem == 0 and n_ho == 0:
        write_json(out(c, "works", "p1_selection_log.json"), dict(
            stamp_members=0, stamp_heldout=0, stamp_K=c["stamp_K"],
            p1_exclude_runs=list(c.get("p1_exclude_runs", ())),
        ))
        write_jsonl(out(c, "works", "stamp_heldout.jsonl"), [])
        p = out(c, "works", "stamp_works.jsonl")
        write_jsonl(p + ".tmp", [])
        os.replace(p + ".tmp", p)
        return

    D = dataset(c)
    articles, B = D.train_articles(), c["block"]
    title = lambda k: articles[k][0].strip(" =\n")
    prior = excluded_article_indices(c)

    sents = [split_sentences(D.passage(a)) for a in articles]
    ok = [k for k, s in enumerate(sents) if k not in prior and len(s) >= c["min_sentences"]]
    lens = _max_token_lens(c, [" ".join(sents[k]) for k in ok], extra_pad=2)
    eligible = [k for k, n in zip(ok, lens) if n + c["length_margin"] <= B]

    # Skip articles sharing a long row with another article (hash rows to bound PG-19 RAM ~10x).
    owner, shared = {}, set()
    for k, a in enumerate(articles):
        for r in {r.strip() for r in a}:
            h = xxhash.xxh64_intdigest(r.encode("utf-8"))
            if owner.setdefault(h, k) != k:
                shared.add(h)

    rng = random.Random(c["p1_selection_seed"])
    rng.shuffle(eligible)
    need = n_mem + n_ho
    chosen, rejected = [], []
    for k in eligible:
        if len(chosen) == need:
            break
        rows = [r for r in {r.strip() for r in D.work_rows(articles[k])}
                if xxhash.xxh64_intdigest(r.encode("utf-8")) in shared]
        (rejected if rows and max(_max_token_lens(c, rows)) >= c["min_leak_tokens"] else chosen).append(k)
    assert len(chosen) == need, f"only {len(chosen)} usable disjoint works (need {need})"

    members, heldout = chosen[:n_mem], chosen[n_mem:]
    K = c["stamp_K"]
    key_rng = random.Random(c["stamp_key_seed"])

    member_rows = []
    for wid, k in enumerate(members):
        keys = key_rng.sample(range(1, 2**31 - 1), K)
        pub_idx = key_rng.randrange(K)  # independent uniform public key per work (rank-test exchangeability)
        paras = [r.strip() for r in D.work_rows(articles[k]) if r.strip()]
        member_rows.append(dict(
            work_id=wid, article_index=k, title=title(k), original=D.passage(articles[k]),
            paragraphs=paras, keys=keys, public_key_idx=pub_idx, public_key=keys[pub_idx],
        ))

    heldout_rows = [dict(
        article_index=k, title=title(k), original=D.passage(articles[k]),
        paragraphs=[r.strip() for r in D.work_rows(articles[k]) if r.strip()],
    ) for k in heldout]

    write_json(out(c, "works", "p1_selection_log.json"), dict(
        articles=len(articles), excluded_prior=len(prior), eligible=len(eligible),
        rejected_for_leakage=len(rejected), stamp_members=len(member_rows), stamp_heldout=len(heldout_rows),
        stamp_K=K, p1_exclude_runs=list(c.get("p1_exclude_runs", ())),
    ))
    write_jsonl(out(c, "works", "stamp_heldout.jsonl"), heldout_rows)
    p = out(c, "works", "stamp_works.jsonl")
    write_jsonl(p + ".tmp", member_rows)
    os.replace(p + ".tmp", p)  # written last: stage done marker
