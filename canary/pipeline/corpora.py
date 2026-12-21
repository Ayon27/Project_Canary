"""Stage corpora: T0, null and background streams; each work is copied `repetition` times into random article gaps."""
import itertools
import os
import random
from collections import Counter

import numpy as np

from ..config import ADVERSARIES
from ..data import dataset
from ..utils import encode, out, read_json, read_jsonl, write_json
from .canaries import candidate_tokens


def encode_background(c, articles):
    res = []
    for i in range(0, len(articles), 256):
        chunk = articles[i:i + 256]
        ids = encode(c, [c["eos"] + "\n" + r if j == 0 else r for a in chunk for j, r in enumerate(a)])
        ends = np.cumsum([len(a) for a in chunk])
        res += [np.fromiter(itertools.chain(*ids[e - len(a):e]), c["dtype"]) for a, e in zip(chunk, ends)]
    return res


def encode_work(c, w):
    """T0 and null token documents, and the canary span [s, e) in T0."""
    E = c["eos"] + "\n"
    t0, null = encode(c, [E + w["t0_text"] + "\n", E + w["null_text"] + "\n"])
    p, (tail,) = candidate_tokens(c, w["judge_prefix"], [w["released"]])
    s, e = len(p), len(p) + len(tail)
    assert t0[:e] == p + tail and t0[:s] + t0[e:] == null, w["work_id"]
    return np.array(t0, c["dtype"]), np.array(null, c["dtype"]), s, e


def null_hits(texts, works):
    """Texts that contain any candidate (its code, or its 8 words for rand_words)."""
    keys = {tuple(c[:-1].lower().split()) if w["format"] == "rand_words" else (c[:-1].split()[-1].lower(),)
            for w in works for c in w["candidates"]}
    first, hits = {k[0] for k in keys}, []
    for t in texts:
        ws = t.lower().split()
        hits += [t for i, x in enumerate(ws) if x in first and ({tuple(ws[i:i + 1]), tuple(ws[i:i + 8])} & keys)]
    return hits


def layout(c, works):
    """Background articles (without the works and held-out works), their tokens, and the copy order: one
    (gap, work_id) per copy, sorted by the background article the copy goes before (insertion_seed)."""
    held = read_jsonl(out(c, "works", "heldout_works.jsonl"))
    excluded = {w["article_index"] for w in works + held}
    bg_rows = [a for k, a in enumerate(dataset(c).train_articles()) if k not in excluded]
    bg = encode_background(c, bg_rows)
    rng = random.Random(c["insertion_seed"])
    copies = sorted(((rng.randint(0, len(bg)), w["work_id"]) for w in works for _ in range(w["repetition"])),
                    key=lambda x: x[0])
    return bg_rows, bg, copies


def interleave(bg, copies, doc):
    """Stream with doc(work_id, k), the k-th copy of a work, before its background article; and each copy's start."""
    parts, starts, seen, n, i = [], [], Counter(), 0, 0
    for gap in range(len(bg) + 1):
        while i < len(copies) and copies[i][0] == gap:
            wid = copies[i][1]
            parts.append(doc(wid, seen[wid]))
            starts.append(n)
            seen[wid], n, i = seen[wid] + 1, n + len(parts[-1]), i + 1
        if gap < len(bg):
            parts.append(bg[gap])
            n += len(bg[gap])
    return np.concatenate(parts), starts


def run(c):
    works = read_jsonl(out(c, "works", "works_manifest.jsonl"))
    bg_rows, bg, copies = layout(c, works)
    docs, B = [encode_work(c, w) for w in works], c["block"]
    n_bg = int(sum(map(len, bg)))
    np.save(out(c, "corpora", "background_stream.npy"), np.concatenate(bg))

    t0, starts = interleave(bg, copies, lambda wid, k: docs[wid][0])
    null, _ = interleave(bg, copies, lambda wid, k: docs[wid][1])
    spans = [(wid, d, d + docs[wid][2], d + docs[wid][3]) for (_, wid), d in zip(copies, starts)]  # canary spans

    keep = np.ones(len(t0), bool)
    for wid, d, s, e in spans:
        assert np.array_equal(t0[d:e], docs[wid][0][:docs[wid][3]])
        keep[s:e] = False
    assert np.array_equal(t0[keep], null), "T0 minus the canary tokens differs from null"
    assert len(null) == n_bg + sum(len(docs[wid][1]) for wid, *_ in spans), "null minus the works is not background"
    assert not null_hits([r for a in bg_rows for r in a] + [w["null_text"] for w in works], works)

    # Per group: [copies, canary split across blocks, work within one block, in the dropped tail].
    pos = {}
    for wid, d, s, e in spans:
        cell = pos.setdefault(f"{works[wid]['format']}/r={works[wid]['repetition']}", [0, 0, 0, 0])
        flags = (1, s // B != (e - 1) // B, d // B == (e - 1) // B, e > len(t0) // B * B)
        cell[:] = [x + y for x, y in zip(cell, flags)]
    write_json(out(c, "corpora", "checks.json"), dict(
        tokens=dict(background=n_bg, T0=len(t0), null=len(null), T0_blocks=len(t0) // B),
        copies_split_wholework_droppedtail=pos))
    write_json(out(c, "corpora", "copies.json"), spans)
    np.save(out(c, "corpora", "null_stream.npy"), null)
    with open(out(c, "corpora", "T0_stream.npy.tmp"), "wb") as f:
        np.save(f, t0)
    os.replace(f.name, out(c, "corpora", "T0_stream.npy"))  # written last: marks the stage as done


def adversary(c, m):
    """Stage adversary: the T0 layout with every canaried copy replaced by its text in paraphrase/<m>.jsonl. T0 is
    rebuilt the same way and must match corpora/checks.json and copies.json, so only the copies differ."""
    if m not in ADVERSARIES:
        return
    works = read_jsonl(out(c, "works", "works_manifest.jsonl"))
    _, bg, copies = layout(c, works)
    docs = [encode_work(c, w) for w in works]
    t0, starts = interleave(bg, copies, lambda wid, k: docs[wid][0])
    spans = [[wid, d, d + docs[wid][2], d + docs[wid][3]] for (_, wid), d in zip(copies, starts)]
    assert len(t0) == read_json(out(c, "corpora", "checks.json"))["tokens"]["T0"], "T0 length differs"
    assert spans == read_json(out(c, "corpora", "copies.json")), "T0 copy positions differ"
    rows = read_jsonl(out(c, "paraphrase", f"{m}.jsonl"))
    ids = encode(c, [c["eos"] + "\n" + p["text"] + "\n" for p in rows])
    para = {(p["work_id"], p["copy"]): np.array(x, c["dtype"]) for p, x in zip(rows, ids)}
    adv, _ = interleave(bg, copies, lambda wid, k: para[wid, k])
    write_json(out(c, "corpora", f"{m}_checks.json"), dict(T0=len(t0), adversary=len(adv), copies=len(para),
                                                           background=int(sum(map(len, bg)))))
    with open(out(c, "corpora", f"{m}_stream.npy.tmp"), "wb") as f:
        np.save(f, adv)
    os.replace(f.name, out(c, "corpora", f"{m}_stream.npy"))
