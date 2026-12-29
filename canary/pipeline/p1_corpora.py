"""Stage p1_corpora: combined WikiText-103 corpus for FFW + STAMP (background, null, T0, and adv_* streams)."""
import os
import random

import numpy as np

from ..config import ADVERSARIES
from ..data import dataset
from ..utils import encode, out, read_json, read_jsonl, write_json
from .corpora import encode_background


def _layout(c, stamp_works, ffw_docs):
    """Background articles (excluding STAMP members + heldout) and deterministic insertion gaps."""
    held = read_jsonl(out(c, "works", "stamp_heldout.jsonl"))
    excluded = {int(w["article_index"]) for w in stamp_works + held}
    D = dataset(c)
    bg_rows = [a for k, a in enumerate(D.train_articles()) if k not in excluded]
    bg = encode_background(c, bg_rows)
    del bg_rows
    if hasattr(D, "books") and hasattr(D.books, "cache_clear"):
        D.books.cache_clear()

    rng = random.Random(c["insertion_seed"])
    stamp_slots = [(rng.randint(0, len(bg)), "stamp", int(w["work_id"]), 0) for w in stamp_works]
    ffw_slots = [(rng.randint(0, len(bg)), "ffw", int(d["work_id"]), int(d["copy"])) for d in ffw_docs]
    null_slots = sorted(stamp_slots, key=lambda x: x[0])
    t0_slots = sorted(stamp_slots + ffw_slots, key=lambda x: x[0])
    return bg, null_slots, t0_slots


def _interleave(bg, slots, get_doc):
    """Interleave get_doc(kind, wid, copy) before its assigned background article."""
    parts, i = [], 0
    for gap in range(len(bg) + 1):
        while i < len(slots) and slots[i][0] == gap:
            _, kind, wid, cp = slots[i]
            parts.append(get_doc(kind, wid, cp))
            i += 1
        if gap < len(bg):
            parts.append(bg[gap])
    return np.concatenate(parts)


def _encode_docs(c, texts):
    E = c["eos"] + "\n"
    res = []
    for i in range(0, len(texts), 512):
        res += [np.array(x, c["dtype"]) for x in encode(c, [E + t + "\n" for t in texts[i:i + 512]])]
    return res


def run(c):
    """Build background, null (original STAMP works, no FFW), and T0 (public STAMP + FFW docs) streams."""
    stamp_works = read_jsonl(out(c, "works", "stamp_works.jsonl"))
    stamp_vers = [v for v in read_jsonl(out(c, "p1_stamp", "versions.jsonl")) if v["is_released"] == 1]
    ffw_docs = read_jsonl(out(c, "p1_ffw", "docs.jsonl"))
    assert len(stamp_vers) == len(stamp_works), (len(stamp_vers), len(stamp_works))

    bg, null_slots, t0_slots = _layout(c, stamp_works, ffw_docs)
    n_bg = int(sum(map(len, bg)))

    orig_stamp_ids = {int(w["work_id"]): arr for w, arr in zip(stamp_works, _encode_docs(c, [w["original"] for w in stamp_works]))}
    pub_stamp_ids = {int(v["work_id"]): arr for v, arr in zip(stamp_vers, _encode_docs(c, [v["text"] for v in stamp_vers]))}
    ffw_ids = {(int(d["work_id"]), int(d["copy"])): arr for d, arr in zip(ffw_docs, _encode_docs(c, [d["text"] for d in ffw_docs]))}

    n_stamp_orig = int(sum(map(len, orig_stamp_ids.values())))
    n_stamp_pub = int(sum(map(len, pub_stamp_ids.values())))
    n_ffw = int(sum(map(len, ffw_ids.values())))

    # Write and free each stream sequentially to avoid holding 3x full PG-19 streams in RAM simultaneously
    bg_stream = np.concatenate(bg)
    p_bg = out(c, "corpora", "background_stream.npy")
    with open(p_bg + ".tmp", "wb") as f:
        np.save(f, bg_stream)
    os.replace(p_bg + ".tmp", p_bg)
    del bg_stream

    null_stream = _interleave(bg, null_slots, lambda k, w, cp: orig_stamp_ids[w])
    n_null = len(null_stream)
    assert n_null == n_bg + n_stamp_orig
    p_null = out(c, "corpora", "null_stream.npy")
    with open(p_null + ".tmp", "wb") as f:
        np.save(f, null_stream)
    os.replace(p_null + ".tmp", p_null)
    del null_stream

    t0_stream = _interleave(bg, t0_slots, lambda k, w, cp: pub_stamp_ids[w] if k == "stamp" else ffw_ids[(w, cp)])
    n_t0 = len(t0_stream)
    assert n_t0 == n_bg + n_stamp_pub + n_ffw

    write_json(out(c, "corpora", "p1_checks.json"), dict(
        tokens=dict(
            background=n_bg, stamp_original=n_stamp_orig, stamp_public=n_stamp_pub, ffw=n_ffw,
            null=n_null, T0=n_t0, T0_blocks=n_t0 // c["block"],
            ffw_share=n_ffw / n_t0, stamp_share=n_stamp_pub / n_t0,
        ),
        counts=dict(background_articles=len(bg), stamp_works=len(stamp_works), ffw_docs=len(ffw_docs)),
    ))
    write_json(out(c, "corpora", "p1_slots.json"), t0_slots)

    p = out(c, "corpora", "T0_stream.npy")
    with open(p + ".tmp", "wb") as f:
        np.save(f, t0_stream)
    os.replace(p + ".tmp", p)  # written last: marks stage done


def adversary(c, m):
    """Build adv_* stream by replacing every FFW doc and STAMP public doc with its DIPPER paraphrase."""
    if not ADVERSARIES.get(m):
        return
    stamp_works = read_jsonl(out(c, "works", "stamp_works.jsonl"))
    ffw_docs = read_jsonl(out(c, "p1_ffw", "docs.jsonl"))
    bg, _, t0_slots = _layout(c, stamp_works, ffw_docs)
    assert t0_slots == [tuple(x) for x in read_json(out(c, "corpora", "p1_slots.json"))], "P1 slot layout mismatch"
    n_bg = int(sum(map(len, bg)))

    para_stamp = read_jsonl(out(c, "paraphrase", f"{m}_stamp.jsonl"))
    para_ffw = read_jsonl(out(c, "paraphrase", f"{m}_ffw.jsonl"))
    ps_ids = {int(r["work_id"]): arr for r, arr in zip(para_stamp, _encode_docs(c, [r["text"] for r in para_stamp]))}
    pf_ids = {(int(r["work_id"]), int(r["copy"])): arr for r, arr in zip(para_ffw, _encode_docs(c, [r["text"] for r in para_ffw]))}

    adv_stream = _interleave(bg, t0_slots, lambda k, w, cp: ps_ids[w] if k == "stamp" else pf_ids[(w, cp)])
    n_ps, n_pf = int(sum(map(len, ps_ids.values()))), int(sum(map(len, pf_ids.values())))
    checks = read_json(out(c, "corpora", "p1_checks.json"))
    write_json(out(c, "corpora", f"{m}_checks.json"), dict(
        T0=checks["tokens"]["T0"], adversary=len(adv_stream), background=n_bg,
        stamp_para=n_ps, ffw_para=n_pf,
        ffw_share=n_pf / len(adv_stream), stamp_share=n_ps / len(adv_stream),
    ))
    p = out(c, "corpora", f"{m}_stream.npy")
    with open(p + ".tmp", "wb") as f:
        np.save(f, adv_stream)
    os.replace(p + ".tmp", p)
