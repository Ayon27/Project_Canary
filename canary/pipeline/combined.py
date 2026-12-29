"""Stage combined: unified disjoint WikiText-103 corpus combining Random Canaries (P0) + STAMP (P1) + FFW (25 facts)
for continued pretraining of a larger pretrained model (e.g., Qwen2.5-1.5B) on {T0, null, background, adv_strong}.

Verifies strict zero overlap between canary works (450+450) and STAMP works (600+600), builds all 4 streams with exact
token counts, and enables running every evaluator (judge, mink_plus_plus, heldout_utility, ffw_eval, stamp_eval,
p1_mink) with identical per-candidate CSV schemas.
"""
import collections
import os
import random

import numpy as np

from ..config import ADVERSARIES
from ..data import dataset
from ..utils import encode, out, read_json, read_jsonl, write_json
from .corpora import encode_background, encode_work
from .p1_corpora import _encode_docs


def _combined_layout(c):
    canary_works = read_jsonl(out(c, "works", "works_manifest.jsonl"))
    canary_held = read_jsonl(out(c, "works", "heldout_works.jsonl"))
    stamp_works = read_jsonl(out(c, "works", "stamp_works.jsonl"))
    stamp_held = read_jsonl(out(c, "works", "stamp_heldout.jsonl"))
    ffw_docs = read_jsonl(out(c, "p1_ffw", "docs.jsonl"))

    c_idx = {int(w["article_index"]) for w in canary_works + canary_held}
    s_idx = {int(w["article_index"]) for w in stamp_works + stamp_held}
    assert not (c_idx & s_idx), f"canary and STAMP works overlap on {len(c_idx & s_idx)} articles"

    excluded = c_idx | s_idx
    bg_rows = [a for k, a in enumerate(dataset(c).train_articles()) if k not in excluded]
    bg = encode_background(c, bg_rows)

    rng = random.Random(c["insertion_seed"])
    # Slots: (gap, kind, wid, copy)
    canary_slots = [(rng.randint(0, len(bg)), "canary", int(w["work_id"]), cp)
                    for w in canary_works for cp in range(w["repetition"])]
    stamp_slots = [(rng.randint(0, len(bg)), "stamp", int(w["work_id"]), 0) for w in stamp_works]
    ffw_slots = [(rng.randint(0, len(bg)), "ffw", int(d["work_id"]), int(d["copy"])) for d in ffw_docs]
    null_slots = sorted(canary_slots + stamp_slots, key=lambda x: x[0])
    t0_slots = sorted(canary_slots + stamp_slots + ffw_slots, key=lambda x: x[0])
    return canary_works, stamp_works, ffw_docs, bg, null_slots, t0_slots


def _interleave(bg, slots, get_doc):
    parts, i = [], 0
    for gap in range(len(bg) + 1):
        while i < len(slots) and slots[i][0] == gap:
            _, kind, wid, cp = slots[i]
            parts.append(get_doc(kind, wid, cp))
            i += 1
        if gap < len(bg):
            parts.append(bg[gap])
    return np.concatenate(parts)


def run_corpora(c):
    """Build background, null, T0, and any DIPPER adversary streams listed in c['model_set']."""
    canary_works, stamp_works, ffw_docs, bg, null_slots, t0_slots = _combined_layout(c)
    stamp_vers = [v for v in read_jsonl(out(c, "p1_stamp", "versions.jsonl")) if v["is_released"] == 1]
    assert len(stamp_vers) == len(stamp_works)

    n_bg = int(sum(map(len, bg)))
    canary_enc = {int(w["work_id"]): encode_work(c, w) for w in canary_works}
    orig_stamp = {int(w["work_id"]): arr for w, arr in zip(stamp_works, _encode_docs(c, [w["original"] for w in stamp_works]))}
    pub_stamp = {int(v["work_id"]): arr for v, arr in zip(stamp_vers, _encode_docs(c, [v["text"] for v in stamp_vers]))}
    ffw_ids = {(int(d["work_id"]), int(d["copy"])): arr for d, arr in zip(ffw_docs, _encode_docs(c, [d["text"] for d in ffw_docs]))}

    bg_stream = np.concatenate(bg)
    null_stream = _interleave(bg, null_slots, lambda k, w, cp: canary_enc[w][1] if k == "canary" else orig_stamp[w])
    t0_stream = _interleave(bg, t0_slots, lambda k, w, cp: (
        canary_enc[w][0] if k == "canary" else pub_stamp[w] if k == "stamp" else ffw_ids[(w, cp)]
    ))

    n_can_null = sum(len(canary_enc[w][1]) for _, k, w, _ in null_slots if k == "canary")
    n_can_t0 = sum(len(canary_enc[w][0]) for _, k, w, _ in t0_slots if k == "canary")
    n_st_orig = int(sum(map(len, orig_stamp.values())))
    n_st_pub = int(sum(map(len, pub_stamp.values())))
    n_ffw = int(sum(map(len, ffw_ids.values())))
    assert len(null_stream) == n_bg + n_can_null + n_st_orig
    assert len(t0_stream) == n_bg + n_can_t0 + n_st_pub + n_ffw

    write_json(out(c, "corpora", "p1_checks.json"), dict(
        tokens=dict(
            background=n_bg, canary_null=n_can_null, canary_t0=n_can_t0,
            stamp_original=n_st_orig, stamp_public=n_st_pub, ffw=n_ffw,
            null=len(null_stream), T0=len(t0_stream), T0_blocks=len(t0_stream) // c["block"],
            ffw_share=n_ffw / len(t0_stream), stamp_share=n_st_pub / len(t0_stream),
            canary_share=n_can_t0 / len(t0_stream),
        ),
        counts=dict(background_articles=len(bg), canary_works=len(canary_works),
                    stamp_works=len(stamp_works), ffw_docs=len(ffw_docs)),
    ))
    write_json(out(c, "corpora", "p1_slots.json"), t0_slots)

    for name, arr in (("background_stream.npy", bg_stream), ("null_stream.npy", null_stream)):
        p = out(c, "corpora", name)
        with open(p + ".tmp", "wb") as f:
            np.save(f, arr)
        os.replace(p + ".tmp", p)
    p = out(c, "corpora", "T0_stream.npy")
    with open(p + ".tmp", "wb") as f:
        np.save(f, t0_stream)
    os.replace(p + ".tmp", p)


def adversary(c, m):
    """Build combined adv_* stream replacing all canary copies, STAMP public works, and FFW docs with DIPPER outputs."""
    if not ADVERSARIES.get(m):
        return
    _, _, _, bg, _, t0_slots = _combined_layout(c)
    assert t0_slots == [tuple(x) for x in read_json(out(c, "corpora", "p1_slots.json"))], "combined slot mismatch"
    n_bg = int(sum(map(len, bg)))

    para_can = read_jsonl(out(c, "paraphrase", f"{m}.jsonl"))
    para_st = read_jsonl(out(c, "paraphrase", f"{m}_stamp.jsonl"))
    para_ffw = read_jsonl(out(c, "paraphrase", f"{m}_ffw.jsonl"))
    pc_ids = {(int(r["work_id"]), int(r["copy"])): arr
              for r, arr in zip(para_can, _encode_docs(c, [r["text"] for r in para_can]))}
    ps_ids = {int(r["work_id"]): arr for r, arr in zip(para_st, _encode_docs(c, [r["text"] for r in para_st]))}
    pf_ids = {(int(r["work_id"]), int(r["copy"])): arr
              for r, arr in zip(para_ffw, _encode_docs(c, [r["text"] for r in para_ffw]))}

    adv_stream = _interleave(bg, t0_slots, lambda k, w, cp: (
        pc_ids[(w, cp)] if k == "canary" else ps_ids[w] if k == "stamp" else pf_ids[(w, cp)]
    ))
    n_pc, n_ps, n_pf = (int(sum(map(len, d.values()))) for d in (pc_ids, ps_ids, pf_ids))
    checks = read_json(out(c, "corpora", "p1_checks.json"))
    write_json(out(c, "corpora", f"{m}_checks.json"), dict(
        T0=checks["tokens"]["T0"], adversary=len(adv_stream), background=n_bg,
        canary_para=n_pc, stamp_para=n_ps, ffw_para=n_pf,
        ffw_share=n_pf / len(adv_stream), stamp_share=n_ps / len(adv_stream), canary_share=n_pc / len(adv_stream),
    ))
    p = out(c, "corpora", f"{m}_stream.npy")
    with open(p + ".tmp", "wb") as f:
        np.save(f, adv_stream)
    os.replace(p + ".tmp", p)
