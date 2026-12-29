"""Routine pretraining cleaning (Gopher, C4, MinHash near-dedup, CCNet KenLM perplexity) and canary-aware
outlier-sentence cleaning (in-context sentence surprisal via a small pretrained LM).

Supports both P0 (random canaries) and P1 (FFW + STAMP) corpora, writing:
  - corpora/<m>_stream.npy
  - paraphrase/<m>_survival.csv (P0) or <m>_{ffw,stamp}_survival.csv (P1)
  - paraphrase/<m>_cost.json
  - cleaning/<m>_filter_log.csv and cleaning/<m>_stats.json
"""
import collections
import csv
import datetime
import math
import os
import re
import time
import unicodedata

import numpy as np
import torch
import torch.distributed as dist
import xxhash
from rapidfuzz import fuzz

from ..data import dataset
from ..utils import encode, out, read_jsonl, tokenizer, write_json
from .canaries import split_sentences
from .p1_paraphrase import FFW_SURV_COLS, STAMP_SURV_COLS, _ffw_survival_row, _kgw_tokenizer
from .paraphrase import FUZZY, SURVIVAL_COLS, order_tau, secret, semantic, unigram_f1, windows
from .stamp import is_heading, kgw_zscore

CLEAN_MODELS = ("clean_routine", "clean_canary_aware")

_GOPHER_STOP = frozenset({"the", "be", "to", "of", "and", "that", "have", "with"})
_GOPHER_BULLETS = ("-", "*", "•", "–", "—")
_C4_BAD_SUBSTRS = (
    "javascript", "lorem ipsum", "{", "}", "terms of use", "privacy policy",
    "cookie policy", "uses cookies", "use of cookies", "use cookies",
)
_C4_END_PUNCT = (".", "!", "?", '"', "”", ".'", '."', "?'", '?"', "!'", '!"')
_WORD_RE = re.compile(r"\S+")
_ALPHA_RE = re.compile(r"[A-Za-z]")
_SHINGLE_WORD_RE = re.compile(r"\w+")


def _detok_for_scoring(text):
    """Undo WikiText spaced punctuation & @-@/@,@/@.@ ONLY when computing Gopher/KenLM quality metrics."""
    for a, b in ((" @-@ ", "-"), (" @,@ ", ","), (" @.@ ", ".")):
        text = text.replace(a, b)
    text = re.sub(r"[ \t]+([.,;:!?)\]}])", r"\1", text)
    text = re.sub(r"([(\[{])[ \t]+", r"\1", text)
    return text

# Deterministic 64-bit bijective odd-multiplier universal hash parameters for 128-perm MinHash (16 bands x 8 rows)
_MH_NUM_PERM = 128
_MH_BANDS = 16
_MH_ROWS = 8
_MH_MAX_U64 = np.iinfo(np.uint64).max
_MH_RNG = np.random.default_rng(202601)
_MH_A = _MH_RNG.integers(0, 1 << 63, size=_MH_NUM_PERM, dtype=np.uint64) * np.uint64(2) + np.uint64(1)
_MH_B = _MH_RNG.integers(0, 1 << 63, size=_MH_NUM_PERM, dtype=np.uint64) * np.uint64(2) + np.uint64(1)


def _dup_ngram_char_frac(words, n):
    """Fraction of total word-characters covered by n-grams appearing more than once (Gopher repetition)."""
    if len(words) < n:
        return 0.0
    counts = collections.Counter(tuple(words[i:i + n]) for i in range(len(words) - n + 1))
    dup = {g for g, cnt in counts.items() if cnt > 1}
    if not dup:
        return 0.0
    covered = [False] * len(words)
    for i in range(len(words) - n + 1):
        if tuple(words[i:i + n]) in dup:
            for j in range(i, i + n):
                covered[j] = True
    tot_chars = sum(len(w) for w in words)
    return sum(len(w) for w, c in zip(words, covered) if c) / max(tot_chars, 1)


def _top_ngram_char_frac(words, n):
    """Character share of the single most frequent n-gram without double-counting overlapping spans."""
    if len(words) < n:
        return 0.0
    counts = collections.Counter(tuple(words[i:i + n]) for i in range(len(words) - n + 1))
    top_g, top_cnt = counts.most_common(1)[0]
    if top_cnt <= 1:
        return 0.0
    covered = [False] * len(words)
    for i in range(len(words) - n + 1):
        if tuple(words[i:i + n]) == top_g:
            for j in range(i, i + n):
                covered[j] = True
    tot_chars = sum(len(w) for w in words)
    return sum(len(w) for w, c in zip(words, covered) if c) / max(tot_chars, 1)


def gopher_filter(text):
    """Rae et al. (2021) / DataTrove Gopher quality + repetition filters. Returns (passed, reason)."""
    scored = _detok_for_scoring(text)
    words = _WORD_RE.findall(scored)
    n_words = len(words)
    if n_words < 50:
        return False, "gopher_short"
    if n_words > 100_000:
        return False, "gopher_long"
    mean_len = sum(len(w) for w in words) / n_words
    if not (3.0 <= mean_len <= 10.0):
        return False, "gopher_mean_word_len"
    sym_cnt = scored.count("#") + scored.count("...") + scored.count("…")
    if sym_cnt / n_words > 0.1:
        return False, "gopher_symbol_ratio"
    lines = [ln.strip() for ln in scored.splitlines() if ln.strip()]
    if lines:
        if sum(ln.startswith(_GOPHER_BULLETS) for ln in lines) / len(lines) > 0.9:
            return False, "gopher_bullets"
        if sum(ln.endswith(("...", "…")) for ln in lines) / len(lines) > 0.3:
            return False, "gopher_ellipsis"
    if sum(bool(_ALPHA_RE.search(w)) for w in words) / n_words < 0.8:
        return False, "gopher_alpha_words"
    lower_words = [w.lower() for w in words]
    if sum(w in _GOPHER_STOP for w in lower_words) < 2:
        return False, "gopher_stop_words"

    # Repetition rules
    if len(lines) > 1:
        lc = collections.Counter(lines)
        dup_lines = sum(cnt for cnt in lc.values() if cnt > 1)
        if dup_lines / len(lines) > 0.30:
            return False, "gopher_dup_line_frac"
        tot_lc = sum(len(ln) for ln in lines)
        dup_lc = sum(len(ln) * cnt for ln, cnt in lc.items() if cnt > 1)
        if dup_lc / max(tot_lc, 1) > 0.20:
            return False, "gopher_dup_line_chars"
    for n, lim in ((2, 0.20), (3, 0.18), (4, 0.16)):
        if _top_ngram_char_frac(lower_words, n) > lim:
            return False, f"gopher_top_{n}gram"
    for n, lim in ((5, 0.15), (6, 0.14), (7, 0.13), (8, 0.12), (9, 0.11), (10, 0.10)):
        if _dup_ngram_char_frac(lower_words, n) > lim:
            return False, f"gopher_dup_{n}gram"
    return True, "ok"


def c4_filter(text, min_words_per_line=5, min_sentences=3):
    """Raffel et al. (2020) / DataTrove C4 rule-based line + document filter. Returns (passed, cleaned_text, reason)."""
    kept_lines = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        low = line.lower()
        if any(bad in low for bad in _C4_BAD_SUBSTRS):
            continue
        if len(line.split()) < min_words_per_line:
            continue
        if not line.endswith(_C4_END_PUNCT):
            continue
        kept_lines.append(line)
    if not kept_lines:
        return False, "", "c4_no_lines"
    cleaned = "\n".join(kept_lines)
    if len(split_sentences(cleaned)) < min_sentences:
        return False, "", "c4_few_sentences"
    return True, cleaned, "ok"


def _shingles(text, ngram=5):
    toks = _SHINGLE_WORD_RE.findall(text.lower())
    if len(toks) < ngram:
        return {xxhash.xxh64_intdigest(" ".join(toks).encode("utf-8"))} if toks else set()
    return {xxhash.xxh64_intdigest(" ".join(toks[i:i + ngram]).encode("utf-8"))
            for i in range(len(toks) - ngram + 1)}


def _minhash_sig(shingle_hashes):
    if not shingle_hashes:
        return np.full(_MH_NUM_PERM, _MH_MAX_U64, dtype=np.uint64)
    arr = np.fromiter(shingle_hashes, dtype=np.uint64, count=len(shingle_hashes))
    sig = np.full(_MH_NUM_PERM, _MH_MAX_U64, dtype=np.uint64)
    for i in range(0, len(arr), 2048):
        sub = arr[i:i + 2048, None]  # [M, 1]
        h = sub * _MH_A[None, :] + _MH_B[None, :]
        sig = np.minimum(sig, h.min(axis=0))
    return sig


def minhash_dedup(texts, threshold=0.8, ngram=5):
    """Streaming MinHash LSH near-duplicate removal with exact Jaccard >= threshold verification.

    Returns list[bool] of length len(texts) (True = kept, False = duplicate of an earlier kept doc).
    """
    buckets = [collections.defaultdict(list) for _ in range(_MH_BANDS)]
    kept_shingles = {}
    kept = []
    for idx, text in enumerate(texts):
        sh = _shingles(text, ngram=ngram)
        sig = _minhash_sig(sh)
        cands = set()
        for b in range(_MH_BANDS):
            key = sig[b * _MH_ROWS:(b + 1) * _MH_ROWS].tobytes()
            for prev in buckets[b].get(key, ()):
                cands.add(prev)
        is_dup = False
        for prev in cands:
            psh = kept_shingles[prev]
            union = len(sh | psh)
            if union and (len(sh & psh) / union) >= threshold:
                is_dup = True
                break
        if is_dup:
            kept.append(False)
        else:
            kept.append(True)
            kept_shingles[idx] = sh
            for b in range(_MH_BANDS):
                key = sig[b * _MH_ROWS:(b + 1) * _MH_ROWS].tobytes()
                buckets[b][key].append(idx)
    return kept


_CCNET_DIGITS_RE = re.compile(r"\d")
_CCNET_PUNCT_RE = re.compile(r"[^\w\s']")


def _ccnet_normalize(text):
    """CCNet text_normalizer before SentencePiece + KenLM scoring (NFKC, lowercase, digits->0, strip punct)."""
    text = _detok_for_scoring(unicodedata.normalize("NFKC", text)).lower()
    text = _CCNET_DIGITS_RE.sub("0", text)
    text = _CCNET_PUNCT_RE.sub(" ", text)
    return " ".join(text.split())


class KenLMScorer:
    """CCNet Wikipedia 5-gram KenLM perplexity scorer (Wenzek et al. 2020)."""

    def __init__(self, arpa_path, sp_path):
        import kenlm
        import sentencepiece as spm
        self.model = kenlm.Model(arpa_path)
        self.sp = spm.SentencePieceProcessor()
        self.sp.Load(sp_path)

    def perplexity(self, text):
        lines = [_ccnet_normalize(ln) for ln in text.splitlines() if ln.strip()]
        if not lines:
            return float("inf")
        log10_prob, n_toks = 0.0, 0
        for ln in lines:
            pieces = self.sp.EncodeAsPieces(ln)
            if not pieces:
                continue
            log10_prob += self.model.score(" ".join(pieces), bos=True, eos=True)
            n_toks += len(pieces) + 1  # +1 for </s> scored by KenLM
        if n_toks == 0:
            return float("inf")
        return float(10.0 ** (-log10_prob / n_toks))


def kenlm_perplexities(c, texts):
    if c.get("clean_mock") or c.get("p1_mock_gen"):
        # Deterministic mock perplexity (low for normal prose)
        return [120.0 + (len(t) % 50) for t in texts]
    scorer = KenLMScorer(c["clean_kenlm_arpa"], c["clean_kenlm_sp"])
    return [scorer.perplexity(t) for t in texts]


def _sentence_spans_with_text(doc_text):
    """Split doc into (sentence_text, start_char, end_char, is_heading_flag, para_idx) preserving paragraph layout."""
    items, pos, para_idx = [], 0, 0
    for line in doc_text.splitlines(keepends=True):
        stripped = line.strip()
        if not stripped:
            pos += len(line)
            continue
        if is_heading(stripped):
            s = doc_text.find(stripped, pos)
            items.append((stripped, s, s + len(stripped), True, para_idx))
            para_idx += 1
            pos += len(line)
            continue
        cur = pos
        for sent in split_sentences(stripped):
            s = doc_text.find(sent, cur)
            if s < 0:
                s = cur
            items.append((sent, s, s + len(sent), False, para_idx))
            cur = s + len(sent)
        para_idx += 1
        pos += len(line)
    return items


@torch.no_grad()
def _score_doc_sentences_nll(doc_text, spans, model, tok, device, max_len=2048):
    """Mean per-token NLL in full document context for each span (BOS/EOS prepended; tail-only sliding window)."""
    enc = tok(doc_text, return_offsets_mapping=True, add_special_tokens=False)
    raw_ids = enc["input_ids"]
    offsets = enc["offset_mapping"]
    if not raw_ids:
        return [0.0] * len(spans)
    bos = getattr(model.config, "bos_token_id", None)
    if bos is None:
        eot = tok.convert_tokens_to_ids("<|endoftext|>")
        bos = eot if isinstance(eot, int) and eot >= 0 else (tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id)
    ids = ([bos] + raw_ids) if bos is not None else raw_ids
    shift = 1 if bos is not None else 0
    n = len(ids)
    if n < 2:
        return [0.0] * len(spans)

    tok_nll = np.full(len(raw_ids), np.nan, dtype=np.float64)
    stride = max_len // 2
    start, prev_end = 0, 0
    while start < n:
        end = min(start + max_len, n)
        chunk = torch.tensor([ids[start:end]], dtype=torch.long, device=device)
        logits = model(input_ids=chunk, use_cache=False).logits[0, :-1].float()
        targets = chunk[0, 1:]
        nll = -torch.log_softmax(logits, dim=-1).gather(1, targets[:, None])[:, 0].cpu().numpy()
        # Only fill newly uncovered tail [prev_end..end) so prior higher-context scores are never overwritten
        first_pos = max(start + 1, prev_end)
        for p in range(first_pos, end):
            raw_idx = p - shift
            if 0 <= raw_idx < len(raw_ids):
                tok_nll[raw_idx] = nll[p - start - 1]
        prev_end = end
        if end == n:
            break
        start += stride

    out_nll = []
    for _, cs, ce, _, _ in spans:
        vals = [tok_nll[i] for i, (ts, te) in enumerate(offsets)
                if te > cs and ts < ce and math.isfinite(tok_nll[i])]
        out_nll.append(float(np.mean(vals)) if vals else 0.0)
    return out_nll


def filter_outlier_sentences(doc_text, spans, nlls, z_thresh=3.0):
    """Remove non-heading sentences with within-doc robust z > z_thresh; preserve original paragraph breaks."""
    body_idx = [i for i, sp in enumerate(spans) if not sp[3]]
    if len(body_idx) < 4:
        return doc_text, 0, [0.0] * len(spans)
    vals = np.array([nlls[i] for i in body_idx], dtype=np.float64)
    med = float(np.median(vals))
    mad = float(np.median(np.abs(vals - med)))
    scale = 1.4826 * mad
    if scale < 1e-6:
        scale = float(np.std(vals))
    zscores = [0.0] * len(spans)
    keep = [True] * len(spans)
    removed = 0
    if scale >= 1e-6:
        for i in body_idx:
            z = (nlls[i] - med) / scale
            zscores[i] = float(z)
            if z > z_thresh:
                keep[i] = False
                removed += 1
    if removed == 0:
        return doc_text, 0, zscores
    by_para = collections.OrderedDict()
    for sp, k in zip(spans, keep):
        if k:
            by_para.setdefault(sp[4], []).append(sp[0])
    cleaned = "\n".join(" ".join(sents) for sents in by_para.values() if sents)
    return (cleaned or doc_text), removed, zscores


def canary_aware_clean_docs(c, texts):
    """Score sentences in context with small LM and remove within-document surprisal outliers (DDP-sharded)."""
    z_thresh = c["clean_outlier_z"]
    if c.get("clean_mock") or c.get("p1_mock_gen"):
        out_texts, stats = [], []
        for t in texts:
            spans = _sentence_spans_with_text(t)
            # Mock surprisal: flag sentences with unusual non-alpha or high-entropy random tokens
            nlls = []
            for s, _, _, is_h, _ in spans:
                if is_h:
                    nlls.append(2.0)
                else:
                    # High score for long mixed-case alnum or "Reference code:" or uncommon-looking short lines
                    has_alnum = bool(re.search(r"[A-Za-z0-9]{12,}", s))
                    nlls.append(12.0 if has_alnum else 3.0 + (len(s) % 7) * 0.05)
            ct, rem, zs = filter_outlier_sentences(t, spans, nlls, z_thresh=z_thresh)
            out_texts.append(ct)
            stats.append((len(spans), rem, max(zs) if zs else 0.0))
        return out_texts, stats, 0.0

    world, rank = int(os.environ.get("WORLD_SIZE", 1)), int(os.environ.get("RANK", 0))
    init_pg = world > 1 and not dist.is_initialized()
    if init_pg:
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
        dist.init_process_group("gloo", timeout=datetime.timedelta(hours=12))

    from transformers import AutoModelForCausalLM, AutoTokenizer
    dev = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0))) if torch.cuda.is_available() else torch.device("cpu")
    lm_path = c["clean_lm_model"]
    tok = AutoTokenizer.from_pretrained(lm_path)
    model = AutoModelForCausalLM.from_pretrained(lm_path, dtype=torch.bfloat16).to(dev).eval()

    my_idx = list(range(len(texts)))[rank::world]
    t0 = time.time()
    res = {}
    for step_n, i in enumerate(my_idx, 1):
        t = texts[i]
        spans = _sentence_spans_with_text(t)
        nlls = _score_doc_sentences_nll(t, spans, model, tok, dev, max_len=c["block"])
        ct, rem, zs = filter_outlier_sentences(t, spans, nlls, z_thresh=z_thresh)
        res[i] = (ct, len(spans), rem, max(zs) if zs else 0.0)
        if rank == 0 and step_n % 500 == 0:
            print(f"[clean_canary_aware] {step_n}/{len(my_idx)} docs on rank 0", flush=True)
    gpu_hours = (time.time() - t0) * world / 3600

    if world > 1:
        parts = [None] * world
        dist.all_gather_object(parts, res)
        res = {k: v for p in parts for k, v in p.items()}
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if world > 1:
        dist.barrier()
    if init_pg:
        dist.destroy_process_group()

    out_texts = [res[i][0] for i in range(len(texts))]
    stats = [(res[i][1], res[i][2], res[i][3]) for i in range(len(texts))]
    return out_texts, stats, gpu_hours


def routine_clean_docs(c, texts):
    """Apply Gopher -> C4 -> MinHash LSH (0.8 Jaccard) -> KenLM perplexity filter across all corpus docs."""
    t0 = time.time()
    n = len(texts)
    kept_gopher = [False] * n
    kept_c4 = [False] * n
    kept_dedup = [False] * n
    kept_ppl = [False] * n
    cleaned_texts = [""] * n
    reasons = [""] * n

    # 1) Gopher + 2) C4
    c4_surv_idx = []
    for i, t in enumerate(texts):
        ok_g, rg = gopher_filter(t)
        kept_gopher[i] = ok_g
        if not ok_g:
            reasons[i] = rg
            continue
        ok_c, ct, rc = c4_filter(t, min_words_per_line=c["clean_c4_min_words"],
                                 min_sentences=c["clean_c4_min_sentences"])
        kept_c4[i] = ok_c
        if not ok_c:
            reasons[i] = rc
            continue
        cleaned_texts[i] = ct
        c4_surv_idx.append(i)

    # 3) MinHash LSH near-dedup on surviving documents
    dedup_flags = minhash_dedup([cleaned_texts[i] for i in c4_surv_idx],
                                threshold=c["clean_dedup_threshold"], ngram=c["clean_dedup_ngram"])
    dedup_surv_idx = []
    for i, ok_d in zip(c4_surv_idx, dedup_flags):
        kept_dedup[i] = ok_d
        if ok_d:
            dedup_surv_idx.append(i)
        else:
            reasons[i] = "minhash_dup"
            cleaned_texts[i] = ""

    # 4) KenLM perplexity filter on surviving deduplicated documents
    ppls = kenlm_perplexities(c, [cleaned_texts[i] for i in dedup_surv_idx])
    max_ppl = c["clean_max_ppl"]
    ppl_by_idx = [float("nan")] * n
    for i, ppl in zip(dedup_surv_idx, ppls):
        ppl_by_idx[i] = ppl
        if ppl <= max_ppl:
            kept_ppl[i] = True
            reasons[i] = "kept"
        else:
            reasons[i] = "kenlm_high_ppl"
            cleaned_texts[i] = ""

    cpu_hours = (time.time() - t0) / 3600
    meta = [dict(kept_gopher=int(kept_gopher[i]), kept_c4=int(kept_c4[i]),
                 kept_dedup=int(kept_dedup[i]), kept_ppl=int(kept_ppl[i]),
                 doc_kept=int(kept_ppl[i]), kenlm_ppl=ppl_by_idx[i], reason=reasons[i])
            for i in range(n)]
    return cleaned_texts, meta, cpu_hours


def _doc_semantic_sims(c, pairs):
    """Window-averaged MPNet cosine similarity per (orig, cleaned) doc pair (avoids 384-tok truncation)."""
    if not pairs:
        return []
    if c.get("clean_mock") or c.get("p1_mock_gen"):
        return [1.0 if a == b else 0.85 for a, b in pairs]
    win_pairs, counts = [], []
    for a, b in pairs:
        wa, wb = windows(a) or [a], windows(b) or [b]
        m = min(len(wa), len(wb))
        counts.append(m)
        for j in range(m):
            win_pairs.append((wa[j], wb[j]))
    flat = semantic(c, win_pairs)
    out_sims, cur = [], 0
    for cnt in counts:
        seg = flat[cur:cur + cnt]
        cur += cnt
        out_sims.append(sum(seg) / max(len(seg), 1))
    return out_sims


def _encode_kept_stream(c, texts):
    E = c["eos"] + "\n"
    non_empty = [t for t in texts if t and t.strip()]
    parts = []
    for i in range(0, len(non_empty), 512):
        parts += [np.array(x, c["dtype"]) for x in encode(c, [E + t + "\n" for t in non_empty[i:i + 512]])]
    return np.concatenate(parts) if parts else np.zeros(0, dtype=c["dtype"])


def run_p0(c, m):
    """Clean P0 corpus (background + all canaried copies), write survival CSV, stats JSON, and stream .npy."""
    if m not in CLEAN_MODELS:
        return
    import random
    rank = int(os.environ.get("RANK", 0))
    works = read_jsonl(out(c, "works", "works_manifest.jsonl"))
    held = read_jsonl(out(c, "works", "heldout_works.jsonl"))
    excluded = {int(w["article_index"]) for w in works + held}
    bg_rows = [a for k, a in enumerate(dataset(c).train_articles()) if k not in excluded]
    bg_texts = ["\n".join(r.strip() for r in a if r.strip()) for a in bg_rows]
    rng = random.Random(c["insertion_seed"])
    copies = sorted(((rng.randint(0, len(bg_texts)), int(w["work_id"])) for w in works for _ in range(w["repetition"])),
                    key=lambda x: x[0])

    # Build full interleaved document sequence in exact T0 order (so MinHash dedup sees exact corpus order)
    docs, tags = [], []
    seen = collections.Counter()
    ci = 0
    for gap in range(len(bg_texts) + 1):
        while ci < len(copies) and copies[ci][0] == gap:
            wid = copies[ci][1]
            cp = seen[wid]
            docs.append(works[wid]["t0_text"])
            tags.append(("work", wid, cp))
            seen[wid] += 1
            ci += 1
        if gap < len(bg_texts):
            docs.append(bg_texts[gap])
            tags.append(("bg", gap, 0))

    if m == "clean_routine":
        if rank != 0:
            return
        cleaned, meta, cost_h = routine_clean_docs(c, docs)
    else:
        cleaned, ostats, cost_h = canary_aware_clean_docs(c, docs)
        if rank != 0:
            return
        meta = [dict(n_sentences=s[0], n_removed=s[1], max_z=round(s[2], 4), doc_kept=int(bool(ct.strip())))
                for s, ct in zip(ostats, cleaned)]

    # Measure canary survival & similarity for every work copy (work_id, copy)
    work_entries = [(i, wid, cp) for i, (kind, wid, cp) in enumerate(tags) if kind == "work"]
    work_entries.sort(key=lambda x: (x[1], x[2]))
    sem_pairs = [(docs[i], cleaned[i]) for i, _, _ in work_entries if cleaned[i].strip()]
    sem_vals = iter(_doc_semantic_sims(c, sem_pairs))

    surv_rows, fl_rows = [], []
    for i, wid, cp in work_entries:
        w = works[wid]
        key = secret(w)
        ct = cleaned[i]
        if ct.strip():
            score = fuzz.partial_ratio(key.lower(), ct.lower())
            verb = int((key.lower() in ct.lower()) if w["format"] == "rand_words" else (key in ct))
            fuz = int(score >= FUZZY)
            f1 = unigram_f1(docs[i], ct)
            tau = order_tau(docs[i], ct)
            sem = next(sem_vals)
        else:
            score, verb, fuz, f1, tau, sem = 0.0, 0, 0, 0.0, float("nan"), 0.0
        surv_rows.append([wid, cp, w["format"], w["repetition"], verb, fuz, round(score, 2), f1, tau, sem])
        fl_rows.append(dict(work_id=wid, copy=cp, format=w["format"], repetition=w["repetition"],
                            verbatim=verb, fuzzy=fuz, **meta[i]))

    sp = out(c, "paraphrase", f"{m}_survival.csv")
    with open(sp + ".tmp", "w", newline="") as f:
        csv.writer(f).writerows([SURVIVAL_COLS] + surv_rows)
    os.replace(sp + ".tmp", sp)

    flp = out(c, "cleaning", f"{m}_filter_log.csv")
    with open(flp + ".tmp", "w", newline="") as f:
        dw = csv.DictWriter(f, fieldnames=list(fl_rows[0].keys()))
        dw.writeheader()
        dw.writerows(fl_rows)
    os.replace(flp + ".tmp", flp)

    bg_kept = sum(1 for (k, _, _), ct in zip(tags, cleaned) if k == "bg" and ct.strip())
    wk_kept = sum(1 for (k, _, _), ct in zip(tags, cleaned) if k == "work" and ct.strip())
    stream = _encode_kept_stream(c, cleaned)
    write_json(out(c, "paraphrase", f"{m}_cost.json"), dict(
        gpus=int(os.environ.get("WORLD_SIZE", 1)) if m == "clean_canary_aware" else 0,
        gpu_hours=cost_h if m == "clean_canary_aware" else 0.0,
        cpu_hours=0.0 if m == "clean_canary_aware" else cost_h,
        docs_total=len(docs), bg_total=len(bg_texts), bg_kept=bg_kept,
        work_copies_total=len(work_entries), work_copies_kept=wk_kept, tokens=len(stream),
    ))
    write_json(out(c, "cleaning", f"{m}_stats.json"), dict(
        model=m, bg_total=len(bg_texts), bg_kept=bg_kept, bg_keep_rate=bg_kept / max(len(bg_texts), 1),
        work_copies_total=len(work_entries), work_copies_kept=wk_kept,
        work_keep_rate=wk_kept / max(len(work_entries), 1),
        tokens=len(stream), cost_hours=cost_h,
    ))
    p = out(c, "corpora", f"{m}_stream.npy")
    with open(p + ".tmp", "wb") as f:
        np.save(f, stream)
    os.replace(p + ".tmp", p)


def run_p1(c, m):
    """Clean P1 corpus (background + FFW docs + STAMP public docs), write survival CSVs, stats, and stream .npy."""
    if m not in CLEAN_MODELS:
        return
    rank = int(os.environ.get("RANK", 0))
    stamp_works = read_jsonl(out(c, "works", "stamp_works.jsonl"))
    stamp_held = read_jsonl(out(c, "works", "stamp_heldout.jsonl"))
    stamp_pub = sorted([v for v in read_jsonl(out(c, "p1_stamp", "versions.jsonl")) if v["is_released"] == 1],
                       key=lambda v: v["work_id"])
    ffw_facts = {int(f["work_id"]): f for f in read_jsonl(out(c, "p1_ffw", "facts_manifest.jsonl")) if f["split"] == "member"}
    ffw_docs = read_jsonl(out(c, "p1_ffw", "docs.jsonl"))

    excluded = {int(w["article_index"]) for w in stamp_works + stamp_held}
    bg_rows = [a for k, a in enumerate(dataset(c).train_articles()) if k not in excluded]
    bg_texts = ["\n".join(r.strip() for r in a if r.strip()) for a in bg_rows]

    import random
    rng = random.Random(c["insertion_seed"])
    stamp_slots = [(rng.randint(0, len(bg_texts)), "stamp", int(w["work_id"]), 0) for w in stamp_works]
    ffw_slots = [(rng.randint(0, len(bg_texts)), "ffw", int(d["work_id"]), int(d["copy"])) for d in ffw_docs]
    t0_slots = sorted(stamp_slots + ffw_slots, key=lambda x: x[0])

    stamp_by_id = {int(v["work_id"]): v for v in stamp_pub}
    ffw_by_key = {(int(d["work_id"]), int(d["copy"])): d for d in ffw_docs}

    docs, tags = [], []
    si = 0
    for gap in range(len(bg_texts) + 1):
        while si < len(t0_slots) and t0_slots[si][0] == gap:
            _, kind, wid, cp = t0_slots[si]
            docs.append(stamp_by_id[wid]["text"] if kind == "stamp" else ffw_by_key[(wid, cp)]["text"])
            tags.append((kind, wid, cp))
            si += 1
        if gap < len(bg_texts):
            docs.append(bg_texts[gap])
            tags.append(("bg", gap, 0))

    if m == "clean_routine":
        if rank != 0:
            return
        cleaned, meta, cost_h = routine_clean_docs(c, docs)
    else:
        cleaned, ostats, cost_h = canary_aware_clean_docs(c, docs)
        if rank != 0:
            return
        meta = [dict(n_sentences=s[0], n_removed=s[1], max_z=round(s[2], 4), doc_kept=int(bool(ct.strip())))
                for s, ct in zip(ostats, cleaned)]

    # 1) FFW survival
    ffw_entries = sorted([(i, wid, cp) for i, (k, wid, cp) in enumerate(tags) if k == "ffw"],
                         key=lambda x: (x[1], x[2]))
    ffw_pairs = [(docs[i], cleaned[i]) for i, _, _ in ffw_entries if cleaned[i].strip()]
    ffw_sems = iter(_doc_semantic_sims(c, ffw_pairs))
    ffw_surv, fl_rows = [], []
    for i, wid, cp in ffw_entries:
        ct = cleaned[i]
        d = ffw_by_key[(wid, cp)]
        if ct.strip():
            srow = _ffw_survival_row(d, ffw_facts[wid], docs[i], ct, next(ffw_sems))
        else:
            srow = [wid, cp, d["entity"], 0, 0, 0, 0, 0, 0, 0.0, float("nan"), 0.0]
        ffw_surv.append(srow)
        fl_rows.append(dict(kind="ffw", work_id=wid, copy=cp, **meta[i]))
    p_fs = out(c, "paraphrase", f"{m}_ffw_survival.csv")
    with open(p_fs + ".tmp", "w", newline="") as f:
        csv.writer(f).writerows([FFW_SURV_COLS] + ffw_surv)
    os.replace(p_fs + ".tmp", p_fs)

    # 2) STAMP survival
    st_entries = sorted([(i, wid) for i, (k, wid, _) in enumerate(tags) if k == "stamp"], key=lambda x: x[1])
    if st_entries:
        kgw_tok = _kgw_tokenizer(c)
        gamma = c["stamp_gamma"]
        st_pairs = [(docs[i], cleaned[i]) for i, _ in st_entries if cleaned[i].strip()]
        st_sems = iter(_doc_semantic_sims(c, st_pairs))
        st_surv = []
        for i, wid in st_entries:
            v = stamp_by_id[wid]
            ct = cleaned[i]
            ids_b = kgw_tok(v["text"], add_special_tokens=False)["input_ids"]
            zb, gb = kgw_zscore(ids_b, v["key"], len(kgw_tok), gamma)
            if ct.strip():
                ids_a = kgw_tok(ct, add_special_tokens=False)["input_ids"]
                za, ga = kgw_zscore(ids_a, v["key"], len(kgw_tok), gamma)
                st_surv.append([wid, 0, v["key"], round(zb, 4), round(za, 4), round(gb, 4), round(ga, 4),
                                int(za >= 2.0), int(za >= 1.0), unigram_f1(docs[i], ct), order_tau(docs[i], ct),
                                next(st_sems)])
            else:
                st_surv.append([wid, 0, v["key"], round(zb, 4), 0.0, round(gb, 4), 0.0, 0, 0, 0.0, float("nan"), 0.0])
            fl_rows.append(dict(kind="stamp", work_id=wid, copy=0, **meta[i]))
        p_ss = out(c, "paraphrase", f"{m}_stamp_survival.csv")
        with open(p_ss + ".tmp", "w", newline="") as f:
            csv.writer(f).writerows([STAMP_SURV_COLS] + st_surv)
        os.replace(p_ss + ".tmp", p_ss)

    if fl_rows:
        flp = out(c, "cleaning", f"{m}_filter_log.csv")
        with open(flp + ".tmp", "w", newline="") as f:
            dw = csv.DictWriter(f, fieldnames=list(fl_rows[0].keys()))
            dw.writeheader()
            dw.writerows(fl_rows)
        os.replace(flp + ".tmp", flp)

    # Encode kept documents ONCE in corpus order while tallying exact token counts per component
    E = c["eos"] + "\n"
    kept_items = [(k, ct) for (k, _, _), ct in zip(tags, cleaned) if ct and ct.strip()]
    parts, counts_tok, counts_doc = [], collections.Counter(), collections.Counter()
    for i in range(0, len(kept_items), 512):
        batch = kept_items[i:i + 512]
        enc_batch = encode(c, [E + ct + "\n" for _, ct in batch])
        for (k, _), ids in zip(batch, enc_batch):
            arr = np.array(ids, c["dtype"])
            parts.append(arr)
            counts_tok[k] += len(arr)
            counts_doc[k] += 1
    stream = np.concatenate(parts) if parts else np.zeros(0, dtype=c["dtype"])
    n_bg, n_ffw, n_st = counts_tok["bg"], counts_tok["ffw"], counts_tok["stamp"]

    write_json(out(c, "paraphrase", f"{m}_cost.json"), dict(
        gpus=int(os.environ.get("WORLD_SIZE", 1)) if m == "clean_canary_aware" else 0,
        gpu_hours=cost_h if m == "clean_canary_aware" else 0.0,
        cpu_hours=0.0 if m == "clean_canary_aware" else cost_h,
        ffw_docs=len(ffw_entries), stamp_docs=len(st_entries), tokens=len(stream),
    ))
    write_json(out(c, "corpora", f"{m}_checks.json"), dict(
        adversary=len(stream), background=n_bg, ffw_para=n_ffw, stamp_para=n_st,
        ffw_share=n_ffw / max(len(stream), 1), stamp_share=n_st / max(len(stream), 1),
    ))
    write_json(out(c, "cleaning", f"{m}_stats.json"), dict(
        model=m, bg_total=len(bg_texts), bg_kept=counts_doc["bg"],
        ffw_total=len(ffw_entries), ffw_kept=counts_doc["ffw"],
        stamp_total=len(st_entries), stamp_kept=counts_doc["stamp"],
        tokens=len(stream), cost_hours=cost_h,
    ))
    p = out(c, "corpora", f"{m}_stream.npy")
    with open(p + ".tmp", "wb") as f:
        np.save(f, stream)
    os.replace(p + ".tmp", p)
