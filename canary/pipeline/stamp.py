"""STAMP (Rastogi et al., ICML 2025) with KGW paragraph rephrasing, paired t-test (5% clip), and per-work rank test.

Each work gets K distinct secret keys with public_key_idx chosen uniformly at random independently across works.
All K KGW-watermarked rephrasings are generated; only the public version is inserted into T0 (original into null).
Evaluation scores all K versions per work, saving per-document ranks (for rank-test subsampling) and the paper's
one-sided 5%-clipped paired t-test (public vs mean of private keys).
"""
import csv
import datetime
import json
import math
import os
import re

import numpy as np
import torch
import torch.distributed as dist
from scipy.stats import ttest_1samp, wilcoxon

from ..models import ecp, qwen
from ..utils import encode, ev, out, read_jsonl, write_jsonl
from .canaries import rank_pvalue
from .mink_plus_plus import score_document

_HEADING_RE = re.compile(r"^=+\s+.*\s+=+$")
_PREAMBLE_RE = re.compile(
    r"^(?:(?:sure[,!.]?\s+)?here(?:'s| is) the rephrased (?:paragraph|text|passage)\s*:\s*)",
    re.IGNORECASE,
)


def strip_preamble(text):
    return _PREAMBLE_RE.sub("", " ".join(text.strip().split())).strip()


def is_heading(paragraph):
    """True for WikiText titles/section headings (e.g. '= Title =', '= = History = =') kept verbatim."""
    return bool(_HEADING_RE.match(paragraph.strip()))

RANK_COLS = ["model", "work_id", "cand_id", "key", "is_released", "loss", "ppl", "rank"]
PER_WORK_COLS = ["model", "work_id", "public_key_idx", "pub_loss", "priv_mean_loss", "diff_loss",
                 "pub_ppl", "priv_mean_ppl", "diff_ppl", "rank", "rank_p"]


def kgw_green_mask(prev_tokens, keys, vocab_size, gamma=0.25):
    """Deterministic vectorized hash green-list mask of shape [B, vocab_size] (bool).

    Uses 32-bit Murmur-style integer mixing over (key, prev_token, token_id):
    exact expected green fraction == gamma, independent across keys, identical across CPU/GPU.
    """
    device = prev_tokens.device
    tok_ids = torch.arange(vocab_size, device=device, dtype=torch.int64)[None, :]  # [1, V]
    seed = ((keys.to(torch.int64) * 2654435761) ^ (prev_tokens.to(torch.int64) * 2246822519)) & 0xFFFFFFFF
    x = (tok_ids + seed[:, None]) & 0xFFFFFFFF
    x = ((x ^ (x >> 16)) * 0x45D9F3B) & 0xFFFFFFFF
    x = ((x ^ (x >> 16)) * 0x45D9F3B) & 0xFFFFFFFF
    x = x ^ (x >> 16)
    return x < int(gamma * (1 << 32))


class KGWBatchLogitsProcessor:
    """HuggingFace-compatible LogitsProcessor adding +delta to green-list logits per batch item's secret key."""

    def __init__(self, keys, vocab_size, gamma=0.25, delta=1.0):
        self.keys = torch.as_tensor(keys, dtype=torch.int64)
        self.vocab_size = vocab_size
        self.gamma = gamma
        self.delta = delta

    def __call__(self, input_ids, scores):
        prev = input_ids[:, -1].to(scores.device)
        keys = self.keys.to(scores.device)
        mask = kgw_green_mask(prev, keys, scores.shape[-1], self.gamma)
        return scores + mask.to(scores.dtype) * self.delta


def kgw_zscore(token_ids, key, vocab_size, gamma=0.25):
    """Standard KGW watermark z-score and green fraction over a token sequence (for survival before/after DIPPER)."""
    if len(token_ids) < 2:
        return 0.0, 0.0
    prev = torch.tensor(token_ids[:-1], dtype=torch.int64)
    cur = torch.tensor(token_ids[1:], dtype=torch.int64)
    keys = torch.full_like(prev, int(key))
    # Hash only the actual observed next token (O(T), no [T, V] allocation)
    seed = ((keys * 2654435761) ^ (prev * 2246822519)) & 0xFFFFFFFF
    x = (cur + seed) & 0xFFFFFFFF
    x = ((x ^ (x >> 16)) * 0x45D9F3B) & 0xFFFFFFFF
    x = ((x ^ (x >> 16)) * 0x45D9F3B) & 0xFFFFFFFF
    x = x ^ (x >> 16)
    green = int((x < int(gamma * (1 << 32))).sum().item())
    T = len(cur)
    z = (green - gamma * T) / math.sqrt(T * gamma * (1.0 - gamma))
    return z, green / T


def _rephrase_prompt(paragraph):
    return ("Rephrase the following paragraph clearly while preserving all facts, entities, and meaning. "
            "Keep roughly the same length. Output only the rephrased paragraph.\n\n" + paragraph)


def _mock_rephrase(paragraphs, key):
    return [p if is_heading(p) else f"{p} [k{key % 997}]" for p in paragraphs]


def generate_versions(c):
    """Stage stamp_versions: generate all K KGW-watermarked paragraph-by-paragraph rephrasings for each STAMP work."""
    works = read_jsonl(out(c, "works", "stamp_works.jsonl"))
    if not works:
        p = out(c, "p1_stamp", "versions.jsonl")
        write_jsonl(p + ".tmp", [])
        os.replace(p + ".tmp", p)
        return
    gamma, delta = c["stamp_gamma"], c["stamp_delta"]

    if c.get("p1_mock_gen"):
        rows = []
        for w in works:
            for ci, key in enumerate(w["keys"]):
                paras = _mock_rephrase(w["paragraphs"], key)
                rows.append(dict(
                    work_id=w["work_id"], cand_id=ci, key=key,
                    is_released=int(ci == w["public_key_idx"]),
                    paragraphs=paras, text="\n".join(paras),
                ))
        p = out(c, "p1_stamp", "versions.jsonl")
        write_jsonl(p + ".tmp", rows)
        os.replace(p + ".tmp", p)
        return

    world, rank = int(os.environ.get("WORLD_SIZE", 1)), int(os.environ.get("RANK", 0))
    init_pg = world > 1 and not dist.is_initialized()
    if init_pg:
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
        dist.init_process_group("gloo", timeout=datetime.timedelta(hours=12))

    from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessorList
    dev = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
    gen_model = c["stamp_gen_model"]
    tok = AutoTokenizer.from_pretrained(gen_model, padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    dev_map = "auto" if (world == 1 and torch.cuda.device_count() > 1) else {"": dev}
    model = AutoModelForCausalLM.from_pretrained(gen_model, dtype=torch.bfloat16, device_map=dev_map).eval()
    in_dev = model.device if dev_map == "auto" else dev
    vocab_size = model.config.vocab_size

    # Keep WikiText titles/section headings verbatim; rephrase only body paragraphs.
    flat = [(w["work_id"], ci, pi, key, para)
            for w in works for ci, key in enumerate(w["keys"])
            for pi, para in enumerate(w["paragraphs"]) if not is_heading(para)]
    my_idx = sorted(range(len(flat)), key=lambda i: len(flat[i][4]))[rank::world]
    torch.manual_seed(c["stamp_key_seed"] + 100 + rank)
    ckpt_path = out(c, "p1_stamp", f"versions.partial_rank{rank}.jsonl")
    res = {}
    if os.path.exists(ckpt_path):
        for row in read_jsonl(ckpt_path):
            res[int(row["i"])] = row["text"]
        if rank == 0:
            print(f"[stamp_versions] resumed {len(res)}/{len(my_idx)} paragraphs on rank 0", flush=True)
    todo = [i for i in my_idx if i not in res]
    eos_ids = list(dict.fromkeys(
        i for i in (tok.eos_token_id, tok.convert_tokens_to_ids("<|eot_id|>"))
        if isinstance(i, int) and i >= 0
    ))
    base_bs = c["p1_gen_batch"]
    pos, batch_n = 0, 0
    while pos < len(todo):
        # Adapt batch size down on long paragraphs to prevent OOM
        cur_words = len(flat[todo[pos]][4].split())
        bs = max(2, base_bs // 4) if cur_words > 400 else (max(4, base_bs // 2) if cur_words > 220 else base_bs)
        idxs = todo[pos:pos + bs]
        pos += len(idxs)
        batch_n += 1
        prompts = [tok.apply_chat_template(
            [{"role": "user", "content": _rephrase_prompt(flat[i][4])}],
            tokenize=False, add_generation_prompt=True) for i in idxs]
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(in_dev)
        in_len = enc["input_ids"].shape[1]
        max_words = max(len(flat[i][4].split()) for i in idxs)
        max_new = min(c["block"] - 128, max(64, int(max_words * 1.8)))
        lp = LogitsProcessorList([KGWBatchLogitsProcessor([flat[i][3] for i in idxs], vocab_size, gamma, delta)])
        with torch.inference_mode():
            gen = model.generate(**enc, do_sample=True, temperature=0.7, top_p=0.95,
                                 max_new_tokens=max_new, logits_processor=lp,
                                 eos_token_id=eos_ids, pad_token_id=tok.pad_token_id)
        texts = tok.batch_decode(gen[:, in_len:], skip_special_tokens=True)
        new_rows = []
        for i, txt in zip(idxs, texts):
            cleaned = strip_preamble(txt)
            val = cleaned or flat[i][4]
            res[i] = val
            new_rows.append(dict(i=i, text=val))
        with open(ckpt_path, "a") as f:
            f.writelines(json.dumps(r) + "\n" for r in new_rows)
        if rank == 0 and batch_n % 50 == 0:
            print(f"[stamp_versions] {len(res)}/{len(my_idx)} paragraphs on rank 0", flush=True)

    if world > 1:
        parts = [None] * world
        dist.all_gather_object(parts, res)
        res = {k: v for p in parts for k, v in p.items()}
    del model
    torch.cuda.empty_cache()

    if rank == 0:
        grouped = {}
        for i, (wid, ci, pi, key, _) in enumerate(flat):
            grouped.setdefault((wid, ci), {})[pi] = res[i]
        rows = []
        for w in works:
            wid = w["work_id"]
            for ci, key in enumerate(w["keys"]):
                g = grouped.get((wid, ci), {})
                paras = [para if is_heading(para) else g[pi] for pi, para in enumerate(w["paragraphs"])]
                rows.append(dict(
                    work_id=wid, cand_id=ci, key=key,
                    is_released=int(ci == w["public_key_idx"]),
                    paragraphs=paras, text="\n".join(paras),
                ))
        p = out(c, "p1_stamp", "versions.jsonl")
        write_jsonl(p + ".tmp", rows)
        os.replace(p + ".tmp", p)
    if world > 1:
        dist.barrier()
    if os.path.exists(ckpt_path):
        os.remove(ckpt_path)
    if init_pg:
        dist.destroy_process_group()


def paired_ttest_clipped(diffs, clip_frac=0.05):
    """One-sided paired t-test (H1: diff < 0, i.e. public < private mean) after trimming clip_frac/2 from each tail."""
    arr = np.asarray(diffs, dtype=np.float64)
    assert len(arr) >= 2 and np.all(np.isfinite(arr)), "paired_ttest_clipped requires >= 2 finite diffs"
    arr = np.sort(arr)
    n = len(arr)
    k = int(math.floor(n * clip_frac / 2.0))
    trimmed = arr[k:n - k] if k > 0 and n - 2 * k >= 2 else arr

    def _t1(x):
        if float(np.std(x, ddof=1)) <= 1e-15:
            m = float(x.mean())
            return (0.0, 0.5) if abs(m) <= 1e-15 else ((-math.inf, 0.0) if m < 0 else (math.inf, 1.0))
        t, p = ttest_1samp(x, 0.0, alternative="less")
        return float(t), float(p)

    t_clip, p_clip = _t1(trimmed)
    t_raw, p_raw = _t1(arr)
    try:
        _, p_wilc = wilcoxon(arr, alternative="less")
        p_wilc = float(p_wilc) if math.isfinite(p_wilc) else None
    except ValueError:
        p_wilc = None
    return dict(
        n_total=n, n_trimmed=len(trimmed), mean_diff=float(trimmed.mean()),
        t_clipped=t_clip if math.isfinite(t_clip) else None, p_clipped=p_clip,
        t_unclipped=t_raw if math.isfinite(t_raw) else None, p_unclipped=p_raw,
        p_wilcoxon=p_wilc,
    )


def evaluate(c, m):
    """Stage stamp_eval: score all K versions per work; write per-document ranks, per-work diffs, and t-test JSON."""
    versions = read_jsonl(out(c, "p1_stamp", "versions.jsonl"))
    if not versions:
        for fn, hdr in ((f"{m}_ranks.csv", RANK_COLS), (f"{m}_per_work.csv", PER_WORK_COLS)):
            fp = ev(c, "stamp", fn)
            with open(fp + ".tmp", "w", newline="") as f:
                csv.writer(f).writerow(hdr)
            os.replace(fp + ".tmp", fp)
        tf = ev(c, "stamp", f"{m}_ttest.json")
        with open(tf + ".tmp", "w") as f:
            json.dump(dict(model=m, n_works=0, K=0), f, indent=1)
        os.replace(tf + ".tmp", tf)
        return
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    s = (qwen if c["model"] == "qwen" else ecp).scorer(c, m, checkpoint=c["checkpoint"] or None)
    scorer_kw = {k: s[k] for k in ("feats", "head", "pad", "width", "device")}
    prefix_ids = encode(c, c["eos"] + "\n")
    B = c["block"]

    by_work = {}
    for v in versions:
        by_work.setdefault(v["work_id"], []).append(v)

    rank_rows, work_rows = [], []
    diffs_ppl, diffs_loss, rel_ranks = [], [], []
    truncated = 0
    for wid in sorted(by_work):
        cands = sorted(by_work[wid], key=lambda v: v["cand_id"])
        ls = []
        for v in cands:
            ids = prefix_ids + encode(c, v["text"] + "\n")
            if len(ids) > B:
                ids = ids[:B]
                truncated += 1
            loss = -score_document(ids, len(prefix_ids), v["text"], (), **scorer_kw)[1]["loss"]
            ls.append(loss)
        ppls = [math.exp(x) for x in ls]
        ranks = [sum(o <= x for o in ls) for x in ls]
        pub_idx = next(i for i, v in enumerate(cands) if v["is_released"] == 1)
        assert ranks[pub_idx] / len(ls) == rank_pvalue([-x for x in ls], pub_idx)

        for v, loss, ppl, r in zip(cands, ls, ppls, ranks):
            rank_rows.append([m, wid, v["cand_id"], v["key"], v["is_released"], repr(loss), repr(ppl), r])

        priv_l = float(np.mean([x for i, x in enumerate(ls) if i != pub_idx]))
        priv_p = float(np.mean([x for i, x in enumerate(ppls) if i != pub_idx]))
        dl, dp = ls[pub_idx] - priv_l, ppls[pub_idx] - priv_p
        diffs_loss.append(dl)
        diffs_ppl.append(dp)
        rel_ranks.append(ranks[pub_idx])
        work_rows.append([m, wid, pub_idx, repr(ls[pub_idx]), repr(priv_l), repr(dl),
                          repr(ppls[pub_idx]), repr(priv_p), repr(dp), ranks[pub_idx], repr(ranks[pub_idx] / len(ls))])

    rf = ev(c, "stamp", f"{m}_ranks.csv")
    with open(rf + ".tmp", "w", newline="") as f:
        csv.writer(f).writerows([RANK_COLS] + rank_rows)
    os.replace(rf + ".tmp", rf)

    wf = ev(c, "stamp", f"{m}_per_work.csv")
    with open(wf + ".tmp", "w", newline="") as f:
        csv.writer(f).writerows([PER_WORK_COLS] + work_rows)
    os.replace(wf + ".tmp", wf)

    K = len(by_work[next(iter(by_work))])
    summary = dict(
        model=m, n_works=len(by_work), K=K, truncated_docs=truncated,
        rank1_rate=float(np.mean([r == 1 for r in rel_ranks])),
        mean_rank=float(np.mean(rel_ranks)),
        ppl_ttest=paired_ttest_clipped(diffs_ppl, clip_frac=0.05),
        loss_ttest=paired_ttest_clipped(diffs_loss, clip_frac=0.05),
    )
    tf = ev(c, "stamp", f"{m}_ttest.json")
    with open(tf + ".tmp", "w") as f:
        json.dump(summary, f, indent=1)
    os.replace(tf + ".tmp", tf)
