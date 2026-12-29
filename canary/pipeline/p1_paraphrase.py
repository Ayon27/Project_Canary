"""Stage p1_paraphrase: DIPPER paraphrasing of FFW docs, STAMP public docs, and STAMP utility eval docs,
with per-copy survival CSVs indexed by (work_id, copy) and GPU-hour cost tracking."""
import csv
import datetime
import os
import re
import time

import torch
import torch.distributed as dist
from rapidfuzz import fuzz

from ..config import ADVERSARIES
from ..utils import out, read_jsonl, tokenizer, write_json, write_jsonl
from .paraphrase import FUZZY, dipper, order_tau, semantic, unigram_f1, windows
from .stamp import kgw_zscore

FFW_SURV_COLS = ["work_id", "copy", "entity", "entity_verbatim", "entity_fuzzy", "attrs_verbatim", "attrs_fuzzy",
                 "all_verbatim", "all_fuzzy", "unigram_f1", "kendall_tau", "semantic"]
STAMP_SURV_COLS = ["work_id", "copy", "key", "kgw_z_before", "kgw_z_after", "kgw_green_before", "kgw_green_after",
                   "verbatim", "fuzzy", "unigram_f1", "kendall_tau", "semantic"]


def _word_match(needle, text):
    """Case-insensitive whole-word match so short words ('cod', 'eel', 'oman', 'sage') don't match substrings."""
    return bool(re.search(rf"\b{re.escape(needle.lower())}\b", text.lower()))


def _fuzzy_term_match(needle, text, thresh=FUZZY):
    """Word/n-gram fuzzy match (avoids partial_ratio matching 3-letter words inside unrelated longer words)."""
    n_toks = re.findall(r"\w+", needle.lower())
    t_toks = re.findall(r"\w+", text.lower())
    if not n_toks or not t_toks:
        return False
    w = len(n_toks)
    if w == 1:
        target = n_toks[0]
        if len(target) <= 3:
            return target in t_toks
        return any(fuzz.ratio(target, tok) >= thresh for tok in t_toks)
    needle_s = " ".join(n_toks)
    return any(fuzz.ratio(needle_s, " ".join(t_toks[i:i + w])) >= thresh for i in range(max(1, len(t_toks) - w + 1)))


def _ffw_survival_row(doc, fact, src_text, para_text, sem_val):
    ent = fact["entity"]
    attrs = fact["released"]["attrs"]
    ent_v = int(_word_match(ent, para_text))
    ent_f = int(_fuzzy_term_match(ent, para_text))
    av = sum(int(_word_match(v, para_text)) for v in attrs.values())
    af = sum(int(_fuzzy_term_match(v, para_text)) for v in attrs.values())
    return [
        doc["work_id"], doc["copy"], ent, ent_v, ent_f, av, af,
        int(ent_v == 1 and av == 4), int(ent_f == 1 and af == 4),
        unigram_f1(src_text, para_text), order_tau(src_text, para_text), sem_val,
    ]


def _kgw_tokenizer(c):
    if c.get("p1_mock_gen"):
        return tokenizer(c["tokenizer"])
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(c["stamp_gen_model"])


def run(c, m):
    """Paraphrase FFW docs, STAMP public docs, STAMP original works (utility), and STAMP held-out works (deconf utility)."""
    if not ADVERSARIES.get(m):
        return
    world, rank = int(os.environ.get("WORLD_SIZE", 1)), int(os.environ.get("RANK", 0))
    init_pg = world > 1 and not dist.is_initialized()
    if init_pg:
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
        dist.init_process_group("gloo", timeout=datetime.timedelta(hours=12))

    facts_by_id = {int(f["work_id"]): f for f in read_jsonl(out(c, "p1_ffw", "facts_manifest.jsonl")) if f["split"] == "member"}
    ffw_docs = read_jsonl(out(c, "p1_ffw", "docs.jsonl"))
    stamp_works = read_jsonl(out(c, "works", "stamp_works.jsonl"))
    stamp_heldout = read_jsonl(out(c, "works", "stamp_heldout.jsonl"))
    stamp_pub = sorted([v for v in read_jsonl(out(c, "p1_stamp", "versions.jsonl")) if v["is_released"] == 1],
                       key=lambda v: v["work_id"])

    n_f, n_sp, n_so, n_sh = len(ffw_docs), len(stamp_pub), len(stamp_works), len(stamp_heldout)
    train_src = [windows(d["text"]) for d in ffw_docs] + [windows(v["text"]) for v in stamp_pub]
    eval_src = [windows(w["original"]) for w in stamp_works] + [windows(h["original"]) for h in stamp_heldout]

    t0 = time.time()
    if c.get("p1_mock_gen"):
        train_para = [[w for w in ws] for ws in train_src]
    else:
        lex, order = ADVERSARIES[m]
        train_para = dipper(c, lex, order, train_src, c["paraphrase_seed"])
    gpu_hours = (time.time() - t0) * world / 3600

    # Fresh DIPPER paraphrase of original member + held-out STAMP works with a new seed (eval-only utility)
    t1 = time.time()
    if not eval_src:
        eval_para = []
    elif c.get("p1_mock_gen"):
        eval_para = [[w for w in ws] for ws in eval_src]
    else:
        eval_para = dipper(c, lex, order, eval_src, c["paraphrase_seed"] + 1)
    eval_gpu_hours = (time.time() - t1) * world / 3600

    if rank == 0:
        s_f, p_f = train_src[:n_f], train_para[:n_f]
        s_sp, p_sp = train_src[n_f:], train_para[n_f:]
        p_so, p_sh = eval_para[:n_so], eval_para[n_so:]

        if c.get("p1_mock_gen"):
            sims_f = [1.0] * sum(map(len, s_f))
            sims_sp = [1.0] * sum(map(len, s_sp))
        else:
            sims_f = semantic(c, [(a, b) for s, p in zip(s_f, p_f) for a, b in zip(s, p)]) if s_f else []
            sims_sp = semantic(c, [(a, b) for s, p in zip(s_sp, p_sp) for a, b in zip(s, p)]) if s_sp else []

        # 1) FFW per-copy survival
        ffw_texts = [" ".join(p).strip() or d["text"] for d, p in zip(ffw_docs, p_f)]
        ffw_surv, cur = [], 0
        for d, s, pt in zip(ffw_docs, s_f, ffw_texts):
            seg = sims_f[cur:cur + len(s)]
            cur += len(s)
            ffw_surv.append(_ffw_survival_row(d, facts_by_id[int(d["work_id"])], " ".join(s), pt, sum(seg) / max(len(seg), 1)))
        p_fs = out(c, "paraphrase", f"{m}_ffw_survival.csv")
        with open(p_fs + ".tmp", "w", newline="") as f:
            csv.writer(f).writerows([FFW_SURV_COLS] + ffw_surv)
        os.replace(p_fs + ".tmp", p_fs)

        # 2) STAMP per-copy KGW survival (measured in generator's tokenizer!)
        stamp_texts, stamp_surv = [], []
        if stamp_pub:
            kgw_tok = _kgw_tokenizer(c)
            gamma = c["stamp_gamma"]
            stamp_texts = [" ".join(p).strip() or v["text"] for v, p in zip(stamp_pub, p_sp)]
            cur = 0
            for v, s, pt in zip(stamp_pub, s_sp, stamp_texts):
                seg = sims_sp[cur:cur + len(s)]
                cur += len(s)
                src_t = " ".join(s)
                ids_b = kgw_tok(v["text"], add_special_tokens=False)["input_ids"]
                ids_a = kgw_tok(pt, add_special_tokens=False)["input_ids"]
                zb, gb = kgw_zscore(ids_b, v["key"], len(kgw_tok), gamma)
                za, ga = kgw_zscore(ids_a, v["key"], len(kgw_tok), gamma)
                stamp_surv.append([
                    v["work_id"], 0, v["key"], round(zb, 4), round(za, 4), round(gb, 4), round(ga, 4),
                    int(za >= 2.0), int(za >= 1.0), unigram_f1(src_t, pt), order_tau(src_t, pt), sum(seg) / max(len(seg), 1),
                ])
            p_ss = out(c, "paraphrase", f"{m}_stamp_survival.csv")
            with open(p_ss + ".tmp", "w", newline="") as f:
                csv.writer(f).writerows([STAMP_SURV_COLS] + stamp_surv)
            os.replace(p_ss + ".tmp", p_ss)

        write_json(out(c, "paraphrase", f"{m}_cost.json"), dict(
            gpus=world, gpu_hours=gpu_hours, eval_gpu_hours=eval_gpu_hours, ffw_docs=n_f, stamp_docs=n_sp,
            windows=sum(map(len, train_src)), eval_windows=sum(map(len, eval_src)),
            diversity=ADVERSARIES[m], seed=c["paraphrase_seed"], eval_seed=c["paraphrase_seed"] + 1, dipper=c["dipper"],
        ))
        write_jsonl(out(c, "paraphrase", f"{m}_stamp_eval.jsonl"),
                    [dict(work_id=w["work_id"], text=" ".join(p).strip() or w["original"])
                     for w, p in zip(stamp_works, p_so)])
        write_jsonl(out(c, "paraphrase", f"{m}_stamp_heldout_eval.jsonl"),
                    [dict(article_index=h["article_index"], text=" ".join(p).strip() or h["original"])
                     for h, p in zip(stamp_heldout, p_sh)])
        write_jsonl(out(c, "paraphrase", f"{m}_ffw.jsonl"),
                    [dict(work_id=d["work_id"], copy=d["copy"], entity=d["entity"], text=t)
                     for d, t in zip(ffw_docs, ffw_texts)])
        p_done = out(c, "paraphrase", f"{m}_stamp.jsonl")
        write_jsonl(p_done + ".tmp",
                    [dict(work_id=v["work_id"], copy=0, key=v["key"], text=t) for v, t in zip(stamp_pub, stamp_texts)])
        os.replace(p_done + ".tmp", p_done)  # written last: marks stage done
    if world > 1:
        dist.barrier()
    if init_pg:
        dist.destroy_process_group()
