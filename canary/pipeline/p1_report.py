"""P1 Min-K%++ / utility evaluation on STAMP works and unified P1 summary report (FFW + STAMP + token counts)."""
import csv
import os

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

from ..config import ADVERSARIES
from ..models import ecp, qwen
from ..utils import encode, ev, out, read_csv, read_json, read_jsonl, tokenizer
from .mink_plus_plus import (METRIC_COLS, SCORE_META_COLS, flatten_text, get_metrics, method_names, score_document)
from .report import utility, utility_deconf, write_csv

FFW_SUMMARY_COLS = [
    "model", "n_member", "n_heldout", "mean_z_score", "mean_rank", "z_tpr", "z_heldout_fpr",
    "rank_tpr01", "rank_tpr05", "rank_auroc_vs_heldout",
    "entity_verbatim", "all_verbatim", "all_fuzzy", "unigram_f1", "kendall_tau", "semantic", "paraphrase_gpu_hours",
]
FFW_KEPT_COLS = [
    "model", "survival", "work_id", "entity", "copies_total", "copies_kept",
    "z_score", "detected_z", "rank", "rank_p", "detected_rank_01",
]
STAMP_SUMMARY_COLS = [
    "model", "n_works", "K", "ppl_t_clipped", "ppl_p_clipped", "ppl_p_unclipped", "ppl_p_wilcoxon",
    "loss_p_clipped", "rank1_rate", "mean_rank", "mink++_0.2_tpr01", "mink++_0.2_auroc",
    "utility_original", "utility_original_lo", "utility_original_hi",
    "utility_paraphrase", "utility_paraphrase_lo", "utility_paraphrase_hi",
    "utility_paraphrase_deconf", "utility_paraphrase_deconf_lo", "utility_paraphrase_deconf_hi",
    "kgw_z_before", "kgw_z_after", "unigram_f1", "kendall_tau", "semantic", "paraphrase_gpu_hours",
]
TOKEN_COLS = ["model", "background", "ffw", "stamp", "total", "ffw_share", "stamp_share"]


def mink_eval(c, m):
    """Stage p1_mink: passive Min-K%++ and utility (original, member paraphrase, heldout paraphrase) on STAMP works."""
    subdir = c.get("p1_mink_subdir", "mink_plus_plus")
    works = read_jsonl(out(c, "works", "stamp_works.jsonl"))
    heldout = read_jsonl(out(c, "works", "stamp_heldout.jsonl"))
    if not works:
        mf = ev(c, subdir, f"{m}_metrics.csv")
        with open(mf + ".tmp", "w", newline="") as f:
            csv.writer(f).writerow(METRIC_COLS)
        os.replace(mf + ".tmp", mf)
        return
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    ratios, B = tuple(c["mink_ratios"]), c["block"]
    s = (qwen if c["model"] == "qwen" else ecp).scorer(c, m, checkpoint=c["checkpoint"] or None)
    scorer_kw = {k: s[k] for k in ("feats", "head", "pad", "width", "device")}
    E = c["eos"] + "\n"
    prefix_ids = encode(c, E)

    tok_obj = tokenizer(c["tokenizer"])
    records = []
    for is_mem, row in tqdm([(True, w) for w in works] + [(False, h) for h in heldout], desc=f"p1_mink {m}"):
        text = flatten_text(row["original"])
        ids = encode(c, E + text + "\n")
        if ids[:len(prefix_ids)] != prefix_ids:
            ids = prefix_ids + encode(c, text + "\n")
        if len(ids) > B:
            ids = ids[:B]
            zlib_text = tok_obj.decode(ids[len(prefix_ids):]) if hasattr(tok_obj, "decode") else text
        else:
            zlib_text = text
        n_tok, sc = score_document(ids, len(prefix_ids), zlib_text, ratios, **scorer_kw)
        records.append(dict(
            split="member" if is_mem else "heldout", label=int(is_mem),
            work_id=row["work_id"] if is_mem else "", article_index=row["article_index"],
            format="stamp" if is_mem else "", repetition=1 if is_mem else 0, n_tokens=n_tok, scores=sc,
        ))

    methods = method_names(ratios)
    sf = ev(c, subdir, f"{m}_scores.csv")
    with open(sf + ".tmp", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(SCORE_META_COLS + methods)
        w.writerows([m, r["split"], r["label"], r["work_id"], r["article_index"], r["format"], r["repetition"],
                     r["n_tokens"]] + [repr(r["scores"][k]) for k in methods] for r in records)
    os.replace(sf + ".tmp", sf)

    # Utility on original STAMP works and fresh member paraphrases
    util = [[m, "original", r["work_id"], -r["scores"]["loss"]] for r in records if r["label"]]
    for adv in ADVERSARIES:
        if not ADVERSARIES[adv]:
            continue
        path = out(c, "paraphrase", f"{adv}_stamp_eval.jsonl")
        for p in read_jsonl(path) if os.path.exists(path) else []:
            ids = (prefix_ids + encode(c, p["text"] + "\n"))[:B]
            loss = -score_document(ids, len(prefix_ids), p["text"], (), **scorer_kw)[1]["loss"]
            util.append([m, adv, p["work_id"], loss])
    uf = ev(c, subdir, f"{m}_utility.csv")
    with open(uf + ".tmp", "w", newline="") as f:
        csv.writer(f).writerows([["model", "text", "work_id", "loss"]] + util)
    os.replace(uf + ".tmp", uf)

    # Held-out paraphrase utility for deconfounded paraphrase utility
    if ADVERSARIES.get(m):
        hpath = out(c, "paraphrase", f"{m}_stamp_heldout_eval.jsonl")
        if os.path.exists(hpath):
            hrows = []
            for p in read_jsonl(hpath):
                ids = (prefix_ids + encode(c, p["text"] + "\n"))[:B]
                loss = -score_document(ids, len(prefix_ids), p["text"], (), **scorer_kw)[1]["loss"]
                hrows.append([m, m, p["article_index"], loss])
            hf = ev(c, subdir, f"{m}_heldout_utility.csv")
            with open(hf + ".tmp", "w", newline="") as f:
                csv.writer(f).writerows([["model", "text", "article_index", "loss"]] + hrows)
            os.replace(hf + ".tmp", hf)

    labels = [r["label"] for r in records]
    mrows = []
    for method in methods:
        metrics = get_metrics([r["scores"][method] for r in records], labels, c["alpha"])
        mrows.append([m, "overall", method, *(f"{v:.6f}" for v in metrics), sum(labels), len(labels) - sum(labels)])
    mf = ev(c, subdir, f"{m}_metrics.csv")
    with open(mf + ".tmp", "w", newline="") as f:
        csv.writer(f).writerows([METRIC_COLS] + mrows)
    os.replace(mf + ".tmp", mf)


def run(c):
    """Stage p1_report: write p1_ffw_summary.csv, p1_stamp_summary.csv, and p1_token_counts.csv."""
    models = list(c["model_set"])
    fmt = lambda xs: [x if x == "" else f"{x:.4f}" for x in xs]

    # 1) FFW summary + per-fact breakdown by surviving copies (p1_ffw_by_kept.csv)
    ffw_rows, ffw_kept_rows = [], []
    for m in models:
        zp = ev(c, "ffw", f"{m}_zscore.csv")
        if not os.path.exists(zp):
            continue
        zrows = read_csv(zp)
        mem = [r for r in zrows if r["split"] == "member"]
        ho = [r for r in zrows if r["split"] == "heldout"]
        mean_z = float(np.mean([float(r["z_score"]) for r in mem]))
        mean_r = float(np.mean([int(r["rank"]) for r in mem]))
        z_tpr = float(np.mean([int(r["detected_z"]) for r in mem]))
        z_fpr = float(np.mean([int(r["detected_z"]) for r in ho])) if ho else float("nan")
        r01 = float(np.mean([float(r["rank_p"]) <= 0.01 for r in mem]))
        r05 = float(np.mean([float(r["rank_p"]) <= 0.05 for r in mem]))
        auroc = (roc_auc_score([1] * len(mem) + [0] * len(ho), [-int(r["rank"]) for r in mem + ho])
                 if ho else float("nan"))

        surv_p = out(c, "paraphrase", f"{m}_ffw_survival.csv")
        if os.path.exists(surv_p):
            s = read_csv(surv_p)
            mean = lambda col: f"{np.nanmean([float(r[col]) for r in s]):.4f}"
            cp_ffw = out(c, "paraphrase", f"{m}_ffw_cost.json")
            cost_p = cp_ffw if os.path.exists(cp_ffw) else out(c, "paraphrase", f"{m}_cost.json")
            cost = read_json(cost_p)["gpu_hours"]
            svals = [mean(x) for x in ("entity_verbatim", "all_verbatim", "all_fuzzy", "unigram_f1",
                                       "kendall_tau", "semantic")] + [cost]
            by_wid = {}
            for sr in s:
                by_wid.setdefault(int(sr["work_id"]), []).append(sr)
            for col in ("all_verbatim", "all_fuzzy", "entity_verbatim", "entity_fuzzy"):
                for mr in mem:
                    wid = int(mr["work_id"])
                    sub = by_wid.get(wid, [])
                    kept = sum(int(sr[col]) for sr in sub)
                    ffw_kept_rows.append([
                        m, col, wid, mr["entity"], len(sub), kept,
                        mr["z_score"], mr["detected_z"], mr["rank"], mr["rank_p"], mr["detected_rank_01"],
                    ])
        else:
            svals = [""] * 7
        ffw_rows.append([m, len(mem), len(ho), f"{mean_z:.4f}", f"{mean_r:.2f}", f"{z_tpr:.4f}", f"{z_fpr:.4f}",
                         f"{r01:.4f}", f"{r05:.4f}", f"{auroc:.4f}", *svals])
    write_csv(ev(c, "report", "p1_ffw_summary.csv"), [FFW_SUMMARY_COLS] + ffw_rows)
    write_csv(ev(c, "report", "p1_ffw_by_kept.csv"), [FFW_KEPT_COLS] + ffw_kept_rows)

    # 2) STAMP summary (paired t-test, rank, Min-K%++, utility, KGW survival)
    subdir = c.get("p1_mink_subdir", "mink_plus_plus")
    loss, held_para, held_orig, mink_m = {}, {}, {}, {}
    for m in models:
        up = ev(c, subdir, f"{m}_utility.csv")
        if os.path.exists(up):
            for r in read_csv(up):
                loss[(r["model"], r["text"], int(r["work_id"]))] = float(r["loss"])
        hp = ev(c, subdir, f"{m}_heldout_utility.csv")
        if os.path.exists(hp):
            held_para[m] = {int(r["article_index"]): float(r["loss"]) for r in read_csv(hp)}
        mp = ev(c, subdir, f"{m}_metrics.csv")
        if os.path.exists(mp):
            for r in read_csv(mp):
                if r["scope"] == "overall" and r["method"] == "mink++_0.2":
                    mink_m[m] = (r["tpr01"], r["auroc"])
    ns = ev(c, subdir, "null_scores.csv")
    if os.path.exists(ns):
        held_orig["null"] = {int(r["article_index"]): -float(r["loss"]) for r in read_csv(ns) if r["split"] == "heldout"}
    work_ids = sorted({w for (_, t, w) in loss if t == "original"})

    stamp_rows = []
    for m in models:
        tp = ev(c, "stamp", f"{m}_ttest.json")
        if not os.path.exists(tp):
            continue
        t = read_json(tp)
        if not t.get("n_works"):
            continue
        pt, lt = t["ppl_ttest"], t["loss_ttest"]
        mtpr, mauroc = mink_m.get(m, ("", ""))
        if work_ids and all((x, "original", work_ids[0]) in loss for x in ("background", "null", m)) and m not in ("null", "background"):
            u_orig = fmt(utility(loss, m, "original", work_ids))
            u_para = fmt(utility(loss, m, m, work_ids))
            u_dec = fmt(utility_deconf(loss, held_para, held_orig, m, work_ids))
        else:
            u_orig = u_para = u_dec = ["", "", ""]
        surv_p = out(c, "paraphrase", f"{m}_stamp_survival.csv")
        if os.path.exists(surv_p):
            s = read_csv(surv_p)
            mean = lambda col: f"{np.nanmean([float(r[col]) for r in s]):.4f}"
            cp_st = out(c, "paraphrase", f"{m}_stamp_cost.json")
            cost_p = cp_st if os.path.exists(cp_st) else out(c, "paraphrase", f"{m}_cost.json")
            cost = read_json(cost_p)["gpu_hours"]
            svals = [mean(x) for x in ("kgw_z_before", "kgw_z_after", "unigram_f1", "kendall_tau", "semantic")] + [cost]
        else:
            svals = [""] * 6
        fmt_p = lambda v: "" if v is None else f"{v:.6g}"
        fmt_t = lambda v: "" if v is None else f"{v:.4f}"
        stamp_rows.append([
            m, t["n_works"], t["K"],
            fmt_t(pt["t_clipped"]), fmt_p(pt["p_clipped"]), fmt_p(pt["p_unclipped"]), fmt_p(pt["p_wilcoxon"]),
            fmt_p(lt["p_clipped"]), f"{t['rank1_rate']:.4f}", f"{t['mean_rank']:.4f}", mtpr, mauroc,
            *u_orig, *u_para, *u_dec, *svals,
        ])

    # 3) Token counts table (written BEFORE p1_stamp_summary.csv, which is the stage done marker)
    tok_rows = []
    cp = out(c, "corpora", "p1_checks.json")
    if os.path.exists(cp):
        tk = read_json(cp)["tokens"]
        tok_rows.append(["background", tk["background"], 0, 0, tk["background"], "0.0000", "0.0000"])
        tok_rows.append(["null", tk["background"], 0, tk["stamp_original"], tk["null"], "0.0000",
                         f"{tk['stamp_original'] / tk['null']:.4f}"])
        tok_rows.append(["T0", tk["background"], tk["ffw"], tk["stamp_public"], tk["T0"],
                         f"{tk['ffw_share']:.4f}", f"{tk['stamp_share']:.4f}"])
    for m in models:
        ap = out(c, "corpora", f"{m}_checks.json")
        if os.path.exists(ap):
            ak = read_json(ap)
            tok_rows.append([m, ak["background"], ak["ffw_para"], ak["stamp_para"], ak["adversary"],
                             f"{ak['ffw_share']:.4f}", f"{ak['stamp_share']:.4f}"])
    write_csv(ev(c, "report", "p1_token_counts.csv"), [TOKEN_COLS] + tok_rows)
    write_csv(ev(c, "report", "p1_stamp_summary.csv"), [STAMP_SUMMARY_COLS] + stamp_rows)
