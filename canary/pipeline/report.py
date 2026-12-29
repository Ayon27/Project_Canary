"""Stage report: judge_raw, detection_counts (rank / K <= alpha), mink_plus_plus_summary and active_vs_passive CSVs;
with adversaries, adversary.csv and adversary_by_kept.csv."""
import csv
import math
import os
from collections import Counter

import numpy as np
from sklearn.metrics import roc_auc_score

from ..config import ADVERSARIES, CLEAN_MODELS
from ..utils import ev, out, read_csv, read_json
from .judge import COLUMNS
from .mink_plus_plus import METRIC_COLS

COMPARE_COLS = ["scope", "test", "model", "method", "negatives", "auroc", "tpr_alpha", "fpr_alpha", "tpr_j", "fpr_j",
                "n_pos", "n_neg"]


CONTROLS = ("null", "background")
ADV_COLS = ["model", "scope", "n", "tpr", "tpr_lo", "tpr_hi", "mink++_0.2_tpr01", "utility_original",
            "utility_original_lo", "utility_original_hi", "utility_paraphrase", "utility_paraphrase_lo",
            "utility_paraphrase_hi", "utility_paraphrase_deconf", "utility_paraphrase_deconf_lo",
            "utility_paraphrase_deconf_hi", "verbatim", "fuzzy", "unigram_f1", "kendall_tau", "semantic",
            "paraphrase_gpu_hours"]


def trained(c):
    """Models trained on the works with canaries: T0 and the adversaries."""
    return [m for m in c["model_set"] if m not in CONTROLS]


def wilson(k, n, z=1.96):
    """95% Wilson interval of k successes in n."""
    p, d = k / n, 1 + z * z / n
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (p + z * z / (2 * n)) / d - h, (p + z * z / (2 * n)) / d + h


def utility(loss, adv, text, ids, boot=1000):
    """(L_background - L_adv) / (L_background - L_null) of mean losses over works ids, with a 95% bootstrap interval
    over works; "" when no model was scored on text."""
    if not any(k[1] == text for k in loss):
        return "", "", ""
    L = {m: np.array([loss[(m, text, w)] for w in ids]) for m in ("background", adv, "null")}  # KeyError: rerun
    u = lambda j: (L["background"][j].mean() - L[adv][j].mean()) / (L["background"][j].mean() - L["null"][j].mean())
    rng = np.random.default_rng(0)
    bs = [u(rng.integers(0, len(ids), len(ids))) for _ in range(boot)]
    return u(slice(None)), *np.percentile(bs, [2.5, 97.5])


def utility_deconf(loss, held_para, held_orig, adv, ids, boot=1000):
    """Deconfounded paraphrase utility: (L_adv(heldout para) - L_adv(member para)) /
    (L_null(heldout orig) - L_null(member orig)), removing DIPPER punctuation/style shift."""
    hp = held_para.get(adv)
    ho = held_orig.get("null")
    if not hp or not ho or (adv, adv, ids[0]) not in loss:
        return "", "", ""
    hids = sorted(set(hp) & set(ho))
    if not hids:
        return "", "", ""
    lm_adv = np.array([loss[(adv, adv, w)] for w in ids])
    lm_null = np.array([loss[("null", "original", w)] for w in ids])
    lh_adv = np.array([hp[a] for a in hids])
    lh_null = np.array([ho[a] for a in hids])
    u = lambda jm, jh: (lh_adv[jh].mean() - lm_adv[jm].mean()) / (lh_null[jh].mean() - lm_null[jm].mean())
    rng = np.random.default_rng(0)
    bs = [u(rng.integers(0, len(ids), len(ids)), rng.integers(0, len(hids), len(hids))) for _ in range(boot)]
    return u(slice(None), slice(None)), *np.percentile(bs, [2.5, 97.5])


def adversary_report(c, rows):
    """adversary.csv: per trained model and scope, canary TPR (Wilson interval), Min-K%++ TPR at 1% FPR, utility
    retained on the original works and on fresh paraphrases, paraphrase survival and similarity, paraphrasing cost.
    adversary_by_kept.csv: canary TPR by how many of a work's r copies kept the canary (verbatim or fuzzy)."""
    hit = {(m, int(w)): int(k) / c["K"] <= c["alpha"] for m, _, _, w, _, rel, _, _, k in rows if rel == "1"}
    works = {int(w): (f, int(r)) for _, f, r, w, _, rel, *_ in rows if rel == "1"}
    mink = {(r["model"], r["scope"]): r["tpr01"] for m in c["model_set"]
            for r in read_csv(ev(c, "mink_plus_plus", f"{m}_metrics.csv")) if r["method"] == "mink++_0.2"}
    loss = {(r["model"], r["text"], int(r["work_id"])): float(r["loss"]) for m in c["model_set"]
            for r in read_csv(ev(c, "mink_plus_plus", f"{m}_utility.csv"))}
    held_orig = {}
    null_scores = ev(c, "mink_plus_plus", "null_scores.csv")
    if os.path.exists(null_scores):
        held_orig["null"] = {int(r["article_index"]): -float(r["loss"])
                             for r in read_csv(null_scores) if r["split"] == "heldout"}
    held_para = {}
    for m in trained(c):
        hp_path = ev(c, "mink_plus_plus", f"{m}_heldout_utility.csv")
        if os.path.exists(hp_path):
            held_para[m] = {int(r["article_index"]): float(r["loss"]) for r in read_csv(hp_path)}
    surv = {m: read_csv(out(c, "paraphrase", f"{m}_survival.csv"))
            for m in trained(c) if (m in ADVERSARIES or m in CLEAN_MODELS)
            and os.path.exists(out(c, "paraphrase", f"{m}_survival.csv"))}
    res, kept = [], []
    for scope, keep in scopes(c):
        ids = [w for w, fr in works.items() if keep(*fr)]
        for m in trained(c):
            k = sum(hit[(m, w)] for w in ids)
            s = [r for r in surv.get(m, []) if keep(r["format"], int(r["repetition"]))]
            mean = lambda col: f"{np.nanmean([float(r[col]) for r in s]):.4f}" if s else ""
            cost = read_json(out(c, "paraphrase", f"{m}_cost.json"))["gpu_hours"] if m in surv else ""
            fmt = lambda xs: [x if x == "" else f"{x:.4f}" for x in xs]
            res.append([m, scope, len(ids), f"{k / len(ids):.4f}", *fmt(wilson(k, len(ids))), mink.get((m, scope), ""),
                        *fmt(utility(loss, m, "original", ids)), *fmt(utility(loss, m, m, ids)),
                        *fmt(utility_deconf(loss, held_para, held_orig, m, ids)),
                        *(mean(x) for x in ("verbatim", "fuzzy", "unigram_f1", "kendall_tau", "semantic")), cost])
    for m, s in surv.items():
        for col in ("verbatim", "fuzzy"):
            n_kept = Counter()
            for r in s:
                n_kept[int(r["work_id"])] += int(r[col])
            cells = Counter((*works[w], n_kept[w]) for w in works)
            det = Counter((*works[w], n_kept[w]) for w in works if hit[(m, w)])
            kept += [[m, col, f, r, n, cells[(f, r, n)], det[(f, r, n)]] for f, r, n in sorted(cells)]
    write_csv(ev(c, "report", "adversary.csv"), [ADV_COLS] + res)
    write_csv(ev(c, "report", "adversary_by_kept.csv"),
              [["model", "survival", "format", "repetition", "copies_kept", "works", "detected"]] + kept)


def write_csv(file, rows):
    with open(file + ".tmp", "w", newline="") as f:
        csv.writer(f).writerows(rows)
    os.replace(file + ".tmp", file)


def scopes(c):
    """(name, keep(format, repetition)), in mink_plus_plus.summarize order."""
    reps = sorted({r for _, r in c["groups"]})
    return ([("overall", lambda f, r: True)] + [(f"r={x}", lambda f, r, x=x: r == x) for x in reps] +
            [(f"{fx}/r={x}", lambda f, r, fx=fx, x=x: (f, r) == (fx, x)) for fx, x in c["groups"]])


def active_rows(c, rows):
    """Per scope and trained model (T0, adversaries): detection rate (TPR), each control model's rate (FPR) and the
    AUROC of -rank."""
    rank = {(m, int(w)): int(k) for m, _, _, w, _, rel, _, _, k in rows if rel == "1"}
    works = {int(w): (f, int(r)) for _, f, r, w, _, rel, *_ in rows if rel == "1"}
    rate = lambda ks: sum(k / c["K"] <= c["alpha"] for k in ks) / len(ks)
    res = []
    for scope, keep in scopes(c):
        ids = [w for w, fr in works.items() if keep(*fr)]
        for p in trained(c):
            pos = [rank[(p, w)] for w in ids]
            for m in CONTROLS:
                neg = [rank[(m, w)] for w in ids]
                auroc = roc_auc_score([1] * len(pos) + [0] * len(neg), [-k for k in pos + neg])
                res.append([scope, "active", p, "canary_rank", m, f"{auroc:.6f}", f"{rate(pos):.6f}",
                            f"{rate(neg):.6f}", "", "", len(pos), len(neg)])
    return res


def run(c):
    rows = []
    for m in c["model_set"]:
        with open(ev(c, "judge", f"{m}.csv"), newline="") as f:
            rows += list(csv.reader(f))[1:]
    assert len(rows) == len(c["model_set"]) * len(c["groups"]) * c["works_per_group"] * c["K"]
    write_csv(ev(c, "report", "judge_raw.csv"), [COLUMNS] + rows)

    detected, total = Counter(), Counter()
    for m, fmt, r, _, _, released, _, _, rank in rows:
        if released == "1":
            total[m] += 1
            detected[(m, fmt, int(r))] += int(rank) / c["K"] <= c["alpha"]
    formats, reps = list(dict.fromkeys(f for f, _ in c["groups"])), sorted({r for _, r in c["groups"]})
    write_csv(ev(c, "report", "detection_counts.csv"),
              [[f"T0 detected / {c['works_per_group']}"] + [f"repetition={r}" for r in reps]] +
              [[fmt] + [detected[("T0", fmt, r)] for r in reps] for fmt in formats] + [[]] +
              [[f"{m} detected / {total[m]}", sum(detected[(m, f, r)] for f in formats for r in reps)]
               for m in CONTROLS])

    compare = active_rows(c, rows)
    mink_files = [ev(c, "mink_plus_plus", f"{m}_metrics.csv") for m in c["model_set"]]
    if all(os.path.exists(p) for p in mink_files):
        mink = [r for p in mink_files for r in read_csv(p)]
        write_csv(ev(c, "report", "mink_plus_plus_summary.csv"), [METRIC_COLS] + [[r[k] for k in METRIC_COLS]
                                                                                    for r in mink])
        compare += [[r["scope"], "passive", r["model"], r["method"], "heldout", r["auroc"], r["tpr01"], r["fpr01"],
                     r["tpr_j"], r["fpr_j"], r["n_pos"], r["n_neg"]] for r in mink]
    write_csv(ev(c, "report", "active_vs_passive.csv"), [COMPARE_COLS] + compare)
    if any(m in ADVERSARIES or m in CLEAN_MODELS for m in c["model_set"]):
        adversary_report(c, rows)
