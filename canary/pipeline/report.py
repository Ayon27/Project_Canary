"""Stage report: judge_raw, detection_counts (rank / K <= alpha), mink_plus_plus_summary and active_vs_passive CSVs."""
import csv
import os
from collections import Counter

from sklearn.metrics import roc_auc_score

from ..config import MODELS
from ..utils import out, read_csv
from .judge import COLUMNS
from .mink_plus_plus import METRIC_COLS

COMPARE_COLS = ["scope", "test", "model", "method", "negatives", "auroc", "tpr_alpha", "fpr_alpha", "tpr_j", "fpr_j",
                "n_pos", "n_neg"]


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
    """Per scope: T0 detection rate (TPR), each control model's rate (FPR) and the AUROC of -rank."""
    rank = {(m, int(w)): int(k) for m, _, _, w, _, rel, _, _, k in rows if rel == "1"}
    works = {int(w): (f, int(r)) for _, f, r, w, _, rel, *_ in rows if rel == "1"}
    rate = lambda ks: sum(k / c["K"] <= c["alpha"] for k in ks) / len(ks)
    res = []
    for scope, keep in scopes(c):
        ids = [w for w, fr in works.items() if keep(*fr)]
        pos = [rank[("T0", w)] for w in ids]
        for m in MODELS[1:]:
            neg = [rank[(m, w)] for w in ids]
            auroc = roc_auc_score([1] * len(pos) + [0] * len(neg), [-k for k in pos + neg])
            res.append([scope, "active", "T0", "canary_rank", m, f"{auroc:.6f}", f"{rate(pos):.6f}",
                        f"{rate(neg):.6f}", "", "", len(pos), len(neg)])
    return res


def run(c):
    rows = []
    for m in MODELS:
        with open(out(c, "judge", f"{m}.csv"), newline="") as f:
            rows += list(csv.reader(f))[1:]
    assert len(rows) == len(MODELS) * len(c["groups"]) * c["works_per_group"] * c["K"]
    write_csv(out(c, "report", "judge_raw.csv"), [COLUMNS] + rows)

    detected, total = Counter(), Counter()
    for m, fmt, r, _, _, released, _, _, rank in rows:
        if released == "1":
            total[m] += 1
            detected[(m, fmt, int(r))] += int(rank) / c["K"] <= c["alpha"]
    formats, reps = list(dict.fromkeys(f for f, _ in c["groups"])), sorted({r for _, r in c["groups"]})
    write_csv(out(c, "report", "detection_counts.csv"),
              [[f"T0 detected / {c['works_per_group']}"] + [f"repetition={r}" for r in reps]] +
              [[fmt] + [detected[("T0", fmt, r)] for r in reps] for fmt in formats] + [[]] +
              [[f"{m} detected / {total[m]}", sum(detected[(m, f, r)] for f in formats for r in reps)]
               for m in MODELS[1:]])

    compare = active_rows(c, rows)
    mink_files = [out(c, "mink_plus_plus", f"{m}_metrics.csv") for m in MODELS]
    if all(os.path.exists(p) for p in mink_files):
        mink = [r for p in mink_files for r in read_csv(p)]
        write_csv(out(c, "report", "mink_plus_plus_summary.csv"), [METRIC_COLS] + [[r[k] for k in METRIC_COLS]
                                                                                    for r in mink])
        compare += [[r["scope"], "passive", r["model"], r["method"], "heldout", r["auroc"], r["tpr01"], r["fpr01"],
                     r["tpr_j"], r["fpr_j"], r["n_pos"], r["n_neg"]] for r in mink]
    write_csv(out(c, "report", "active_vs_passive.csv"), [COMPARE_COLS] + compare)
