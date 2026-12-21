"""Paths, I/O, tokenizer, early stopping and plots."""
import csv
import functools
import glob
import io
import json
import math
import os
import time

from .config import DATA_DIR


def out(c, *parts):
    """Path under the run folder c["out"]; creates parent folders."""
    p = os.path.join(c["out"], *parts)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p


def ev(c, *parts):
    """Evaluation output path: under eval_<checkpoint>/ when c["checkpoint"] is set, else the run folder."""
    return out(c, *([f"eval_{c['checkpoint']}"] if c.get("checkpoint") else []), *parts)


def write_json(file, obj):
    with open(file, "w") as f:
        json.dump(obj, f, indent=1)


def read_json(file):
    with open(file) as f:
        return json.load(f)


def write_jsonl(file, rows):
    with open(file, "w") as f:
        f.writelines(json.dumps(r, sort_keys=True) + "\n" for r in rows)


def read_jsonl(file):
    with open(file) as f:
        return [json.loads(line) for line in f]


def read_csv(file):
    """Rows as dicts, without a partly written last line."""
    with open(file, newline="") as f:
        text = f.read()
    return list(csv.DictReader(io.StringIO(text[:text.rfind("\n") + 1])))


def append_csv(path, cols, row):
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        if new:
            w.writeheader()
        w.writerow(row)


def truncate_csv(path, cols, start):
    """Keep rows whose first column is below start."""
    if os.path.exists(path):
        rows = [r for r in read_csv(path) if int(float(r[cols[0]])) < start]
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)


@functools.cache
def tokenizer(name):
    from transformers import AutoTokenizer
    try:
        return AutoTokenizer.from_pretrained(name, cache_dir=DATA_DIR)
    except OSError:
        snaps = sorted(glob.glob(os.path.join(DATA_DIR, "models--" + name.replace("/", "--"), "snapshots", "*")))
        if not snaps:
            raise
        return AutoTokenizer.from_pretrained(snaps[-1], local_files_only=True)


def encode(c, texts):
    return tokenizer(c["tokenizer"])(texts, add_special_tokens=False)["input_ids"]


def early_stopper(c, m):
    """stop(epoch), or None if off: true if no validation ppl in (epoch - patience, epoch] beat the best by min_delta.
    Reads the leader's eval_log.csv (waiting for its epoch), so all models stop together."""
    if not c.get("early_stop_patience"):
        return None
    d = out(c, "models", c["early_stop_leader"], "")
    log, train_log, done = d + "eval_log.csv", d + "train_log.csv", d + "train_done.json"

    def stop(epoch):
        t0 = time.time()
        while not os.path.exists(log) or not any(float(r["epoch"]) >= epoch for r in read_csv(log)):
            active = max(t0, os.path.getmtime(train_log) if os.path.exists(train_log) else 0)
            if os.path.exists(done) or time.time() - active > c["early_stop_wait"]:
                raise RuntimeError(f"{log} has no row for epoch {epoch} and the leader is not training")
            time.sleep(30)
        best, last = math.inf, -math.inf
        for r in read_csv(log):
            e, ppl = float(r["epoch"]), float(r["validation_ppl"])
            if e <= epoch and ppl < best * (1 - c["early_stop_min_delta"]):
                best, last = ppl, e
        return last <= epoch - c["early_stop_patience"]

    return stop


def plot_curves(run_dir, ax_loss, ax_ppl, title):
    """Loss and perplexity vs. epoch for every eval_log.csv under run_dir; the best checkpoint is marked."""
    num = lambda rows, k: [float(r[k]) if r.get(k) not in (None, "") else math.nan for r in rows]
    x = "epoch"
    for i, ev in enumerate(sorted(glob.glob(os.path.join(run_dir, "**", "eval_log.csv"), recursive=True))):
        d, color = os.path.dirname(ev), f"C{i}"
        rel = os.path.relpath(d, run_dir)
        label = os.path.basename(run_dir) if rel == "." else rel.removeprefix("models/")
        tr, evr = read_csv(os.path.join(d, "train_log.csv")), read_csv(ev)
        if not evr:
            continue
        x = "epoch" if "epoch" in evr[0] else next(iter(evr[0]))
        ppl = num(evr, "validation_ppl")
        val_loss = num(evr, "validation_loss") if "validation_loss" in evr[0] else [math.log(p) for p in ppl]
        ax_loss.plot(num(tr, x), num(tr, "train_loss"), color=color, lw=1, alpha=0.7, label=f"{label} train")
        ax_loss.plot(num(evr, x), val_loss, color=color, ls="--", label=f"{label} validation")
        ax_ppl.plot(num(evr, x), ppl, color=color, label=f"{label} validation")
        if "test_ppl" in evr[0]:
            ax_ppl.plot(num(evr, x), num(evr, "test_ppl"), color=color, ls=":", label=f"{label} test")
        b = min(range(len(ppl)), key=lambda j: ppl[j] if math.isfinite(ppl[j]) else math.inf)
        bx = num(evr, x)[b]
        ax_ppl.plot([bx], [ppl[b]], "o", color=color, label=f"{label} best: {ppl[b]:.2f} at {bx:.2f}")
        for ax in (ax_loss, ax_ppl):
            ax.axvline(bx, color=color, ls=":", lw=0.8)
    for ax, name in ((ax_loss, "loss"), (ax_ppl, "perplexity")):
        ax.set(xlabel=x, ylabel=name, title=f"{title}: {name}")
        ax.grid(True, ls="--", alpha=0.5)
        ax.legend(fontsize=7)
    ax_ppl.set_yscale("log")


def pyplot():
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def plot_run(c):
    """<run>/training_curves.png."""
    plt = pyplot()
    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 5))
    plot_curves(c["out"], a, b, os.path.basename(c["out"]))
    fig.tight_layout()
    fig.savefig(out(c, "training_curves.png"), dpi=150)
    plt.close(fig)
