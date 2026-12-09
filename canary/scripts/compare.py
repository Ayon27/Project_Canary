"""python -m canary.scripts.compare <runs...>: active_vs_passive.csv, roc.png, by_repetition.png and
training_curves_<dataset>.png in $OUTPUT_DIR/comparison."""
import argparse
import os

from sklearn.metrics import roc_curve

from ..config import MODELS, OUTPUT_ROOT
from ..pipeline.report import COMPARE_COLS, write_csv
from ..utils import plot_curves, pyplot, read_csv, read_jsonl

HEADLINE = ("loss", "zlib", "mink_0.2", "mink++_0.2")


def passive_methods(rows):
    """Headline methods plus the best by overall T0 AUROC."""
    t0 = [r for r in rows if r["test"] == "passive" and r["model"] == "T0" and r["scope"] == "overall"]
    best = max(t0, key=lambda r: float(r["auroc"]))["method"] if t0 else None
    return list(HEADLINE) + ([best] if best and best not in HEADLINE else [])


def roc_panel(ax, run, methods):
    judge = [r for m in MODELS for r in read_csv(f"{run}/judge/{m}.csv") if r["is_released"] == "1"]
    pos = [-int(r["rank"]) for r in judge if r["model"] == "T0"]
    for m in MODELS[1:]:
        neg = [-int(r["rank"]) for r in judge if r["model"] == m]
        fpr, tpr, _ = roc_curve([1] * len(pos) + [0] * len(neg), pos + neg)
        ax.plot(fpr, tpr, "k" + ("-" if m == "null" else "--"), lw=2, label=f"active vs. {m}")
    scores = read_csv(f"{run}/mink_plus_plus/T0_scores.csv")
    for meth in methods:
        fpr, tpr, _ = roc_curve([int(r["label"]) for r in scores], [float(r[meth]) for r in scores])
        ax.plot(fpr, tpr, lw=1, label=f"passive {meth}")
    ax.plot([0, 1], [0, 1], color="gray", lw=0.5)
    ax.set(xscale="log", xlim=(1e-3, 1), xlabel="FPR", ylabel="TPR", title=os.path.basename(run))
    ax.legend(fontsize=7)


def series(rows, test, method, negatives, k):
    """(repetition, T0 value of column k)."""
    return [(int(r["scope"][2:]), float(r[k])) for r in rows if r["scope"].startswith("r=") and r["model"] == "T0"
            and (r["test"], r["method"], r["negatives"]) == (test, method, negatives)]


def repetition_panels(ax_tpr, ax_auc, rows, methods, name):
    for ax, k in ((ax_tpr, "tpr_alpha"), (ax_auc, "auroc")):
        for m in MODELS[1:]:
            style = "-o" if m == "null" else "--o"
            ax.plot(*zip(*series(rows, "active", "canary_rank", m, k)), "k" + style, label=f"active vs. {m}")
            if k == "tpr_alpha":
                ax.plot(*zip(*series(rows, "active", "canary_rank", m, "fpr_alpha")), style, color="gray",
                        label=f"active FPR on {m}")
        for meth in methods:
            ax.plot(*zip(*series(rows, "passive", meth, "heldout", k)), "-o", ms=3, label=f"passive {meth}")
        ax.set(xlabel="repetition", ylabel=k, title=name, ylim=(-0.02, 1.02))
        ax.grid(True, ls="--", alpha=0.5)
    ax_tpr.legend(fontsize=7)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+", help="run names under $OUTPUT_DIR")
    runs = [os.path.join(OUTPUT_ROOT, r) for r in p.parse_args().runs]
    d = os.path.join(OUTPUT_ROOT, "comparison")
    os.makedirs(d, exist_ok=True)
    rows = {r: read_csv(f"{r}/report/active_vs_passive.csv") for r in runs}
    write_csv(f"{d}/active_vs_passive.csv", [["run"] + COMPARE_COLS] +
              [[os.path.basename(r)] + [x[k] for k in COMPARE_COLS] for r in runs for x in rows[r]])

    plt = pyplot()
    fig, axes = plt.subplots(1, len(runs), figsize=(5 * len(runs), 4.5), squeeze=False)
    for ax, r in zip(axes[0], runs):
        roc_panel(ax, r, passive_methods(rows[r]))
    fig.tight_layout()
    fig.savefig(f"{d}/roc.png", dpi=150)

    fig, axes = plt.subplots(2, len(runs), figsize=(5 * len(runs), 8), squeeze=False)
    for j, r in enumerate(runs):
        repetition_panels(axes[0, j], axes[1, j], rows[r], passive_methods(rows[r]), os.path.basename(r))
    fig.tight_layout()
    fig.savefig(f"{d}/by_repetition.png", dpi=150)

    by_dataset = {}
    for r in runs:
        by_dataset.setdefault(read_jsonl(f"{r}/run_config.jsonl")[-1]["config"]["dataset"], []).append(r)
    for ds, rs in by_dataset.items():
        fig, axes = plt.subplots(len(rs), 2, figsize=(14, 5 * len(rs)), squeeze=False)
        for (a, b), r in zip(axes, rs):
            plot_curves(r, a, b, os.path.basename(r))
        fig.tight_layout()
        fig.savefig(f"{d}/training_curves_{ds}.png", dpi=150)
    plt.close("all")
    print(f"wrote {d}")


if __name__ == "__main__":
    main()
