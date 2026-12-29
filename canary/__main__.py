"""Run experiment stages; every config key is a flag. Outputs go to $OUTPUT_DIR/<name>; done stages are skipped
unless --force. Use torchrun for the train and paraphrase stages only.

    python -m canary qwen_wikitext --name qwen_wikitext_5ep
    torchrun --standalone --nproc_per_node=2 -m canary ecp_pg19 train --models T0 --name ecp_pg19_es
    torchrun --standalone --nproc_per_node=4 -m canary qwen_wikitext_adv paraphrase --models adv_light  # also torchrun
"""
import argparse
import ast
import json
import os
import subprocess
import sys
import time

import numpy as np

from .config import ADVERSARIES, CLEAN_MODELS, EXPERIMENTS, MODELS, OUTPUT_ROOT, ROOT
from .data import prepare_ecp_eval
from .models import ecp, qwen
from .pipeline import (cleaning, combined, corpora, ffw, judge, mink_plus_plus, p1_corpora, p1_paraphrase,
                       p1_report, p1_works, paraphrase, report, stamp, works)
from .utils import early_stopper, ev, out, plot_run, read_json


def train(c, m=None):
    if c["model"] == "qwen":
        return qwen.train(c, m)
    if "K" not in c:  # plain pretraining
        d = c["data_dir"]
        return ecp.train(c, np.memmap(f"{d}/train.uint16.bin", np.uint16, mode="r"), d, c["out"],
                         sha=read_json(f"{d}/train.manifest.json")["sha256"])
    stream = out(c, "corpora", f"{m}_stream.npy")
    ecp.train(c, np.load(stream, mmap_mode="r"), out(c, "eval_data"),
              out(c, "models", m), prepare=lambda: prepare_ecp_eval(c), stop=early_stopper(c, m))
    if (int(os.environ.get("RANK", 0)) == 0
            and os.path.exists(out(c, "models", m, "train_done.json"))
            and os.path.exists(out(c, "models", m, "best.pt"))
            and os.path.isfile(stream)
            and not os.path.islink(stream)
            and not os.path.islink(os.path.dirname(stream))):
        os.remove(stream)


def stages(c):
    """name: (function, per model, done marker or None to always run)."""
    if "K" not in c:
        return {"train": (train, False, None),
                "eval": (ecp.evaluate, False, lambda m: out(c, "best.pt.eval_fp32.json")),
                "plot": (plot_run, False, None)}
    train_done = lambda m: out(c, "models", m, "config.json" if c["model"] == "qwen" else "train_done.json")
    dipper_adv = lambda path: lambda m: path(m) if ADVERSARIES.get(m) else c["out"]
    clean_done = lambda m: out(c, "corpora", f"{m}_stream.npy") if m in CLEAN_MODELS else c["out"]
    if c.get("combined"):
        def _combined_report(cfg):
            report.run(cfg)
            p1_report.run(cfg)

        return {
            "corpora": (combined.run_corpora, False, lambda m: out(c, "corpora", "T0_stream.npy")),
            "adversary": (combined.adversary, True, dipper_adv(lambda m: out(c, "corpora", f"{m}_stream.npy"))),
            "train": (train, True, train_done),
            "judge": (judge.run, True, lambda m: ev(c, "judge", f"{m}.csv")),
            "mink_plus_plus": (mink_plus_plus.run, True, lambda m: ev(c, "mink_plus_plus", f"{m}_metrics.csv")),
            "heldout_utility": (mink_plus_plus.heldout_utility, True,
                                dipper_adv(lambda m: ev(c, "mink_plus_plus", f"{m}_heldout_utility.csv"))),
            "ffw_eval": (ffw.evaluate, True, lambda m: ev(c, "ffw", f"{m}_zscore.csv")),
            "stamp_eval": (stamp.evaluate, True, lambda m: ev(c, "stamp", f"{m}_ttest.json")),
            "p1_mink": (p1_report.mink_eval, True,
                        lambda m: ev(c, c.get("p1_mink_subdir", "stamp_mink"), f"{m}_metrics.csv")),
            "report": (_combined_report, False, lambda m: ev(c, "report", "p1_stamp_summary.csv")),
            "plot": (plot_run, False, None),
        }
    if c.get("p1"):
        return {
            "p1_works": (p1_works.run, False, lambda m: out(c, "works", "stamp_works.jsonl")),
            "ffw_facts": (ffw.generate_facts, False, lambda m: out(c, "p1_ffw", "facts_manifest.jsonl")),
            "ffw_docs": (ffw.generate_docs, False, lambda m: out(c, "p1_ffw", "docs.jsonl")),
            "stamp_versions": (stamp.generate_versions, False, lambda m: out(c, "p1_stamp", "versions.jsonl")),
            "corpora": (p1_corpora.run, False, lambda m: out(c, "corpora", "T0_stream.npy")),
            "paraphrase": (p1_paraphrase.run, True, dipper_adv(lambda m: out(c, "paraphrase", f"{m}_stamp.jsonl"))),
            "adversary": (p1_corpora.adversary, True, dipper_adv(lambda m: out(c, "corpora", f"{m}_stream.npy"))),
            "clean": (cleaning.run_p1, True, clean_done),
            "train": (train, True, train_done),
            "ffw_eval": (ffw.evaluate, True, lambda m: ev(c, "ffw", f"{m}_zscore.csv")),
            "stamp_eval": (stamp.evaluate, True, lambda m: ev(c, "stamp", f"{m}_ttest.json")),
            "mink_plus_plus": (p1_report.mink_eval, True, lambda m: ev(c, "mink_plus_plus", f"{m}_metrics.csv")),
            "report": (p1_report.run, False, lambda m: ev(c, "report", "p1_stamp_summary.csv")),
            "plot": (plot_run, False, None),
        }
    report_done = lambda m: (ev(c, "report", "adversary_by_kept.csv")
                             if set(c["model_set"]) & (set(ADVERSARIES) | set(CLEAN_MODELS))
                             else ev(c, "report", "mink_plus_plus_summary.csv")
                             if all(os.path.exists(ev(c, "mink_plus_plus", f"{x}_metrics.csv")) for x in c["model_set"])
                             else ev(c, "report", "detection_counts.csv"))
    adv = lambda path: lambda m: out(c, *path(m)) if m in ADVERSARIES else c["out"]  # other models: nothing to do
    return {"works": (works.run, False, lambda m: out(c, "works", "works_manifest.jsonl")),
            "corpora": (corpora.run, False, lambda m: out(c, "corpora", "T0_stream.npy")),
            "paraphrase": (paraphrase.run, True, adv(lambda m: ("paraphrase", f"{m}.jsonl"))),
            "paraphrase_heldout": (paraphrase.run_heldout, True,
                                   dipper_adv(lambda m: out(c, "paraphrase", f"{m}_heldout_eval.jsonl"))),
            "adversary": (corpora.adversary, True, adv(lambda m: ("corpora", f"{m}_stream.npy"))),
            "clean": (cleaning.run_p0, True, clean_done),
            "train": (train, True, train_done),
            "judge": (judge.run, True, lambda m: ev(c, "judge", f"{m}.csv")),
            "mink_plus_plus": (mink_plus_plus.run, True, lambda m: ev(c, "mink_plus_plus", f"{m}_metrics.csv")),
            "heldout_utility": (mink_plus_plus.heldout_utility, True,
                                dipper_adv(lambda m: ev(c, "mink_plus_plus", f"{m}_heldout_utility.csv"))),
            "report": (report.run, False, report_done),
            "plot": (plot_run, False, None)}


def parse_args():
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("experiment", choices=EXPERIMENTS)
    exp = pre.parse_known_args()[0].experiment
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("experiment", choices=EXPERIMENTS)
    ap.add_argument("stages", nargs="*", help="default: all")
    models = EXPERIMENTS[exp].get("model_set", MODELS)
    ap.add_argument("--models", nargs="+", choices=models, default=list(models))
    ap.add_argument("--name", default=exp, help="output folder under output/")
    ap.add_argument("--force", action="store_true", help="rerun even if the output exists")
    g = ap.add_argument_group(f"{exp} config")
    for k, v in EXPERIMENTS[exp].items():
        if k not in ("model", "dataset"):
            typ = type(v) if isinstance(v, (int, float, str)) and not isinstance(v, bool) else ast.literal_eval
            g.add_argument(f"--{k}", type=typ, default=v, help=f"default: {v}")
    a = ap.parse_args()
    c = {k: getattr(a, k, v) for k, v in EXPERIMENTS[exp].items()}
    return a, dict(c, out=os.path.join(OUTPUT_ROOT, a.name))


def record(c, a, stage_names):
    """Append the command, git commit and full config to run_config.jsonl (rank 0 only)."""
    if os.environ.get("RANK", "0") != "0":
        return
    git = lambda *cmd: subprocess.run(["git", "-C", ROOT, *cmd], capture_output=True, text=True).stdout.strip()
    os.makedirs(c["out"], exist_ok=True)
    with open(os.path.join(c["out"], "run_config.jsonl"), "a") as f:
        f.write(json.dumps(dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), argv=sys.argv[1:], stages=stage_names,
                                models=a.models, git_commit=git("rev-parse", "HEAD"),
                                git_dirty=bool(git("status", "--porcelain")), config=c)) + "\n")


def main():
    a, c = parse_args()
    st = stages(c)
    if set(a.stages) - set(st):
        sys.exit(f"unknown stage(s) {set(a.stages) - set(st)}; choose from {list(st)}")
    record(c, a, a.stages or list(st))
    for name, (fn, per_model, done) in st.items():
        for m in a.models if per_model else [None]:
            if name in (a.stages or st) and (a.force or done is None or not os.path.exists(done(m))):
                print(f"== {name} {m or ''}", flush=True)
                fn(c, m) if per_model else fn(c)


if __name__ == "__main__":
    main()
