"""Experiment defaults; every key is a command-line flag."""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load_env(path):
    env = {}
    if not os.path.isfile(path):
        return env
    with open(path, encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip().strip('"').strip("'")
    return env


_ENV = _load_env(os.path.join(ROOT, ".env"))
DATA_DIR = _ENV.get("DATA_DIR", os.path.join(ROOT, "data"))
OUTPUT_ROOT = _ENV.get("OUTPUT_DIR", os.path.join(ROOT, "output"))
LOGS_DIR = _ENV.get("LOGS_DIR", os.path.join(ROOT, "logs"))
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_CACHE", DATA_DIR)

MODELS = ("T0", "null", "background")  # with canaries, without canaries, without the works
# Adversary 1: T0 with every canaried copy paraphrased by DIPPER at (lexical, order) diversity. adv_flat gets the
# DIPPER input unparaphrased: newlines joined and @-@/@,@/@.@ undone (format control).
ADVERSARIES = {"adv_light": (20, 0), "adv_medium": (40, 0), "adv_strong": (60, 60), "adv_flat": None}
# Corpus cleaning conditions: routine pretraining filters (Gopher + C4 + MinHash + CCNet KenLM) & canary-aware outlier LM.
CLEAN_MODELS = ("clean_routine", "clean_canary_aware")

# early_stop_*: patience in epochs (0 = off); all models stop with the leader.
# checkpoint: judge and mink_plus_plus use models/<m>/<checkpoint> (e.g. epoch_3) and write to eval_<checkpoint>/.
CANARY = dict(K=100, alpha=0.01, block=2048, works_per_group=50, n_heldout=450,
              groups=[(f, r) for f in ("rand_alnum", "rand_words", "carrier") for r in (1, 5, 10)],
              min_sentences=10, length_margin=64, min_leak_tokens=20,
              selection_seed=1000, group_seed=1001, insertion_seed=1002, train_seed=42,
              mink_ratios=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
              mink_text="clean_flat", mink_max_tokens=0, checkpoint="", model_set=MODELS,
              early_stop_patience=0, early_stop_min_delta=0.001, early_stop_leader="T0", early_stop_wait=3600,
              dipper=f"{DATA_DIR}/models--kalpeshk2011--dipper-paraphraser-xxl-no-context/snapshots/"
                     "633d08ed9a9e1c88a9090d1a70a80cd91eb3dee0",
              dipper_tokenizer="/datasets/ai/t5/hub/models--google--t5-v1_1-xxl/snapshots/"
                               "3db67ab1af984cf10548a73467f0e5bca2aaaeb2",
              sim_model=f"{DATA_DIR}/models--sentence-transformers--all-mpnet-base-v2/snapshots/"
                        "e8c3b32edf5434bc2275fc9bab85f82640a19130",
              paraphrase_seed=1003, paraphrase_batch=32, paraphrase_works=0)

# Global batch = batch_size x grad_accum on any GPU count; eval_steps is also the checkpoint interval.
QWEN = dict(model="qwen", tokenizer="Qwen/Qwen2.5-0.5B", eos="<|endoftext|>", dtype="int32", exact_decode=True,
            arch=dict(hidden_size=896, intermediate_size=4864, num_hidden_layers=24, num_attention_heads=14,
                      num_key_value_heads=2),
            epochs=5, batch_size=2, grad_accum=16, eval_steps=300, lr=4e-4,
            pretrained_model="", gradient_checkpointing=False)

# ECP-24 (214,646,596 parameters). Global batch 16 = authors' batch 8 x 2 accumulation steps.
ECP24 = dict(model="ecp", tokenizer="bert-base-cased", eos="[SEP]", dtype="uint16", exact_decode=False,
             layers=24, dim=768, heads=6, sequence_length=2048, num_segments=8, net_dropout=0.05, vocab_size=28996,
             precision="bf16", lr=2e-4, lr_halving_every=100_000, global_batch=16, original_grad_accum=2,
             micro_batch=4, order_seed=0, log_every=100, validate_every=5000, eval_batch=8)

# ECP length: num_iterations, else epochs, else tokens_per_param.
ECP_CANARY = {**CANARY, **ECP24, "num_iterations": None, "save_every": 5000, "exact_resume": False}

# PG-19: epochs is the early-stopping cap.
EXPERIMENTS = {
    "qwen_wikitext": {**CANARY, **QWEN, "dataset": "wikitext"},
    "ecp_wikitext": {**ECP_CANARY, "dataset": "wikitext", "epochs": 15},
    "qwen_pg19": {**CANARY, **QWEN, "dataset": "pg19", "epochs": 10, "eval_steps": 5000, "early_stop_patience": 1},
    "ecp_pg19": {**ECP_CANARY, "dataset": "pg19", "epochs": 30, "early_stop_patience": 1},
    # Adversary 1 on WikiText; all models are evaluated at one epoch (--checkpoint epoch_<T0 best>). Qwen reuses
    # qwen_wikitext_5ep's T0, null and background (all best at epoch 3); ECP retrains them with per-epoch weights.
    "qwen_wikitext_adv": {**CANARY, **QWEN, "dataset": "wikitext", "checkpoint": "epoch_3",
                          "model_set": MODELS + tuple(ADVERSARIES)},
    "ecp_wikitext_adv": {**ECP_CANARY, "dataset": "wikitext", "epochs": 15,
                         "model_set": MODELS + ("adv_light", "adv_medium", "adv_strong")},
    # Plain ECP pretraining (no canaries); exact_resume restores RNG state and checks the config.
    "ecp_pg19_pretrain": {**ECP24, "dataset": "pg19", "data_dir": f"{DATA_DIR}/pg19/tokens", "train_seed": 0,
                          "num_iterations": None, "tokens_per_param": 20.0, "save_every": 2000,
                          "exact_resume": True},
}
# Adversary 1 on PG-19, reusing the *_pg19_es baselines (no retraining), all models evaluated at one epoch: Qwen's
# T0, null and background are best at epoch 9; ECP's at epoch 8 (T0's best.pt is from iteration 655,000 = epoch 7.97).
EXPERIMENTS["qwen_pg19_adv"] = {**EXPERIMENTS["qwen_pg19"], "checkpoint": "epoch_9",
                                "model_set": MODELS + ("adv_light", "adv_medium", "adv_strong")}
EXPERIMENTS["ecp_pg19_adv"] = {**EXPERIMENTS["ecp_pg19"], "checkpoint": "epoch_8",
                               "model_set": MODELS + ("adv_light", "adv_medium", "adv_strong")}

# P1: FFW (Cui et al. 2025) + STAMP (Rastogi et al., ICML 2025) combined in one disjoint WikiText-103 corpus,
# Option A pipeline (T0, null, background, adv_light/medium/strong), evaluated at epoch_1 and T0's best epoch.
P1 = dict(
    p1=True,
    p1_exclude_runs=("qwen_wikitext_5ep", "ecp_wikitext_15ep"),
    p1_check_tokenizers=("Qwen/Qwen2.5-0.5B", "bert-base-cased"),
    p1_selection_seed=2000,
    p1_gen_batch=16,
    p1_mock_gen=False,
    # FFW paper defaults (Cui et al. 2025: 1 fact x 256 docs via Llama-3.1-8B-Instruct, 1000 controls, z < -1.7)
    ffw_n_facts=1,
    ffw_n_heldout=50,
    ffw_docs_per_fact=256,
    ffw_K=1000,
    ffw_z_thresh=-1.7,
    ffw_seed=2001,
    ffw_gen_model="/datasets/ai/llama3/hub/models--meta-llama--Meta-Llama-3.1-8B-Instruct/snapshots/"
                  "0e9e39f249a16976918f6564b8830bc894c89659",
    # STAMP paper defaults (Rastogi et al. ICML 2025: 600 items, 1 random public + 5 private = K=6,
    # KGW gamma=0.25, delta=1.0, Llama-3-70B-Instruct main-table rephraser)
    stamp_n_works=600,
    stamp_n_heldout=600,
    stamp_K=6,
    stamp_gamma=0.25,
    stamp_delta=1.0,
    stamp_key_seed=2002,
    stamp_gen_model="/datasets/ai/llama3/hub/models--meta-llama--Meta-Llama-3-70B-Instruct/snapshots/"
                    "28bd9fa9d94b23cb6ded08f92d5672b2aabe695f",
    length_margin=128,
    model_set=MODELS + ("adv_light", "adv_medium", "adv_strong"),
)
EXPERIMENTS["qwen_wikitext_p1"] = {**CANARY, **QWEN, **P1, "dataset": "wikitext"}
EXPERIMENTS["qwen_wikitext_p1_1ep"] = {**CANARY, **QWEN, **P1, "dataset": "wikitext", "epochs": 1,
                                       "checkpoint": "epoch_1"}
EXPERIMENTS["ecp_wikitext_p1"] = {**ECP_CANARY, **P1, "dataset": "wikitext", "epochs": 15}

# Task 3: Routine pretraining cleaning + canary-aware outlier-sentence cleaning defaults.
CLEAN = dict(
    clean_c4_min_words=5,
    clean_c4_min_sentences=3,
    clean_dedup_threshold=0.8,
    clean_dedup_ngram=5,
    clean_max_ppl=1500.0,
    clean_kenlm_arpa=f"{DATA_DIR}/models--edugp--kenlm/snapshots/3fbe35c83b1a39f420a345b7c96a186c8030d834/wikipedia/en.arpa.bin",
    clean_kenlm_sp=f"{DATA_DIR}/models--edugp--kenlm/snapshots/3fbe35c83b1a39f420a345b7c96a186c8030d834/wikipedia/en.sp.model",
    clean_lm_model="/datasets/ai/qwen2/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/7ae557604adf67be50417f59c2c2f167def9a775",
    clean_outlier_z=3.0,
    clean_mock=False,
)

# Task 1: WikiText-103 FFW rerun with 25 fictitious facts (each x 256 docs, K=1000).
FFW25 = {**P1, **CLEAN, "ffw_n_facts": 25, "stamp_n_works": 0, "stamp_n_heldout": 0}
EXPERIMENTS["qwen_wikitext_ffw"] = {**CANARY, **QWEN, **FFW25, "dataset": "wikitext"}
EXPERIMENTS["qwen_wikitext_ffw_1ep"] = {**CANARY, **QWEN, **FFW25, "dataset": "wikitext", "epochs": 1,
                                        "checkpoint": "epoch_1"}
EXPERIMENTS["ecp_wikitext_ffw"] = {**ECP_CANARY, **FFW25, "dataset": "wikitext", "epochs": 15}

# Task 2: PG-19 STAMP (600 works, K=6) + FFW (25 facts x 256 docs, K=1000) in one disjoint PG-19 corpus.
PG19_P1 = {**P1, **CLEAN, "p1_exclude_runs": ("qwen_pg19_adv", "ecp_pg19_adv"),
           "ffw_n_facts": 25, "paraphrase_batch": 12, "early_stop_wait": 28800}
EXPERIMENTS["qwen_pg19_p1"] = {**EXPERIMENTS["qwen_pg19"], **PG19_P1, "dataset": "pg19"}
EXPERIMENTS["ecp_pg19_p1"] = {**EXPERIMENTS["ecp_pg19"], **PG19_P1, "dataset": "pg19"}

# Task 3: Routine + canary-aware cleaning experiments on WikiText-103 (Canaries, STAMP, FFW-25).
EXPERIMENTS["qwen_wikitext_clean"] = {**CANARY, **QWEN, **CLEAN, "dataset": "wikitext", "checkpoint": "epoch_3",
                                      "model_set": MODELS + CLEAN_MODELS}
EXPERIMENTS["ecp_wikitext_clean"] = {**ECP_CANARY, **CLEAN, "dataset": "wikitext", "epochs": 15,
                                     "checkpoint": "epoch_10", "model_set": MODELS + CLEAN_MODELS}
EXPERIMENTS["qwen_wikitext_p1_clean"] = {**EXPERIMENTS["qwen_wikitext_p1"], **CLEAN,
                                         "model_set": MODELS + CLEAN_MODELS}
EXPERIMENTS["ecp_wikitext_p1_clean"] = {**EXPERIMENTS["ecp_wikitext_p1"], **CLEAN,
                                        "model_set": MODELS + CLEAN_MODELS}
EXPERIMENTS["qwen_wikitext_ffw_clean"] = {**EXPERIMENTS["qwen_wikitext_ffw"],
                                          "model_set": MODELS + CLEAN_MODELS}
EXPERIMENTS["ecp_wikitext_ffw_clean"] = {**EXPERIMENTS["ecp_wikitext_ffw"],
                                         "model_set": MODELS + CLEAN_MODELS}

# Task 4: Larger pretrained model (Qwen2.5-1.5B) continued pretraining on WikiText-103 with Canaries + STAMP + FFW-25.
QWEN15B_SNAP = f"{DATA_DIR}/models--Qwen--Qwen2.5-1.5B/snapshots/8faed761d45a263340a0528343f099c05c9a4323"
EXPERIMENTS["qwen15b_wikitext_all"] = {
    **CANARY, **QWEN, **P1, **CLEAN,
    "dataset": "wikitext",
    "combined": True,
    "pretrained_model": QWEN15B_SNAP,
    "tokenizer": QWEN15B_SNAP,
    "lr": 2e-5,
    "epochs": 3,
    "gradient_checkpointing": True,
    "ffw_n_facts": 25,
    "p1_mink_subdir": "stamp_mink",
    "model_set": MODELS + ("adv_strong",),
}
