"""Qwen2 from scratch (HF Trainer; DDP under torchrun)."""
import glob
import math
import os
import shutil

import numpy as np
import torch

from ..data import dataset, prepare_lm_datasets
from ..utils import append_csv, early_stopper, out, tokenizer, truncate_csv, write_json

TRAIN_COLS, EVAL_COLS = ["step", "epoch", "train_loss"], ["step", "epoch", "validation_loss", "validation_ppl"]


class Blocks(torch.utils.data.Dataset):
    def __init__(self, file, block):
        self.a, self.block = np.load(file, mmap_mode="r"), block

    def __len__(self):
        return len(self.a) // self.block  # final partial block dropped

    def __getitem__(self, i):
        x = torch.from_numpy(self.a[i * self.block:(i + 1) * self.block].astype(np.int64))
        return {"input_ids": x, "labels": x}


def _save_bf16(model, path):
    """Save weights in bf16 on CPU without mutating fp32 master weights or allocating GPU VRAM."""
    raw = model.module if hasattr(model, "module") else model
    seen, sd = {}, {}
    for k, v in raw.state_dict().items():
        if v.is_floating_point():
            key = (v.data_ptr(), v.shape, v.stride())
            if key not in seen:
                seen[key] = v.detach().to(device="cpu", dtype=torch.bfloat16)
            sd[k] = seen[key]
        else:
            sd[k] = v.detach().cpu()
    raw.save_pretrained(path, state_dict=sd)


def stopped(state, stop):
    """True at an epoch end where stop(epoch) ends training."""
    epoch, end = divmod(state.global_step, int(state.max_steps // state.num_train_epochs))
    return bool(stop) and end == 0 and stop(epoch)


def csv_logger(d, stop=None):
    """Logs train_log.csv and eval_log.csv with an epoch column, evaluates and saves at each epoch end, ends training
    when stop(epoch), and writes train_done.json."""
    from transformers import TrainerCallback

    class CSVLogger(TrainerCallback):
        def on_train_begin(self, args, state, control, **kw):
            self.steps_per_epoch, self.last_eval = int(state.max_steps // state.num_train_epochs), None
            if state.is_world_process_zero:
                for name, cols in (("train_log.csv", TRAIN_COLS), ("eval_log.csv", EVAL_COLS)):
                    truncate_csv(os.path.join(d, name), cols, state.global_step + 1)

        def on_log(self, args, state, control, logs=None, **kw):
            if state.is_world_process_zero and logs and ("loss" in logs or "eval_loss" in logs):
                step, epoch = state.global_step, state.global_step / self.steps_per_epoch
                if "loss" in logs:
                    append_csv(os.path.join(d, "train_log.csv"), TRAIN_COLS, dict(
                        step=step, epoch=epoch, train_loss=logs["loss"]))
                if "eval_loss" in logs:
                    append_csv(os.path.join(d, "eval_log.csv"), EVAL_COLS, dict(
                        step=step, epoch=epoch, validation_loss=logs["eval_loss"],
                        validation_ppl=math.exp(logs["eval_loss"])))

        def on_epoch_end(self, args, state, control, **kw):
            if self.last_eval != state.global_step:
                control.should_evaluate = control.should_save = True

        def on_evaluate(self, args, state, control, metrics=None, **kw):
            if "eval_loss" in (metrics or {}):
                self.last_eval = state.global_step
                # HF picks the best checkpoint from this dict; hide mid-epoch evals so best is a whole epoch.
                if state.global_step % self.steps_per_epoch:
                    metrics["eval_loss"] = float("inf")

        def on_save(self, args, state, control, model=None, **kw):
            epoch, end = divmod(state.global_step, self.steps_per_epoch)
            if state.is_world_process_zero and end == 0 and model is not None:  # weights of every epoch
                _save_bf16(model, os.path.join(d, f"epoch_{epoch}"))
            if stopped(state, stop):
                control.should_training_stop = True
            if control.should_training_stop and state.is_world_process_zero:
                write_json(os.path.join(d, "train_done.json"),
                           dict(step=state.global_step, epoch=state.global_step / self.steps_per_epoch))

    return CSVLogger()


def train(c, m):
    from transformers import (Qwen2Config, Qwen2ForCausalLM, Trainer, TrainerState, TrainingArguments,
                              default_data_collator, set_seed)
    from transformers.trainer_utils import get_last_checkpoint

    tok, d, B, seed, epochs = tokenizer(c["tokenizer"]), out(c, "models", m, ""), c["block"], c["train_seed"], c["epochs"]
    world = int(os.environ.get("WORLD_SIZE", 1))
    assert c["grad_accum"] % world == 0, f"{world} GPUs do not divide grad_accum={c['grad_accum']}"
    set_seed(seed)
    if c.get("pretrained_model"):
        # Load fp32 master weights so Trainer(bf16=True) autocasts without bf16 AdamW underflow at lr=2e-5
        model = Qwen2ForCausalLM.from_pretrained(c["pretrained_model"], dtype=torch.float32)
    else:
        model = Qwen2ForCausalLM(Qwen2Config(
            vocab_size=len(tok), **c["arch"], max_position_embeddings=B, rope_theta=1e6, rms_norm_eps=1e-6,
            tie_word_embeddings=True, sliding_window=None, use_sliding_window=False))
    if c.get("gradient_checkpointing", False):
        model.config.use_cache = False
    cuda = torch.cuda.is_available()
    args = TrainingArguments(
        output_dir=d, num_train_epochs=epochs, per_device_train_batch_size=c["batch_size"],
        per_device_eval_batch_size=c["batch_size"], gradient_accumulation_steps=c["grad_accum"] // world,
        learning_rate=c.get("lr", 4e-4), lr_scheduler_type="cosine", warmup_steps=0.03, weight_decay=0.01, adam_beta1=0.9,
        adam_beta2=0.95, optim="adamw_torch_fused" if cuda else "adamw_torch",
        bf16=cuda and torch.cuda.is_bf16_supported(), tf32=cuda and torch.cuda.get_device_capability()[0] >= 8,
        gradient_checkpointing=c.get("gradient_checkpointing", False),
        gradient_checkpointing_kwargs={"use_reentrant": False} if c.get("gradient_checkpointing", False) else None,
        eval_strategy="steps", eval_steps=c["eval_steps"], save_strategy="steps", save_steps=c["eval_steps"],
        save_total_limit=1, load_best_model_at_end=True, metric_for_best_model="eval_loss",
        greater_is_better=False, logging_steps=25, dataloader_num_workers=4, seed=seed, data_seed=seed,
        ddp_find_unused_parameters=False, report_to="none")
    val = prepare_lm_datasets({"validation": dataset(c).split_rows("validation", c["eos"])}, tok, B,
                              num_proc=1)["validation"]
    stop, last = early_stopper(c, m), get_last_checkpoint(d)
    trainer = Trainer(model=model, args=args, train_dataset=Blocks(out(c, "corpora", f"{m}_stream.npy"), B),
                      eval_dataset=val, data_collator=default_data_collator, callbacks=[csv_logger(d, stop)])
    state = last and TrainerState.load_from_json(os.path.join(last, "trainer_state.json"))
    if state and (os.path.exists(os.path.join(d, "train_done.json")) or stopped(state, stop)):  # already trained
        trainer.state = state
        trainer._load_from_checkpoint(state.best_model_checkpoint or last)  # best whole-epoch checkpoint
    else:
        trainer.train(resume_from_checkpoint=last)  # load_best_model_at_end loads the best whole epoch
    trainer.accelerator.wait_for_everyone()
    if trainer.is_world_process_zero():
        _save_bf16(trainer.model, d)  # best weights; config.json marks the stage done
    trainer.accelerator.wait_for_everyone()
    if trainer.is_world_process_zero() and os.path.exists(os.path.join(d, "config.json")):
        for ck in glob.glob(os.path.join(d, "checkpoint-*")):
            shutil.rmtree(ck, ignore_errors=True)
        shutil.rmtree(os.path.join(d, "last"), ignore_errors=True)
        stream = out(c, "corpora", f"{m}_stream.npy")
        if os.path.isfile(stream) and not os.path.islink(stream) and not os.path.islink(os.path.dirname(stream)):
            os.remove(stream)


def scorer(c, m, checkpoint=None):
    """Judge/MIA settings: pad with EOS to the longest row; lm_head on the scored positions only."""
    from transformers import Qwen2ForCausalLM
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if checkpoint:
        assert os.path.basename(checkpoint) == checkpoint and checkpoint not in (".", ".."), checkpoint
        d = out(c, "models", m, checkpoint, "")
    else:
        d = out(c, "models", m, "")
    model = Qwen2ForCausalLM.from_pretrained(d, dtype=torch.float32).to(device).eval()
    return dict(feats=lambda x: model.model(input_ids=x, use_cache=False).last_hidden_state, head=model.lm_head,
                pad=tokenizer(c["tokenizer"]).eos_token_id, width=None,
                chunk=10 if c.get("pretrained_model") else 25, device=model.device)
