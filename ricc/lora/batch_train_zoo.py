"""
Extended Multi-Model LoRA Zoo (50+ Models) for Russian IT Community Corpus.
Trains and uploads domain PEFT LoRA adapters across 50+ open-source LLMs on NVIDIA GeForce RTX 3060.

Two budgets are available via ``--profile``:

* ``pilot`` — the tiny smoke budget (400 dialogues / 15 steps) used to validate
  the pipeline end to end.
* ``full`` — one complete epoch over the trainable corpus (the step count
  is derived from the dataset by :mod:`ricc.lora.policy_gate`; ~21 420
  steps at the current corpus size), with a 0.5% holdout eval split,
  step-level training logs (``training_log.jsonl``), automatic checkpoints
  and resume support for multi-hour runs, and an aggregated run report in
  ``reports/``.

``--hours N`` replaces the step budget with a wall-clock budget per model
(graceful stop + save), ``--holdout-tail N`` reserves the last N dialogues of
the corpus for honest post-training benchmarks (see
``scripts/run_lora_benchmark.py``), and ``scripts/night_run_full_corpus.py``
chains several time-boxed full-corpus runs plus benchmarks in one command.
"""

import argparse
import gc
import hashlib
import json
import logging
import math
import os
import time
from pathlib import Path
from typing import Any, cast

import huggingface_hub
import torch
from datasets import load_dataset
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    DataCollatorForSeq2Seq,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)

from ricc.bootstrap import setup_runtime_env
from ricc.lora.catalog import (
    _DATASET_SHA256_CACHE,  # noqa: F401
    FULL_PROFILE_EVAL_FRAC,
    FULL_TIER_BUDGETS,
    PILOT_BUDGET,
    ZOO_44_MODELS,
    _dataset_dialogue_count,
    dataset_sha256,
    param_tier,
)
from ricc.lora.checkpoint import (
    TimeLimitCallback,
    clear_non_checkpoint_files,
    latest_checkpoint,
    remove_checkpoints,
)
from ricc.lora.policy_gate import (
    CANONICAL_HOLDOUT_TAIL,
    compute_coverage,
    evaluate_compliance,
    required_steps_for_epoch,
    trainable_dialogues,
)
from ricc.lora.reporting import _fmt_metric, update_run_report  # noqa: F401
from ricc.ml_runtime import load_tokenizer_and_base_model, render_chat_prompt, set_deterministic_seed, with_retries
from ricc.observability import record_classified_ml_error, record_lora_result
from ricc.settings import settings

logger = logging.getLogger("LoRAZoo44")

HF_TOKEN = os.getenv("HF_TOKEN", "")
MODEL_REPO_ID = "wwewtech/russian-it-community-lora"

# These imports intentionally remain on the facade: callers historically
# imported the catalog, budget, reporting, and training helpers from this
# module.
_TimeLimitCallback = TimeLimitCallback


def detect_target_modules(model: torch.nn.Module) -> list[str]:
    """Dynamically detect attention projection linear module names for LoRA.

    Only module types PEFT can wrap are considered (Linear/Conv1d and
    transformers' Conv1D), and single-letter targets must match the leaf
    name exactly. Substring matching used to pick up non-linear modules
    whose *path* merely contained the letter — Phi-3.5's ``activation_fn``
    (a ``SiLUActivation``) matched the bare ``"v"`` target and crashed
    PEFT with "Target module SiLUActivation() is not supported".
    """
    module_names = set()
    for name, module in model.named_modules():
        if not isinstance(module, (torch.nn.Linear, torch.nn.Conv1d)) and type(module).__name__ != "Conv1D":
            continue
        leaf = name.rsplit(".", 1)[-1]
        for target in [
            "q_proj",
            "v_proj",
            "k_proj",
            "o_proj",
            "query_key_value",
            "Wqkv",
            "to_q",
            "to_v",
            "c_attn",
            "q",
            "v",
            "k",
            "out_proj",
        ]:
            if leaf == target or (len(target) > 1 and target in name):
                module_names.add(leaf)
                break
    if not module_names:
        module_names = {"q_proj", "v_proj"}
    return sorted(module_names)


def _load_training_model_and_tokenizer(meta: dict[str, Any]) -> tuple[Any, Any, list[str]]:
    """Load tokenizer, base model (optional 4-bit QLoRA), and wrap with LoRA."""
    model_name = meta["model_name"]
    load_in_4bit = bool(meta.get("load_in_4bit", False))
    if load_in_4bit:
        if not torch.cuda.is_available():
            raise RuntimeError(
                f"{model_name} needs 4-bit quantization, which requires a GPU. "
                "Run it on a CUDA machine, or drop the 'load_in_4bit' flag."
            )
        from peft import prepare_model_for_kbit_training
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        tokenizer: Any = with_retries(
            lambda: cast(Any, AutoTokenizer).from_pretrained(model_name, use_fast=True, trust_remote_code=True),
            what=f"tokenizer load {model_name}",
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token or tokenizer.bos_token or "<|endoftext|>"
        bnb_cfg = cast(Any, BitsAndBytesConfig)(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        model: Any = with_retries(
            lambda: AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=torch.float16,
                device_map="auto",
                trust_remote_code=True,
                quantization_config=bnb_cfg,
            ),
            what=f"model load {model_name}",
        )
        model = cast(Any, prepare_model_for_kbit_training)(model)
        if getattr(model, "config", None) is not None:
            model.config.use_cache = False
        if getattr(model, "generation_config", None) is not None:
            model.generation_config.use_cache = False
    else:
        tokenizer, model = load_tokenizer_and_base_model(model_name, disable_kv_cache=True, retry=True)

    grad_ckpt: Any = getattr(model, "gradient_checkpointing_enable", None)
    if callable(grad_ckpt):
        # Non-reentrant checkpointing: the reentrant default can corrupt
        # the autograd graph under newer torch (observed 2026-12-16 as a
        # CUDA illegal-memory-access abort ~1,700 steps into the 1.7B run).
        grad_ckpt(gradient_checkpointing_kwargs={"use_reentrant": False})

    target_mods = detect_target_modules(model)
    peft_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=target_mods,
        bias="none",
    )
    return tokenizer, get_peft_model(model, peft_config), target_mods


REDACTION_PLACEHOLDER = "[PERSON_REDACTED]"


def drop_placeholders_from_targets(messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """Remove redaction placeholders from ASSISTANT turns only.

    Measured on the canonical corpus (2026-12-15): 26.7% of supervised
    target words are the placeholder, and the adapter trained on them
    emits placeholders from the first token (RuMMLU 0/50 vs base 13/50).
    Inputs keep their placeholders — only targets lose them. A leading
    space before a placeholder is removed with it; other whitespace
    (including code indentation) is left untouched. Returns the new
    message list and the number of placeholders removed.
    """
    dropped = 0
    out: list[dict[str, Any]] = []
    for msg in messages:
        content = msg.get("content")
        if msg.get("role") in ("assistant", "gpt") and isinstance(content, str) and REDACTION_PLACEHOLDER in content:
            dropped += content.count(REDACTION_PLACEHOLDER)
            cleaned = content.replace(f" {REDACTION_PLACEHOLDER}", "").replace(REDACTION_PLACEHOLDER, "")
            msg = {**msg, "content": cleaned}
        out.append(msg)
    return out, dropped


def _prepare_tokenized_dataset(
    dataset_path: str,
    tokenizer: Any,
    *,
    max_seq_length: int,
    max_samples: int,
    holdout_tail: int,
    eval_frac: float,
    seed: int,
    placeholder_target: str = "keep",
) -> tuple[Any, Any, int, dict[str, int]]:
    """Load, slice holdout tail, tokenize with assistant-only loss masking, split eval.

    Labels cover EVERY assistant turn (system/user/template tokens are
    masked), not only the last one. Truncation is target-aware: the
    system prefix and the latest complete assistant turn are preserved
    first; earlier turns are dropped from the left before any supervised
    token is sacrificed. Dialogues left with zero supervised tokens are
    removed and counted — they used to train on an all-``-100`` label row
    while still counting toward corpus coverage.
    """
    raw_ds = load_dataset("json", data_files=dataset_path, split="train")
    dataset_total = len(raw_ds)
    if holdout_tail > 0:
        if dataset_total <= holdout_tail:
            raise ValueError(
                f"holdout_tail={holdout_tail} >= dataset_total={dataset_total}: "
                "reserving the holdout would leave nothing to train on; refusing to train on the holdout itself"
            )
        raw_ds = raw_ds.select(range(dataset_total - holdout_tail))
    if len(raw_ds) > max_samples:
        raw_ds = raw_ds.select(range(max_samples))

    if placeholder_target not in ("keep", "drop"):
        raise ValueError(f"placeholder_target must be 'keep' or 'drop', got {placeholder_target!r}")
    stats = {"truncated": 0, "placeholder_dropped": 0}

    def _prefix_len(msgs_slice: list[dict[str, Any]], generation_prompt: bool) -> int:
        text = render_chat_prompt(tokenizer, msgs_slice, add_generation_prompt=generation_prompt)
        return len(tokenizer(text, truncation=False, padding=False)["input_ids"])

    def format_dialogue(example: dict[str, Any], _tokenizer: Any = tokenizer) -> dict[str, Any]:
        msgs = example.get("messages", [])
        if placeholder_target == "drop":
            msgs, dropped = drop_placeholders_from_targets(msgs)
            stats["placeholder_dropped"] += dropped
        if not msgs:
            return cast("dict[str, Any]", {"input_ids": [], "labels": []})
        full_text = render_chat_prompt(_tokenizer, msgs, add_generation_prompt=False)
        ids = list(_tokenizer(full_text, truncation=False, padding=False)["input_ids"])

        spans: list[tuple[int, int]] = []
        for idx, turn in enumerate(msgs):
            if turn.get("role") in ("assistant", "gpt"):
                start = _prefix_len(msgs[:idx], True)
                end = _prefix_len(msgs[: idx + 1], False)
                spans.append((start, end))

        if len(ids) > max_seq_length:
            stats["truncated"] += 1
            sys_end = _prefix_len(msgs[:1], False) if msgs[0].get("role") == "system" else 0
            budget = max(0, max_seq_length - sys_end)
            cut: int | None = None
            for span_start, _span_end in spans:
                if sys_end + (len(ids) - span_start) <= max_seq_length:
                    cut = span_start
                    break
            if cut is None:
                cut = max(sys_end, len(ids) - budget)
            offset = sys_end - cut
            spans = [(max(s, cut) + offset, e + offset) for s, e in spans if e > cut]
            ids = ids[:sys_end] + ids[cut:]
            if len(ids) > max_seq_length:  # pathological: system alone too long
                ids = ids[:max_seq_length]
                spans = [(s, min(e, max_seq_length)) for s, e in spans if s < max_seq_length]

        labels = [-100] * len(ids)
        for start, end in spans:
            lo, hi = max(0, start), min(len(ids), end)
            if hi > lo:
                labels[lo:hi] = ids[lo:hi]
        return cast("dict[str, Any]", {"input_ids": ids, "labels": labels})

    tokenized_ds = raw_ds.map(format_dialogue, remove_columns=raw_ds.column_names)
    before_filter = len(tokenized_ds)
    tokenized_ds = tokenized_ds.filter(lambda ex: any(label != -100 for label in ex["labels"]))
    stats["zero_supervised_dropped"] = before_filter - len(tokenized_ds)
    stats["supervised_dialogues"] = len(tokenized_ds)

    eval_ds: Any = None
    if eval_frac > 0:
        split = tokenized_ds.train_test_split(test_size=eval_frac, seed=seed)
        tokenized_ds = split["train"]
        eval_ds = split["test"]
        if len(eval_ds) > 256:
            eval_ds = eval_ds.select(range(256))
    return tokenized_ds, eval_ds, dataset_total, stats


def _upload_adapter_if_eligible(out_dir: Path, model_id: str, *, upload: bool, partial: bool) -> None:
    if upload and partial:
        logger.warning(f"HF upload skipped for {model_id}: adapter does not satisfy the training policy")
    elif upload:
        try:
            api = huggingface_hub.HfApi(token=HF_TOKEN)
            with_retries(
                lambda: api.upload_folder(
                    folder_path=str(out_dir),
                    path_in_repo=model_id,
                    repo_id=MODEL_REPO_ID,
                    repo_type="model",
                    ignore_patterns=["checkpoint-*"],
                ),
                what=f"HF upload {model_id}",
            )
            logger.info(f"Uploaded {model_id} directly to HF Hub: {MODEL_REPO_ID}")
        except Exception as upload_err:
            logger.warning(f"HF upload skipped for {model_id}: {upload_err}")
    else:
        logger.info(f"HF upload disabled for {model_id} (--no-upload)")


def train_and_upload_single_model(
    meta: dict[str, Any],
    dataset_path: str | None = None,
    base_output_dir: Path | None = None,
    max_steps: int = 20,
    max_samples: int = 400,
    max_seq_length: int = 512,
    seed: int = 42,
    upload: bool = True,
    force: bool = False,
    eval_frac: float = 0.0,
    keep_checkpoints: bool = False,
    holdout_tail: int = 0,
    time_budget_hours: float | None = None,
    save_total_limit: int = 10,
    placeholder_target: str = "keep",
) -> dict[str, Any]:
    if dataset_path is None:
        dataset_path = str(settings.JSONL_OUTPUT_DIR / "sft_openai_messages.jsonl")
    if base_output_dir is None:
        base_output_dir = settings.BASE_DIR / "lora_adapters"
    model_id = meta["id"]
    model_name = meta["model_name"]
    out_dir = base_output_dir / model_id
    out_dir.mkdir(parents=True, exist_ok=True)

    if not force and (out_dir / "adapter_model.safetensors").exists() and (out_dir / "adapter_config.json").exists():
        logger.info(f"⏩ Adapter for {model_name} ({model_id}) already exists at {out_dir}. Skipping training...")
        return {
            "id": model_id,
            "model_name": model_name,
            "family": meta["family"],
            "params": meta["params"],
            "description": meta["desc"],
            "status": "SKIPPED",
            "train_loss": None,
            "training_time_sec": 0,
            "adapter_dir": str(out_dir),
        }

    # --force means retrain from scratch: never resume. Resuming a stale
    # checkpoint whose global_step already exceeds the new max_steps makes
    # HF Trainer exit immediately with 0 new steps while still reporting
    # "finished" (observed 2026-12-11: resumed at 21209 with max_steps
    # 15798 on a rebuilt corpus, producing a hybrid meta over old weights).
    resume_from = None if force else latest_checkpoint(out_dir)
    if resume_from is not None:
        logger.info(f"↻ Resuming {model_id} from {resume_from.name}")

    start_time = time.time()
    logger.info(f"=== Starting LoRA Training: {model_name} ({meta['family']} · {meta['params']}) ===")
    set_deterministic_seed(seed)

    try:
        tokenizer, peft_model, target_mods = _load_training_model_and_tokenizer(meta)

        if force and out_dir.exists() and any(out_dir.iterdir()):
            checkpoints = [p for p in out_dir.glob("checkpoint-*") if p.is_dir()]
            clear_non_checkpoint_files(out_dir)
            # Stale checkpoints belong to a previous dataset/config: keeping
            # them invites accidental resume (see resume_from above).
            remove_checkpoints(out_dir)
            if checkpoints:
                logger.info(
                    "--force: cleared the finished adapter and %d stale checkpoint(s) at %s for retraining",
                    len(checkpoints),
                    out_dir,
                )
            else:
                logger.info("--force: cleared existing adapter at %s for retraining", out_dir)
            out_dir.mkdir(parents=True, exist_ok=True)

        tokenized_ds, eval_ds, dataset_total, prep_stats = _prepare_tokenized_dataset(
            dataset_path,
            tokenizer,
            max_seq_length=max_seq_length,
            max_samples=max_samples,
            holdout_tail=holdout_tail,
            eval_frac=eval_frac,
            seed=seed,
            placeholder_target=placeholder_target,
        )

        total_tokens = int(sum(len(ids) for ids in tokenized_ds["input_ids"]))
        avg_len = total_tokens / max(1, len(tokenized_ds))
        if max_steps >= 5000:
            log_every, eval_every, save_every, enable_saves = 25, 1000, 500, True
        else:
            log_every = max(1, max_steps // 20)
            eval_every = max(1, max_steps // 10)
            save_every = max(1, max_steps // 4)
            enable_saves = max_steps >= 100

        train_args = TrainingArguments(
            output_dir=str(out_dir),
            per_device_train_batch_size=2,
            gradient_accumulation_steps=4,
            max_steps=max_steps,
            learning_rate=2e-4,
            fp16=torch.cuda.is_available(),
            logging_steps=log_every,
            save_strategy="steps" if enable_saves else "no",
            save_steps=save_every,
            save_total_limit=save_total_limit,
            eval_strategy="steps" if eval_ds is not None else "no",
            eval_steps=eval_every,
            report_to="none",
            seed=seed,
        )
        callbacks: list[TrainerCallback] | None = (
            [TimeLimitCallback(time_budget_hours * 3600.0)] if time_budget_hours is not None else None
        )
        trainer = Trainer(
            model=peft_model,
            args=train_args,
            train_dataset=tokenized_ds,
            eval_dataset=eval_ds,
            data_collator=DataCollatorForSeq2Seq(tokenizer, pad_to_multiple_of=8, return_tensors="pt"),
            callbacks=callbacks,
        )

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        train_res = trainer.train(resume_from_checkpoint=str(resume_from) if resume_from is not None else None)
        train_loss = float(train_res.training_loss)
        actual_steps = int(trainer.state.global_step)
        tokens_seen = int(actual_steps * 8 * avg_len)
        train_dialogues = len(tokenized_ds)
        coverage_pct = compute_coverage(actual_steps, train_dialogues)
        required_steps = required_steps_for_epoch(train_dialogues)
        if actual_steps < required_steps:
            # Never let a short run read as success in the log: the policy
            # gate will refuse upload, but the operator must see it here.
            logger.error(
                "TRAINING INCOMPLETE for %s: actual_steps=%d < required=%d (coverage %.2f%%)",
                model_id,
                actual_steps,
                required_steps,
                coverage_pct,
            )
        peak_vram = torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None

        eval_loss = next(
            (float(entry["eval_loss"]) for entry in reversed(trainer.state.log_history) if "eval_loss" in entry),
            None,
        )
        eval_perplexity = math.exp(eval_loss) if eval_loss is not None and eval_loss < 50 else None

        with (out_dir / "training_log.jsonl").open("w", encoding="utf-8") as log_file:
            for entry in trainer.state.log_history:
                log_file.write(json.dumps(entry, ensure_ascii=False) + "\n")

        peft_model.save_pretrained(out_dir)
        tokenizer.save_pretrained(out_dir)
        if not keep_checkpoints:
            remove_checkpoints(out_dir)

        _adapter_sha = hashlib.sha256((out_dir / "adapter_model.safetensors").read_bytes()).hexdigest()
        (out_dir / "README.md").write_text(
            f"# Russian IT Community Corpus — LoRA Adapter\n"
            f"## Base Model: `{model_name}` ({meta['family']} · {meta['params']})\n\n"
            f"Fine-tuned on the **RICC** corpus ({dataset_total:,} SFT dialogues; "
            f"{actual_steps} steps, {coverage_pct:.1f}% corpus coverage).\n"
            f"Adapter SHA-256: `{_adapter_sha}`\n",
            encoding="utf-8",
        )

        elapsed = time.time() - start_time
        tokens_per_sec = round(tokens_seen / elapsed, 1) if elapsed > 0 else 0.0
        logger.info(
            f"Finished {model_name} in {elapsed:.1f}s | Loss: {train_loss:.4f}"
            + (f" | Eval: {eval_loss:.4f}" if eval_loss is not None else "")
            + f" | ~{tokens_per_sec:.0f} tok/s"
        )

        (out_dir / "training_meta.json").write_text(
            json.dumps(
                {
                    "model_id": model_id,
                    "base_model": model_name,
                    "dataset": dataset_path,
                    "dataset_sha256": dataset_sha256(dataset_path),
                    "max_steps": max_steps,
                    "actual_steps": actual_steps,
                    "required_steps_for_full_epoch": required_steps,
                    "time_budget_hours": time_budget_hours,
                    "max_seq_length": max_seq_length,
                    "max_samples": max_samples,
                    "samples_used": train_dialogues,
                    "train_dialogues": train_dialogues,
                    "supervised_dialogues": prep_stats["supervised_dialogues"],
                    "zero_supervised_dropped": prep_stats["zero_supervised_dropped"],
                    "truncated_dialogues": prep_stats["truncated"],
                    "supervised_tokens": sum(1 for row in tokenized_ds["labels"] for label in row if label != -100),
                    "dataset_total_dialogues": dataset_total,
                    "holdout_tail_dialogues": holdout_tail,
                    "dialogues_seen_approx": actual_steps * 8,
                    "corpus_coverage_pct": coverage_pct,
                    "eval_frac": eval_frac,
                    "eval_samples": len(eval_ds) if eval_ds is not None else 0,
                    "seed": seed,
                    "lora": {"r": 16, "lora_alpha": 32, "lora_dropout": 0.05, "target_modules": target_mods},
                    "prompt_masking": True,
                    "placeholder_target": placeholder_target,
                    "placeholder_dropped_from_targets": prep_stats.get("placeholder_dropped", 0),
                    "train_loss": round(train_loss, 4),
                    "eval_loss": round(eval_loss, 4) if eval_loss is not None else None,
                    "eval_perplexity": round(eval_perplexity, 2) if eval_perplexity is not None else None,
                    "tokens_seen_approx": tokens_seen,
                    "tokens_per_sec": tokens_per_sec,
                    "peak_vram_bytes": peak_vram,
                    "resumed_from": resume_from.name if resume_from is not None else None,
                    "training_time_sec": round(elapsed, 1),
                    "generator": "ricc/lora/batch_train_zoo.py",
                    "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

        compliance = evaluate_compliance(out_dir, dataset_path=dataset_path)
        partial = time_budget_hours is not None or not compliance.compliant
        run_status = "PARTIAL" if partial else "SUCCESS"
        if partial:
            logger.warning(
                f"{model_id}: run is PARTIAL — {'; '.join(compliance.reasons) or 'wall-clock budget hit'}. "
                "It will not be uploaded as a final adapter."
            )

        record_lora_result(
            model=model_name,
            adapter=model_id,
            status="success",
            duration_sec=elapsed,
            loss=train_loss,
            steps=actual_steps,
            vram_bytes=peak_vram,
        )
        _upload_adapter_if_eligible(out_dir, model_id, upload=upload, partial=partial)

        del peft_model, trainer, tokenizer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

        return {
            "id": model_id,
            "model_name": model_name,
            "family": meta["family"],
            "params": meta["params"],
            "description": meta["desc"],
            "status": run_status,
            "policy_compliant": compliance.compliant,
            "policy_reasons": list(compliance.reasons),
            "required_steps_for_full_epoch": required_steps,
            "train_dialogues": train_dialogues,
            "train_loss": round(train_loss, 4),
            "eval_loss": round(eval_loss, 4) if eval_loss is not None else None,
            "steps": actual_steps,
            "planned_steps": max_steps,
            "corpus_coverage_pct": coverage_pct,
            "samples_used": train_dialogues,
            "tokens_seen_approx": tokens_seen,
            "tokens_per_sec": tokens_per_sec,
            "peak_vram_bytes": peak_vram,
            "training_time_sec": round(elapsed, 1),
            "adapter_dir": str(out_dir),
        }

    except Exception as e:
        typed = record_classified_ml_error(e, model_name=model_name, adapter_id=model_id)
        record_lora_result(model=model_name, adapter=model_id, status="failure")
        logger.error(f"Failed training {model_name}: {typed}")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
        return {
            "id": model_id,
            "model_name": model_name,
            "family": meta["family"],
            "params": meta["params"],
            "description": meta["desc"],
            "status": "FAILED",
            "error": str(e),
        }


def main() -> None:
    setup_runtime_env(pytorch_alloc_conf=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--profile",
        choices=["pilot", "full"],
        default="full",
        help=(
            "Training budget: 'full' (default) runs one complete epoch over the whole corpus, "
            "derived from the dataset size; 'pilot' is a 15-step SMOKE profile that must "
            "never be published as a final adapter."
        ),
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="dataset_output/jsonl/sft_openai_messages.jsonl",
        help="SFT JSONL corpus used for training (its size drives the full-profile budget)",
    )
    parser.add_argument(
        "--steps", type=int, default=None, help="Optimizer steps per model (overrides the profile budget)"
    )
    parser.add_argument(
        "--samples", type=int, default=None, help="Max SFT dialogues per model (overrides the profile budget)"
    )
    parser.add_argument(
        "--eval-frac", type=float, default=None, help="Holdout fraction for eval (full profile default: 0.005)"
    )
    parser.add_argument(
        "--hours",
        type=float,
        default=None,
        help="Wall-clock training budget per model in hours: stop gracefully and save when reached",
    )
    parser.add_argument(
        "--holdout-tail",
        type=int,
        default=CANONICAL_HOLDOUT_TAIL,
        help=(
            "Reserve the last N dialogues as a benchmark holdout (excluded from training). "
            f"Default {CANONICAL_HOLDOUT_TAIL} (the canonical held-out tail). Use 0 to disable."
        ),
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic seed for reproducible runs")
    parser.add_argument(
        "--only",
        type=str,
        default=None,
        help="Comma-separated adapter ids to train (default: all models in the zoo)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=settings.BASE_DIR / "lora_adapters",
        help="Adapter output root (default: <repo>/lora_adapters)",
    )
    parser.add_argument("--no-upload", action="store_true", help="Skip Hugging Face upload")
    parser.add_argument(
        "--placeholder-target",
        choices=["keep", "drop"],
        default="keep",
        help=(
            "keep: train on [PERSON_REDACTED] placeholders in assistant targets (historical behaviour); "
            "drop: remove them from targets only (inputs unchanged) - prevents the placeholder-emission prior"
        ),
    )
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=settings.REPORTS_DIR,
        help="Directory for the aggregate run report (default: <repo>/reports)",
    )
    parser.add_argument(
        "--no-report",
        "--no-catalogs",
        action="store_true",
        dest="no_report",
        help="Do not update the aggregate run report (alias: --no-catalogs)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Retrain adapters that already exist (the checkpoints are kept, so a long run can be continued)",
    )
    parser.add_argument(
        "--save-total-limit",
        type=int,
        default=10,
        help=(
            "How many checkpoints to keep per adapter. The checkpoints are the resume "
            "points of a multi-hour run, so the default keeps more than the two that "
            "were kept before (which deleted every resume point within a thousand steps)."
        ),
    )
    parser.add_argument(
        "--keep-checkpoints",
        action="store_true",
        help="Keep per-model checkpoint folders after a successful run",
    )
    parser.add_argument(
        "--profile-file",
        type=Path,
        default=None,
        help='Per-model budget overrides: {"default": {"steps": N, "samples": N}, "<adapter_id>": {...}}',
    )
    args = parser.parse_args()

    models = ZOO_44_MODELS
    if args.only:
        wanted = {m.strip() for m in args.only.split(",") if m.strip()}
        known = {m["id"] for m in ZOO_44_MODELS}
        unknown = wanted - known
        if unknown:
            parser.error(f"unknown adapter id(s): {', '.join(sorted(unknown))}")
        models = [m for m in ZOO_44_MODELS if m["id"] in wanted]
        if not models:
            parser.error("--only matched no models")

    profile_file_data: dict[str, Any] = {}
    if args.profile_file is not None:
        profile_file_data = cast(dict[str, Any], json.loads(args.profile_file.read_text(encoding="utf-8")))
    default_overrides: dict[str, Any] = dict(profile_file_data.get("default", {}))

    def budget_for(meta: dict[str, Any]) -> tuple[int, int, float]:
        if args.profile == "pilot":
            steps, samples, eval_frac = PILOT_BUDGET["steps"], PILOT_BUDGET["max_samples"], 0.0
        else:
            # The full profile is derived from the dataset: one complete epoch
            # over the trainable dialogues, capped by --holdout-tail. This
            # replaces the old hardcoded tier budgets (600-2000 steps), which
            # covered only 2.77-9.24 % of the corpus and therefore could not
            # satisfy the binding training policy.
            tier = param_tier(meta["params"])
            eval_frac = FULL_PROFILE_EVAL_FRAC
            total = _dataset_dialogue_count(args.dataset) if args.dataset else 0
            holdout = args.holdout_tail if args.holdout_tail is not None else CANONICAL_HOLDOUT_TAIL
            trainable = trainable_dialogues(total, holdout_tail=holdout, eval_frac=eval_frac)
            steps = required_steps_for_epoch(trainable)
            samples = FULL_TIER_BUDGETS[tier]["max_samples"]
            if total:
                logger.info(
                    f"Full profile for {meta['id']}: {total} dialogues - {holdout} holdout - "
                    f"{eval_frac:.3%} eval = {trainable} trainable -> {steps} steps for one epoch"
                )
        overrides: dict[str, Any] = {**default_overrides, **dict(profile_file_data.get(meta["id"], {}))}
        steps = int(overrides.get("steps", steps))
        samples = int(overrides.get("samples", samples))
        eval_frac = float(overrides.get("eval_frac", eval_frac))
        if args.steps is not None:
            steps = args.steps
        elif args.hours is not None:
            steps = 10_000_000
        if args.samples is not None:
            samples = args.samples
        if args.eval_frac is not None:
            eval_frac = args.eval_frac
        return steps, samples, eval_frac

    results: list[dict[str, Any]] = []
    run_start = time.time()
    for idx, meta in enumerate(models, 1):
        steps, samples, eval_frac = budget_for(meta)
        logger.info(
            f"[{idx}/{len(models)}] {meta['model_name']} ({meta['params']}): "
            f"steps={steps}, samples={samples}, eval_frac={eval_frac}"
        )
        res = train_and_upload_single_model(
            meta,
            dataset_path=args.dataset,
            base_output_dir=args.output_dir,
            max_steps=steps,
            max_samples=samples,
            seed=args.seed,
            upload=not args.no_upload,
            force=args.force,
            eval_frac=eval_frac,
            keep_checkpoints=args.keep_checkpoints,
            holdout_tail=args.holdout_tail,
            time_budget_hours=args.hours,
            save_total_limit=args.save_total_limit,
            placeholder_target=args.placeholder_target,
        )
        results.append(res)
        if not args.no_report:
            update_run_report(results, report_dir=args.report_dir)
        if idx < len(models):
            avg_sec = (time.time() - run_start) / idx
            eta_hours = avg_sec * (len(models) - idx) / 3600
            logger.info(
                f"⏱ avg {avg_sec / 60:.1f} min/model · ETA for {len(models) - idx} remaining: ~{eta_hours:.1f} h"
            )

    logger.info(f"LoRA Zoo run finished: {len(models)} model(s) processed.")

    failed_ids = [str(r.get("id")) for r in results if r.get("status") == "FAILED"]
    if failed_ids:
        logger.error(f"{len(failed_ids)} model(s) failed: {', '.join(failed_ids)}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
