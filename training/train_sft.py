"""
GO-KGC (Grounded Ontology-based Knowledge Graph Construction from Text) — SFT
=============================================================================
Trains a LoRA adapter on (messages, completion) pairs from the grounded
JSONL. At the end of every epoch the adapter is saved to
<output_dir>/epoch_adapters/epoch-N, and a background process
(merge_and_push.py) merges it into the base model on CPU and pushes the
merged model to the Hub, so the GPU keeps training meanwhile. Evaluation of
the pushed epochs is done separately. The best epoch's merged checkpoint is
what you point train_grpo.py's --LLM_model at for the "with SFT warm-start"
ablation arm; point it at the raw base model for "without".

Hub layout (--hub_layout):
  repo      one repo per epoch: <push_to_hub_repo>-epoch1, -epoch2, ...  (default)
  revision  one repo, one branch per epoch: <push_to_hub_repo>@epoch-1, ...

Restarts: with --resume, training continues from the latest step checkpoint,
and any saved epoch adapter without a pushed.json marker (e.g. the job hit
its time limit mid-upload) is pushed again before training resumes.

Data (from compile_extraction_prompts_detailed_schema.py and compile_linking_prompts.py):
  --train_data   train file(s): extraction messages file (index, category, messages,
                 completion) and/or linking file (<split>_linking_messages.jsonl)
  --val_data     dev file(s), used for eval loss
  --sanity_data  dev file(s) for the generation sanity check: the extraction FULL file
                 (needs gold triplets/anchors and the schema) and/or the linking file
                 (it already has correct_answer and candidates). Defaults to --val_data,
                 so pass it when --val_data contains an extraction messages file and
                 --sanity_check_n > 0. The full files also work for
                 --train_data/--val_data, since they contain messages and completion.

Each data option takes one or more files. To train one model on both tasks, give an
extraction and a linking file, e.g.
  --train_data  train_messages.jsonl train_linking_messages.jsonl
  --val_data    dev_messages.jsonl   dev_linking_messages.jsonl
  --sanity_data dev_full.jsonl       dev_linking_messages.jsonl
The rows are combined into one training set (shuffled by the trainer); the task of
each file is detected from its fields.

Eval loss per task: when --val_data contains both tasks, each task is evaluated on its
own rows and logged separately (eval/extraction_loss, eval/linking_loss in TensorBoard,
eval_extraction_loss / eval_linking_loss in the log), and so are TRL's token accuracy and
entropy (eval/extraction_mean_token_accuracy, eval/linking_mean_token_accuracy, ...). With a single task the metric stays
eval/loss, as before. --eval_steps N evaluates every N steps instead of once per epoch.

Multi-GPU (FSDP): launch with an accelerate FSDP config, e.g.
  accelerate launch --config_file training/fsdp_4gpu.yaml training/train_sft.py ...
With several processes the script then
  - loads the model without device_map (FSDP shards it over the GPUs),
  - wraps the LoRA layers in their own FSDP units (PEFT's fsdp_auto_wrap_policy),
  - saves each epoch adapter jointly from all processes (process 0 writes it, then pushes),
  - skips the generation sanity check (generation with a sharded model is very slow);
    the per-task eval losses remain. The rendered training examples are still printed.
Step checkpoints for --resume contain only the adapter (and optimizer state), not the
base model. With a single process nothing changes: device_map="auto" as before.

Requires trl >= 0.12 for SFTConfig's `assistant_only_loss`. If your
installed trl is older, replace that argument with a
DataCollatorForCompletionOnlyLM passed as `data_collator=...` instead —
check `python -c "import trl; print(trl.__version__)"` before running.
"""

import argparse
import json
import os
import subprocess
import sys

import torch
from huggingface_hub import login
from peft import LoraConfig
from torch.utils.tensorboard import SummaryWriter
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
from transformers.trainer_utils import get_last_checkpoint
from trl import SFTConfig, SFTTrainer

# data.py and parsing.py sit next to this script
from data import (_category_from_index, _read_jsonl, clean_completion, detect_task, load_sanity_dataset,
                  load_sft_dataset)
from parsing import linking_correct, parse_grounded_output, parse_linking_output

login(token=os.environ["HF_TOKEN"])

# Several cooperating processes (multi-GPU with FSDP or DDP)? Asked from accelerate, the same
# source the trainer uses, so this agrees with what the trainer will actually do.
from accelerate import PartialState
_STATE = PartialState()
WORLD_SIZE = _STATE.num_processes
DISTRIBUTED = WORLD_SIZE > 1
IS_MAIN_PROCESS = _STATE.is_main_process


def _print_data_sanity_check(data_paths, tokenizer, n, max_length, strip_completion_keys=("span",)):
    """Prints the first `n` training examples exactly as they'll be
    rendered and tokenized (prompt + gold completion, with `span` and any
    other `strip_completion_keys` already removed — matching what
    load_sft_dataset actually trains on), with a token count against
    `max_length` so silent truncation shows up before training starts
    rather than being discovered mid-run. With several files, the first `n` of
    each file are shown."""
    samples = [s for path in data_paths for s in _read_jsonl(path)[:n]]
    for i, s in enumerate(samples):
        completion = clean_completion(s["completion"], strip_keys=strip_completion_keys)
        full_messages = list(s["messages"]) + [{"role": "assistant", "content": completion}]
        rendered_full = tokenizer.apply_chat_template(
            full_messages, tokenize=False, add_generation_prompt=False, enable_thinking=False,
        )
        rendered_prompt = tokenizer.apply_chat_template(
            s["messages"], tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        n_prompt_tok = len(tokenizer.encode(rendered_prompt, add_special_tokens=False))
        n_full_tok = len(tokenizer.encode(rendered_full, add_special_tokens=False))

        print(f"\n{'=' * 70}\n[sanity check] train example {i}  (task={detect_task(s)}, "
              f"category={s.get('category') or _category_from_index(s.get('index'))})", flush=True)
        print(
            f"prompt tokens: {n_prompt_tok}  |  full (prompt+completion) tokens: {n_full_tok}  "
            f"|  max_length: {max_length}"
            + ("  <-- WILL BE TRUNCATED" if n_full_tok > max_length else ""),
            flush=True,
        )
        print("--- rendered input (assistant_only_loss masks everything up to the assistant turn) ---", flush=True)
        print(rendered_full, flush=True)


class GenerationSanityCallback(TrainerCallback):
    """Generates on a few fixed dev examples before training starts and at
    every eval, printing the raw output + parsed scores next to the gold
    answer, and logging the same to TensorBoard (scalars under sanity/, full
    text under sanity/samples). Lets you watch training quality progress from
    the same run instead of a separate script or waiting for the full job to finish.

    Takes one or more dev files and uses the first `n` examples of each:
      extraction  format_score and n_triplets   (sanity/format_score_exI, sanity/n_triplets_exI)
      linking     format_score and correct       (sanity/linking_format_score_exI,
                                                  sanity/linking_correct_exI)
    """

    def __init__(self, tokenizer, val_data_paths, log_dir, n=2, max_new_tokens=2048,
                 linking_max_new_tokens=32):
        self.tokenizer = tokenizer
        self.max_new_tokens = max_new_tokens
        self.linking_max_new_tokens = linking_max_new_tokens   # an answer is one ID or one short phrase
        self.writer = SummaryWriter(log_dir=log_dir)
        if isinstance(val_data_paths, str):
            val_data_paths = [val_data_paths]
        self.samples = []   # (task, row)
        for path in val_data_paths:
            dataset, task = load_sanity_dataset(path, tokenizer)
            self.samples += [(task, row) for row in dataset.select(range(min(n, len(dataset))))]

    def _generate(self, model, prompt, max_new_tokens):
        inputs = self.tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
            )
        return self.tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)

    def _run(self, model, step, tag):
        was_training = model.training
        model.eval()
        blobs = []
        counter = {"extraction": 0, "linking": 0}
        for task, row in self.samples:
            i = counter[task]
            counter[task] += 1
            if task == "extraction":
                gen_text = self._generate(model, row["prompt"], self.max_new_tokens)
                _, triplets, format_score = parse_grounded_output(gen_text)
                n_triplets = len(triplets) if triplets else 0

                print(f"\n[sanity check | {tag} | step {step}] example {i} (category={row['category']})", flush=True)
                print(f"  format_score={format_score:.2f}  n_triplets={n_triplets}", flush=True)
                print(f"  generated: {gen_text}", flush=True)

                self.writer.add_scalar(f"sanity/format_score_ex{i}", format_score, step)
                self.writer.add_scalar(f"sanity/n_triplets_ex{i}", n_triplets, step)
                blobs.append(
                    f"### example {i} (category={row['category']})\n\n"
                    f"**generated:**\n```\n{gen_text}\n```\n\n"
                    f"**gold:**\n```\n{row['triplets_json']}\n```"
                )
            else:
                gen_text = self._generate(model, row["prompt"], self.linking_max_new_tokens)
                prediction, format_score = parse_linking_output(gen_text, json.loads(row["candidates_json"]))
                correct = linking_correct(prediction, row["correct_answer"]) if format_score > 0 else 0.0

                print(f"\n[sanity check | {tag} | step {step}] linking example {i} "
                      f"({row['mention_id']}, {row['label_type']})", flush=True)
                print(f"  format_score={format_score:.2f}  correct={correct:.0f}  "
                      f"prediction={prediction!r}  correct_answer={row['correct_answer']!r}", flush=True)
                print(f"  generated: {gen_text}", flush=True)

                self.writer.add_scalar(f"sanity/linking_format_score_ex{i}", format_score, step)
                self.writer.add_scalar(f"sanity/linking_correct_ex{i}", correct, step)
                blobs.append(
                    f"### linking example {i} ({row['mention_id']}, {row['label_type']})\n\n"
                    f"**generated:**\n```\n{gen_text}\n```\n\n"
                    f"**correct answer:** `{row['correct_answer']}`"
                )
        self.writer.add_text("sanity/samples", "\n\n---\n\n".join(blobs), step)
        self.writer.flush()
        if was_training:
            model.train()

    def on_train_begin(self, args, state, control, model=None, **kwargs):
        print("\n=== Sanity check: base model generations before any training ===", flush=True)
        self._run(model, step=0, tag="pre-training")
        return control

    def on_evaluate(self, args, state, control, model=None, **kwargs):
        # with one eval set per task, evaluate() fires once per set: generate only once per step
        if getattr(self, "_last_eval_step", None) == state.global_step:
            return control
        self._last_eval_step = state.global_step
        self._run(model, step=state.global_step, tag="eval")
        return control

    def on_train_end(self, args, state, control, **kwargs):
        self.writer.close()


class TaskAwareSFTTrainer(SFTTrainer):
    """SFTTrainer that labels TRL's extra eval metrics (mean_token_accuracy, entropy, ...)
    with the eval set they belong to. With one eval set per task, the trainer already logs
    eval_extraction_loss / eval_linking_loss, but TRL adds its own metrics as plain
    eval_mean_token_accuracy etc., so both tasks would end up on one curve. This renames
    them to eval_<task>_mean_token_accuracy etc. With a single eval set nothing changes.
    If the installed TRL keeps these metrics differently, it falls back to TRL's behaviour."""

    def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix="eval"):
        self._eval_prefix = metric_key_prefix
        try:
            return super().evaluate(eval_dataset=eval_dataset, ignore_keys=ignore_keys,
                                    metric_key_prefix=metric_key_prefix)
        finally:
            self._eval_prefix = None

    def log(self, logs, *args, **kwargs):
        prefix = getattr(self, "_eval_prefix", None)
        store = getattr(self, "_metrics", None)
        if (prefix and prefix != "eval" and not self.model.training
                and isinstance(store, dict) and store.get("eval")):
            logs.update({f"{prefix}_{k}": sum(v) / len(v) for k, v in store["eval"].items() if len(v)})
            store["eval"].clear()
        super().log(logs, *args, **kwargs)


class EpochPushCallback(TrainerCallback):
    """At each epoch end: save the LoRA adapter (+ tokenizer) to
    <output_dir>/epoch_adapters/epoch-N, then start merge_and_push.py for it in
    the background. Only one push runs at a time; the next epoch waits for the
    previous push if it is still running (an epoch takes far longer than a push,
    so in practice it never waits). on_train_end waits for the last push so the
    job does not exit mid-upload."""

    def __init__(self, base_model, output_dir, repo, layout="repo", private=False, blocking=False):
        self.base_model = base_model
        self.adapter_root = os.path.join(output_dir, "epoch_adapters")
        self.repo = repo
        self.layout = layout
        self.private = private
        self.blocking = blocking
        self.proc = None
        self.trainer = None   # set after the trainer is created; needed to save under FSDP
        os.makedirs(self.adapter_root, exist_ok=True)

    def _target(self, epoch):
        if self.layout == "revision":
            return self.repo, f"epoch-{epoch}"
        return f"{self.repo}-epoch{epoch}", None

    def _wait(self):
        if self.proc is not None:
            rc = self.proc.wait()
            if rc != 0:
                print(f"WARNING: merge_and_push exited with code {rc}; see its log in {self.adapter_root}. "
                      f"Re-run it by hand or restart with --resume to retry.", flush=True)
            self.proc = None

    def _push(self, epoch):
        self._wait()
        adapter_dir = os.path.join(self.adapter_root, f"epoch-{epoch}")
        repo, revision = self._target(epoch)
        cmd = [sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "merge_and_push.py"),
               "--base_model", self.base_model, "--adapter_dir", adapter_dir, "--repo", repo]
        if revision:
            cmd += ["--revision", revision]
        if self.private:
            cmd.append("--private")
        log = open(os.path.join(self.adapter_root, f"epoch-{epoch}_push.log"), "a")
        # CUDA_VISIBLE_DEVICES="" keeps the merge on CPU and off the training GPU
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
        print(f"[epoch push] epoch {epoch}: merging + pushing to {repo}"
              + (f"@{revision}" if revision else "") + " in the background", flush=True)
        self.proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
        if self.blocking:
            self._wait()

    def on_train_begin(self, args, state, control, **kwargs):
        if not state.is_world_process_zero:
            return control
        # push any epoch saved earlier whose upload never finished
        for name in sorted(os.listdir(self.adapter_root)):
            d = os.path.join(self.adapter_root, name)
            if name.startswith("epoch-") and os.path.isdir(d) and not os.path.exists(os.path.join(d, "pushed.json")):
                print(f"[epoch push] {name} was saved but not pushed; pushing it now", flush=True)
                self._push(int(name.split("-")[1]))
        return control

    def on_epoch_end(self, args, state, control, model=None, processing_class=None, **kwargs):
        fsdp = self.trainer is not None and getattr(self.trainer, "is_fsdp_enabled", False)
        if not fsdp and not state.is_world_process_zero:
            return control
        epoch = int(round(state.epoch))
        adapter_dir = os.path.join(self.adapter_root, f"epoch-{epoch}")
        # if this epoch is being redone after a restart, drop the old marker so a
        # failed re-push is not mistaken for a successful one
        marker = os.path.join(adapter_dir, "pushed.json")
        if state.is_world_process_zero and os.path.exists(marker):
            os.remove(marker)
        if fsdp:
            # The adapter is sharded over all GPUs: every process takes part in gathering
            # it; process 0 writes it (adapter weights only, plus the tokenizer).
            plugin = self.trainer.accelerator.state.fsdp_plugin
            previous = plugin.state_dict_type
            plugin.set_state_dict_type("FULL_STATE_DICT")
            try:
                self.trainer.save_model(adapter_dir)
            finally:
                plugin.set_state_dict_type(getattr(previous, "name", previous))
            self.trainer.accelerator.wait_for_everyone()
            if not state.is_world_process_zero:
                return control
        else:
            model.save_pretrained(adapter_dir)
            tok = processing_class or kwargs.get("tokenizer")
            if tok is not None:
                tok.save_pretrained(adapter_dir)
        with open(os.path.join(adapter_dir, "trainer_state_at_epoch.json"), "w") as f:
            json.dump({"epoch": epoch, "global_step": state.global_step,
                       "log_history": state.log_history}, f, indent=2)
        self._push(epoch)
        return control

    def on_train_end(self, args, state, control, **kwargs):
        if state.is_world_process_zero:
            print("[epoch push] waiting for the last push to finish...", flush=True)
            self._wait()
        return control


def main():
    parser = argparse.ArgumentParser(description="GO-KGC SFT training")
    parser.add_argument("--LLM_model", type=str, default="Qwen/Qwen3-8B")
    parser.add_argument("--train_data", type=str, nargs="+", default=["my_jsonl_data/train_messages.jsonl"],
                        help="One or more files for training: extraction messages (or full) file and/or "
                             "linking file. Several files are combined into one training set.")
    parser.add_argument("--val_data", type=str, nargs="+", default=["my_jsonl_data/dev_messages.jsonl"],
                        help="One or more files for eval loss (same kinds as --train_data).")
    parser.add_argument("--sanity_data", type=str, nargs="+", default=None,
                        help="Dev file(s) for the generation sanity check: the extraction FULL file (needs gold "
                             "triplets/anchors and the schema) and/or a linking file. Defaults to --val_data.")
    parser.add_argument("--output_dir", type=str, default="sft_output")
    parser.add_argument("--logging_dir", type=str, default=None, help="Where TensorBoard logs are written. Defaults to <output_dir>/logs; pass your own path (e.g. a synced/mounted directory) to separate logs from checkpoints.")
    parser.add_argument("--ftuned_model_name", type=str, default="Qwen/Qwen3-8B-grounded-sft")
    parser.add_argument("--num_train_epochs", type=int, default=1)
    parser.add_argument("--per_device_train_batch_size", type=int, default=2)
    parser.add_argument("--per_device_eval_batch_size", type=int, default=None,
                         help="Defaults to --per_device_train_batch_size. HF's own default is 8 regardless of the "
                              "train batch size, which silently runs eval at a much larger batch than training was "
                              "tuned for — that mismatch is what OOMs eval even when training itself fits fine.")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=8)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--max_length", type=int, default=8000)
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--push_to_hub_repo", type=str, default=None, help="e.g. FinaPolat/Qwen3-8B-grounded-sft; defaults to FinaPolat/<ftuned_model_name>. Epoch suffixes are added per --hub_layout.")
    parser.add_argument("--hub_layout", choices=["repo", "revision"], default="repo",
                        help="repo: one repo per epoch (<repo>-epochN). revision: one repo with a branch per epoch (epoch-N).")
    parser.add_argument("--hub_private", action="store_true", help="Create the Hub repos as private.")
    parser.add_argument("--blocking_push", action="store_true",
                        help="Wait for each epoch's merge+push before continuing training (default: run it in the background).")
    parser.add_argument("--eval_steps", type=int, default=None,
                        help="Evaluate (eval loss per task + generation sanity check) every N steps. "
                             "Default: once per epoch.")
    parser.add_argument("--save_steps", type=int, default=50,
                        help="Step checkpoints for --resume after a time-out. Epoch adapters are saved separately and never deleted.")
    parser.add_argument("--sanity_check_n", type=int, default=2, help="Print N rendered training examples before training, and generate on N dev examples at train start + every eval so you can watch quality progress. 0 disables both.")
    parser.add_argument("--resume", action="store_true", help="Resume from the latest checkpoint in --output_dir if one exists. Safe to always pass — falls back to a fresh start if none is found yet.")
    args = parser.parse_args()

    print("\nArguments:", flush=True)
    for k, v in vars(args).items():
        print(f"{k}: {v}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.LLM_model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
        print("WARNING: tokenizer has no pad token; using eos_token as fallback.")

    print("Loading SFT datasets...", flush=True)
    train_dataset = load_sft_dataset(args.train_data, tokenizer=tokenizer, max_length=args.max_length)
    eval_dataset = load_sft_dataset(args.val_data, tokenizer=tokenizer, max_length=args.max_length)
    task_counts = lambda ds: {t: ds["task"].count(t) for t in sorted(set(ds["task"]))}
    print(f"  train: {len(train_dataset)} rows {task_counts(train_dataset)}, "
          f"eval: {len(eval_dataset)} rows {task_counts(eval_dataset)}", flush=True)
    eval_tasks = sorted(set(eval_dataset["task"]))
    if len(eval_tasks) > 1:
        # one eval set per task -> the trainer logs eval_<task>_loss for each
        eval_dataset = {t: eval_dataset.filter(lambda r, t=t: r["task"] == t) for t in eval_tasks}
        print(f"  eval loss is reported per task: " + ", ".join(f"eval_{t}_loss" for t in eval_tasks), flush=True)

    if args.sanity_check_n > 0:
        for sanity_path in args.sanity_data or args.val_data:
            first = _read_jsonl(sanity_path)[:1]
            if not first:
                continue
            if detect_task(first[0]) == "linking":
                if not {"correct_answer", "candidates"} <= set(first[0]):
                    raise SystemExit(
                        f"--sanity_check_n > 0: {sanity_path} looks like a linking file but lacks "
                        f"correct_answer/candidates. Recompile it with compile_linking_prompts.py."
                    )
            elif not {"triplets", "anchors", "input_text"} <= set(first[0]):
                raise SystemExit(
                    f"--sanity_check_n > 0 needs the full dev file for extraction, but {sanity_path} looks like "
                    f"a messages file. Pass --sanity_data <dev_full.jsonl> (plus the linking dev file, if you "
                    f"train on linking), or --sanity_check_n 0 to skip the check."
                )
        if IS_MAIN_PROCESS:
            print(f"\n=== Sanity check: rendering first {args.sanity_check_n} training example(s) ===", flush=True)
            _print_data_sanity_check(args.train_data, tokenizer, args.sanity_check_n, args.max_length)

    print(f"Loading base model: {args.LLM_model}"
          + (f" (distributed over {WORLD_SIZE} processes)" if DISTRIBUTED else ""), flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.LLM_model,
        torch_dtype=torch.bfloat16,
        # one process: spread over the visible GPUs; several processes: FSDP places the shards
        device_map=None if DISTRIBUTED else "auto",
    )
    if hasattr(model.config, "enable_thinking"):
        model.config.enable_thinking = False

    peft_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )

    sft_config = SFTConfig(
        output_dir=args.output_dir,
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size or args.per_device_train_batch_size,
        eval_accumulation_steps=1,  # move eval logits to CPU after every batch instead of holding the whole
                                    # eval pass on GPU — cheap insurance against OOM near the end of a long eval set
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        max_length=args.max_length,
        packing=False,
        assistant_only_loss=True,  # mask prompt tokens; only train on the assistant's completion
        bf16=True,
        gradient_checkpointing=True,
        # non-reentrant checkpointing is required with FSDP + LoRA
        gradient_checkpointing_kwargs={"use_reentrant": False} if DISTRIBUTED else None,
        logging_steps=50,
        eval_strategy="steps" if args.eval_steps else "epoch",   # eval loss once per epoch by default;
        eval_steps=args.eval_steps,                               # task metrics come from the separate evaluation
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=3,
        report_to="tensorboard",
        logging_dir=args.logging_dir or os.path.join(args.output_dir, "logs"),
    )

    trainer = TaskAwareSFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
    )

    if trainer.is_fsdp_enabled:
        # LoRA layers get their own FSDP units (trainable and frozen parameters cannot share one)
        from peft.utils.other import fsdp_auto_wrap_policy
        trainer.accelerator.state.fsdp_plugin.auto_wrap_policy = fsdp_auto_wrap_policy(trainer.model)
        print(f"FSDP enabled on {WORLD_SIZE} processes", flush=True)

    if args.sanity_check_n > 0 and DISTRIBUTED:
        print("Note: the generation sanity check is skipped with several processes; "
              "watch the per-task eval losses instead.", flush=True)
    elif args.sanity_check_n > 0:
        trainer.add_callback(GenerationSanityCallback(
            tokenizer=tokenizer,
            val_data_paths=args.sanity_data or args.val_data,
            log_dir=sft_config.logging_dir,
            n=args.sanity_check_n,
        ))

    repo = args.push_to_hub_repo or f"FinaPolat/{args.ftuned_model_name}"
    push_callback = EpochPushCallback(
        base_model=args.LLM_model,
        output_dir=args.output_dir,
        repo=repo,
        layout=args.hub_layout,
        private=args.hub_private,
        blocking=args.blocking_push,
    )
    push_callback.trainer = trainer
    trainer.add_callback(push_callback)

    resume_checkpoint = None
    if args.resume:
        if os.path.isdir(args.output_dir):
            resume_checkpoint = get_last_checkpoint(args.output_dir)
        if resume_checkpoint:
            print(f"--resume: found checkpoint {resume_checkpoint}", flush=True)
        else:
            print(f"--resume was set but no checkpoint found in '{args.output_dir}'; starting fresh.", flush=True)

    print("\nStarting SFT...", flush=True)
    trainer.train(resume_from_checkpoint=resume_checkpoint)

    names = [f"{repo}@epoch-{e}" if args.hub_layout == "revision" else f"{repo}-epoch{e}"
             for e in range(1, int(round(trainer.state.epoch)) + 1)]
    print("\nTraining finished. Merged checkpoints per epoch:", flush=True)
    for n in names:
        print(f"  {n}", flush=True)
    print("Evaluate them on dev, then use the best one for further training.", flush=True)

if __name__ == "__main__":
    main()