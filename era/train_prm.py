#!/usr/bin/env python3
"""
Reward Model Training Script with Long Context Support

Supports sequence parallelism via DeepSpeed Ulysses for training on very long sequences.
"""

import argparse
from datasets import load_dataset
import datasets
from transformers import AutoTokenizer, TrainerCallback, TrainerState, TrainerControl, TrainingArguments
from trl import RewardTrainer, RewardConfig
from peft import LoraConfig
from accelerate import Accelerator
from accelerate.utils import ParallelismConfig, DeepSpeedSequenceParallelConfig
from dataclasses import dataclass
from typing import Any, Dict, List
import torch
import torch.nn as nn


class ProfilerCallback(TrainerCallback):
    """
    Runs torch.profiler for a few steps and saves a Chrome trace + summary.
    Set --profile_steps to the number of steps to profile (default 3).
    The trace is saved to <output_dir>/profiler/ and can be opened with:
      - chrome://tracing  (load the .json.gz file)
      - tensorboard --logdir <output_dir>/profiler
    """

    def __init__(self, profile_steps: int = 3, output_dir: str = "."):
        self.profile_steps = profile_steps
        self.output_dir = output_dir
        self._profiler = None
        self._step = 0

    def on_train_begin(self, args, state, control, **kwargs):
        import os
        trace_dir = os.path.join(self.output_dir, "profiler")
        os.makedirs(trace_dir, exist_ok=True)
        self._trace_dir = trace_dir
        self._profiler = torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ],
            schedule=torch.profiler.schedule(
                wait=1,       # skip 1 step (warmup jit/compilation noise)
                warmup=1,     # 1 warmup step (profiler active but not recorded)
                active=self.profile_steps,
                repeat=1,
            ),
            record_shapes=True,
            profile_memory=True,
            with_stack=False,   # set True for full python stacks (much larger trace)
            on_trace_ready=torch.profiler.tensorboard_trace_handler(trace_dir),
        )
        self._profiler.__enter__()
        print(f"[Profiler] Started. Will profile {self.profile_steps} steps. "
              f"Trace → {trace_dir}", flush=True)

    def on_step_end(self, args, state, control, **kwargs):
        if self._profiler is None:
            return
        self._profiler.step()
        self._step += 1
        # After wait+warmup+active steps, print summary and stop
        if self._step == 1 + 1 + self.profile_steps:
            self._profiler.__exit__(None, None, None)
            print(f"\n[Profiler] Done. Key averages (CUDA time, sorted):", flush=True)
            print(self._profiler.key_averages().table(
                sort_by="cuda_time_total", row_limit=20
            ))
            self._profiler = None

    def on_train_end(self, args, state, control, **kwargs):
        if self._profiler is not None:
            self._profiler.__exit__(None, None, None)
            self._profiler = None


class VerboseCallback(TrainerCallback):
    def on_train_begin(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs):
        if not state.is_local_process_zero:
            return
        print(f"\n{'='*60}")
        print(f"Training started")
        print(f"  Total steps:      {state.max_steps}")
        print(f"  Epochs:           {args.num_train_epochs}")
        print(f"  Batch size/device:{args.per_device_train_batch_size}")
        print(f"  Grad accum steps: {args.gradient_accumulation_steps}")
        print(f"  LR:               {args.learning_rate}")
        print(f"{'='*60}\n")

    def on_epoch_begin(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs):
        if not state.is_local_process_zero:
            return
        print(f"\n--- Epoch {int(state.epoch) + 1} / {int(args.num_train_epochs)} ---")

    def on_step_begin(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs):
        if not state.is_local_process_zero:
            return
        if state.global_step % args.logging_steps == 0:
            if torch.cuda.is_available():
                mem = torch.cuda.memory_allocated() / 1e9
                mem_reserved = torch.cuda.memory_reserved() / 1e9
                print(f"[step {state.global_step}/{state.max_steps}] "
                      f"GPU mem: {mem:.1f}GB alloc / {mem_reserved:.1f}GB reserved", flush=True)

    def on_log(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, logs=None, **kwargs):
        if logs is None or not state.is_local_process_zero:
            return
        step = state.global_step
        total = state.max_steps
        pct = 100.0 * step / total if total else 0
        parts = [f"[{step}/{total} = {pct:.1f}%]"]
        for k, v in logs.items():
            parts.append(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}")
        print("  " + "  ".join(parts), flush=True)

    def on_evaluate(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs):
        if not state.is_local_process_zero:
            return
        print(f"\n[step {state.global_step}] Running evaluation...", flush=True)

    def on_save(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs):
        if not state.is_local_process_zero:
            return
        print(f"[step {state.global_step}] Saving checkpoint to {args.output_dir}", flush=True)

    def on_train_end(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs):
        if not state.is_local_process_zero:
            return
        print(f"\n{'='*60}")
        print(f"Training complete. Best metric: {state.best_metric}")
        print(f"{'='*60}\n")


class SPRewardTrainer(RewardTrainer):
    """
    RewardTrainer subclass for DeepSpeed Ulysses sequence parallelism.

    Two key issues with vanilla RewardTrainer + Ulysses:
    1. RewardTrainer concatenates chosen+rejected, doubling batch size to 2.
       Ulysses asserts batch == 1, so we split into two separate forward passes.
    2. HF Trainer's DistributedSampler gives each of the 8 SP ranks a *different*
       sample. We override _get_train_sampler so all SP ranks see the same data
       (they split the sequence, not the data).

    With DP+SP (sp_size < world_size):
      - Within each SP group: all ranks process the *same* sample (sequence sharded)
      - Across DP groups: different groups process *different* samples (data parallelism)
    SP groups are assumed contiguous: group 0 = [0..sp_size-1], group 1 = [sp_size..2*sp_size-1], ...
    So dp_rank = global_rank // sp_size.
    """

    def __init__(self, sp_size: int = 1, debug: bool = False, **kwargs):
        self.sp_size = sp_size
        self.debug = debug
        self._sp_inputs_broadcast_done = False
        super().__init__(**kwargs)

    def _get_train_sampler(self, dataset=None):
        """Partition data across DP groups; all ranks within an SP group get the same sample."""
        dataset = dataset if dataset is not None else self.train_dataset
        if dataset is None:
            return None

        import os
        world_size = int(os.environ.get("WORLD_SIZE", 1))
        global_rank = int(os.environ.get("RANK", 0))
        dp_size = world_size // self.sp_size        # number of independent data-parallel replicas
        dp_rank = global_rank // self.sp_size       # which DP replica this rank belongs to

        if dp_size <= 1:
            # Single DP group: all ranks see the same data, no partitioning needed.
            generator = torch.Generator()
            generator.manual_seed(self.args.seed)
            return torch.utils.data.RandomSampler(dataset, generator=generator)
        else:
            # Multiple DP groups: partition dataset across groups; within each group all
            # SP ranks use the same shard (dp_rank), so they load the same samples.
            return torch.utils.data.DistributedSampler(
                dataset,
                num_replicas=dp_size,
                rank=dp_rank,
                seed=self.args.seed,
                drop_last=self.args.dataloader_drop_last,
            )

    def training_step(self, model, inputs, num_items_in_batch=None):
        inputs = self._shard_inputs_for_sp(inputs)
        return super().training_step(model, inputs, num_items_in_batch)

    def _shard_inputs_for_sp(self, inputs):
        try:
            from deepspeed.utils import groups as ds_groups
            sp_rank = ds_groups._get_sequence_parallel_rank()
            sp_size = ds_groups._get_sequence_parallel_world_size()
            sp_group = ds_groups._get_sequence_parallel_group()
        except Exception:
            return inputs  # DS not initialized or SP disabled

        if sp_size <= 1:
            return inputs

        src_rank = torch.distributed.get_global_rank(sp_group, 0)
        device = inputs["input_ids"].device

        # Step 1: Broadcast seq_len from rank 0 so all ranks can allocate
        # same-shape buffers. _get_train_sampler already ensures same data,
        # but this is a safety net in case collation produces different lengths.
        seq_len_t = torch.tensor([inputs["input_ids"].shape[1]], device=device, dtype=torch.long)
        torch.distributed.broadcast(seq_len_t, src=src_rank, group=sp_group)
        target_seq_len = int(seq_len_t.item())

        # Step 2: If shapes differ, pad to target_seq_len before the data broadcast.
        # (NCCL broadcast works on flat bytes — it won't resize buffers.)
        local_seq_len = inputs["input_ids"].shape[1]
        if local_seq_len != target_seq_len:
            pad_len = target_seq_len - local_seq_len
            padded = {}
            for key, val in inputs.items():
                if isinstance(val, torch.Tensor) and val.dim() == 2 and val.shape[1] == local_seq_len:
                    if pad_len > 0:
                        padding = torch.zeros(val.shape[0], pad_len, dtype=val.dtype, device=device)
                        padded[key] = torch.cat([val, padding], dim=1).contiguous()
                    else:
                        padded[key] = val[:, :target_seq_len].contiguous()
                else:
                    padded[key] = val
            inputs = padded

        # Step 3: Broadcast rank 0's data to all SP ranks (same shape now).
        for key, val in inputs.items():
            if isinstance(val, torch.Tensor):
                torch.distributed.broadcast(val, src=src_rank, group=sp_group)

        # Step 4: Shard the sequence dimension across SP ranks.
        seq_len = inputs["input_ids"].shape[1]
        shard_len = seq_len // sp_size
        start = sp_rank * shard_len
        sharded = {}
        for key, val in inputs.items():
            if isinstance(val, torch.Tensor) and val.dim() == 2 and val.shape[1] == seq_len:
                sharded[key] = val[:, start:start + shard_len].contiguous()
            else:
                sharded[key] = val

        if not self._sp_inputs_broadcast_done:
            print(f"[SP] Sequence sharding active: seq_len={seq_len}, shard_len={shard_len}, sp_rank={sp_rank}", flush=True)
            self._sp_inputs_broadcast_done = True

        return sharded

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        # TRL's RewardDataCollatorWithPadding concatenates chosen+rejected into a single
        # input_ids tensor (first half=chosen, second half=rejected).  DeepSpeed Ulysses SP
        # requires batch size = 1 throughout, so we split and run two separate forward passes.
        import time
        bsz = inputs["input_ids"].shape[0] // 2
        seq_len = inputs["input_ids"].shape[1]
        chosen_inputs = {k: v[:bsz] for k, v in inputs.items() if k != "margin"}
        rejected_inputs = {k: v[bsz:] for k, v in inputs.items() if k != "margin"}

        t0 = time.perf_counter()
        rewards_chosen = model(**chosen_inputs).logits.squeeze(-1)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        rewards_rejected = model(**rejected_inputs).logits.squeeze(-1)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t2 = time.perf_counter()
        if self.debug:
            print(f"[compute_loss] seq_len={seq_len}  "
                  f"chosen_fwd={t1-t0:.2f}s  rejected_fwd={t2-t1:.2f}s", flush=True)

        margin = inputs.get("margin", None)
        if margin is not None:
            loss = -nn.functional.logsigmoid(rewards_chosen - rewards_rejected - margin).mean()
        else:
            loss = -nn.functional.logsigmoid(rewards_chosen - rewards_rejected).mean()

        if self.args.center_rewards_coefficient is not None:
            loss += self.args.center_rewards_coefficient * torch.mean((rewards_chosen + rewards_rejected) ** 2)

        if return_outputs:
            return loss, {"rewards_chosen": rewards_chosen, "rewards_rejected": rewards_rejected}
        return loss

def parse_args():
    parser = argparse.ArgumentParser(description="Train a reward model")

    # Core arguments
    parser.add_argument("--model", type=str, required=True, help="Base model path or HF model ID")
    parser.add_argument("--dataset", type=str, required=True, help="Dataset path or HF dataset ID")
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory for model")

    # Training hyperparameters
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--learning_rate", type=float, default=1e-5)
    parser.add_argument("--max_length", type=int, default=None)
    parser.add_argument("--warmup_ratio", type=float, default=0.1)

    # LoRA (optional)
    parser.add_argument("--use_lora", action="store_true", help="Use LoRA for efficient training")
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)

    # Sequence parallelism for long contexts
    parser.add_argument("--sp_size", type=int, default=1,
                        help="Sequence parallelism degree (1=disabled). Must divide num_attention_heads.")

    # Misc
    parser.add_argument("--bf16", action="store_true", default=True)
    parser.add_argument("--gradient_checkpointing", action="store_true")
    parser.add_argument("--eval_split", type=str, default=None, help="Eval split name if available")
    parser.add_argument("--logging_steps", type=int, default=10)
    parser.add_argument("--save_steps", type=int, default=500)
    parser.add_argument("--profile_steps", type=int, default=0,
                        help="If >0, profile this many training steps with torch.profiler")
    parser.add_argument("--debug", action="store_true", help="Enable verbose debug logging")

    return parser.parse_args()


def main():
    args = parse_args()

    import os
    rank0_print = print if int(os.environ.get("RANK", 0)) == 0 else lambda *a, **k: None

    # Load dataset

    # if args.dataset is jsonl
    if args.dataset.endswith(".jsonl"):
        import pandas as pd
        from datasets import Dataset, DatasetDict

        df = pd.read_json(args.dataset, lines=True)
        dataset = DatasetDict()
        dataset["train"] = Dataset.from_pandas(df, split='train')
        # dataset = load_dataset("json", data_files={"train": args.dataset})
    else:
        dataset = load_dataset(args.dataset)
    train_dataset = dataset["train"]
    eval_dataset = dataset.get(args.eval_split) if args.eval_split else None

    # Setup sequence parallelism if requested
    parallelism_config = None
    if args.sp_size > 1:
        # CRITICAL: RewardTrainer concatenates chosen/rejected samples internally
        # If we set per_device_train_batch_size=N, the actual batch becomes 2*N
        # So we must set batch_size=1 to get effective batch_size=2 after concatenation
        rank0_print(f"Note: RewardTrainer concatenates chosen/rejected samples internally")
        rank0_print(f"Setting batch_size=1 (becomes effective batch_size=2 after concatenation)")
        args.batch_size = 1

        world_size = int(os.environ.get("WORLD_SIZE", 1))
        dp_shard_size = world_size // args.sp_size
        rank0_print(f"world_size={world_size}  sp_size={args.sp_size}  dp_shard_size={dp_shard_size}")

        parallelism_config = ParallelismConfig(
            sp_backend="deepspeed",
            sp_size=args.sp_size,
            dp_shard_size=dp_shard_size,
            sp_handler=DeepSpeedSequenceParallelConfig(
                sp_seq_length_is_variable=True,
                sp_attn_implementation="flash_attention_2",
            ),
        )
        # accelerator = Accelerator(parallelism_config=parallelism_config)

    # LoRA config
    peft_config = None
    if args.use_lora:
        peft_config = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
            modules_to_save=["score"],  # Important: include reward head
            task_type="SEQ_CLS",
        )

    # For Ulysses SP, each sequence must be divisible by sp_size so every rank
    # gets a non-empty, equal-length shard. FlashAttention also prefers multiples
    # of 64. Use lcm(sp_size, 64) to satisfy both.
    import math
    sp_pad_multiple = math.lcm(args.sp_size, 64) if args.sp_size > 1 else None

    # Training config
    training_args = RewardConfig(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        max_length=args.max_length,
        warmup_ratio=args.warmup_ratio,
        bf16=args.bf16,
        parallelism_config=parallelism_config,
        gradient_checkpointing=args.gradient_checkpointing,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        save_total_limit=2,
        remove_unused_columns=True,
        report_to="wandb",
        center_rewards_coefficient=0.01,  # Helps prevent reward hacking
        model_init_kwargs={
            "torch_dtype": "bfloat16",
            "attn_implementation": "flash_attention_2",
        } if args.bf16 else {"attn_implementation": "flash_attention_2"},
        dataset_num_proc=1 if args.sp_size > 1 else None,
        pad_to_multiple_of=sp_pad_multiple,
    )

    # Initialize trainer
    trainer_cls = SPRewardTrainer if args.sp_size > 1 else RewardTrainer
    trainer_kwargs = dict(
        model=args.model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        peft_config=peft_config,
        callbacks=[
            VerboseCallback(),
            *([ ProfilerCallback(profile_steps=args.profile_steps, output_dir=args.output_dir) ]
              if args.profile_steps > 0 else []),
        ],
    )
    if args.sp_size > 1:
        trainer_kwargs["sp_size"] = args.sp_size
        trainer_kwargs["debug"] = args.debug
    trainer = trainer_cls(**trainer_kwargs)

    # Verify Ulysses SP is actually applied when expected.
    # Ulysses works by overriding ALL_ATTENTION_FUNCTIONS in transformers (not by
    # replacing module types), so we check the attention function registry.
    if args.sp_size > 1:
        try:
            from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
            patched = any(
                "deepspeed" in getattr(fn, "__module__", "") or "ulysses" in getattr(fn, "__qualname__", "").lower()
                for fn in ALL_ATTENTION_FUNCTIONS.values()
            )
            if patched:
                rank0_print(f"[SP] Ulysses active — ALL_ATTENTION_FUNCTIONS patched by DeepSpeed")
            else:
                rank0_print("[SP] WARNING: ALL_ATTENTION_FUNCTIONS not patched — Ulysses SP is NOT active!")
                rank0_print(f"[SP] Distributed backend: {trainer.accelerator.distributed_type}")
                fns = {k: getattr(v, '__module__', '?') for k, v in ALL_ATTENTION_FUNCTIONS.items()}
                rank0_print(f"[SP] Current attention functions: {fns}")
        except ImportError:
            rank0_print("[SP] Could not import ALL_ATTENTION_FUNCTIONS to verify SP")

    # Print effective batch size before training (rank 0 only)
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    if int(os.environ.get("RANK", 0)) == 0:
        dp_size = world_size // args.sp_size if args.sp_size > 1 else world_size
        effective_batch_size = args.batch_size * args.gradient_accumulation_steps * dp_size
        print(f"\n{'='*60}")
        print(f"Effective batch size breakdown:")
        print(f"  per_device_batch_size:       {args.batch_size}")
        print(f"  gradient_accumulation_steps: {args.gradient_accumulation_steps}")
        print(f"  dp_size (data-parallel):     {dp_size}")
        print(f"  sp_size (seq-parallel):      {args.sp_size}")
        print(f"  world_size:                  {world_size}")
        print(f"  => effective batch size:     {effective_batch_size} preference pairs/step")
        print(f"{'='*60}\n")

    # Train
    trainer.train()

    # Save
    trainer.save_model(args.output_dir)


if __name__ == "__main__":
    main()
