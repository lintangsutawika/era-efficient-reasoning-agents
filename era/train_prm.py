#!/usr/bin/env python3
"""
Reward Model Training Script with CausalLM-based Scoring

Uses a CausalLM model with token-based scoring (like Qwen3-Reranker) instead of
SequenceClassification. This approach is more compatible with tensor parallelism
and context parallelism.

Launch with: accelerate launch --config_file era/tensor_parallel_8.yaml era/train_prm.py ...
"""

import argparse
import os
from datasets import load_dataset, Dataset, DatasetDict
from trl import RewardConfig
from peft import LoraConfig

from trl import RewardTrainer
from reward_trainer import CausalLMRewardTrainer


def parse_args():
    parser = argparse.ArgumentParser(description="Train a reward model with CausalLM scoring")

    # Core arguments
    parser.add_argument("--model", type=str, required=True, help="Base model path or HF model ID")
    parser.add_argument("--dataset", type=str, required=True, help="Dataset path or HF dataset ID")
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory for model")

    # Training hyperparameters
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--learning_rate", type=float, default=1e-5)
    parser.add_argument("--max_length", type=int, default=8192)
    parser.add_argument("--warmup_ratio", type=float, default=0.1)

    # LoRA
    parser.add_argument("--use_lora", action="store_true", help="Use LoRA for efficient training")
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)

    # Scoring tokens (for CausalLM-based reward model)
    parser.add_argument("--score_token", type=str, default="Yes",
                        help="Token to use for positive scoring")
    parser.add_argument("--negative_token", type=str, default="No",
                        help="Token to use for negative scoring")
    parser.add_argument("--use_logit_diff", action="store_true", default=False,
                        help="Use logit difference instead of log probability")

    # Trainer type
    parser.add_argument("--trainer_type", type=str, default="causal_lm",
                        choices=["causal_lm", "seq_cls"],
                        help="Type of reward trainer to use")

    # Tensor Parallelism
    parser.add_argument("--tp_plan", type=str, default=None,
                        help="Tensor parallelism plan. Use 'auto' for automatic TP sharding.")

    # Misc
    parser.add_argument("--bf16", action="store_true", default=True)
    parser.add_argument("--gradient_checkpointing", action="store_true")
    parser.add_argument("--eval_split", type=str, default=None)
    parser.add_argument("--logging_steps", type=int, default=10)
    parser.add_argument("--save_steps", type=int, default=500)
    parser.add_argument("--max_steps", type=int, default=None)

    return parser.parse_args()


def load_preference_dataset(path: str):
    """Load dataset and keep only preference columns."""
    if path.endswith(".jsonl"):
        import pandas as pd
        df = pd.read_json(path, lines=True)
        dataset = DatasetDict({"train": Dataset.from_pandas(df, split='train')})
    else:
        dataset = load_dataset(path)

    def filter_columns(example):
        result = {"chosen": example["chosen"], "rejected": example["rejected"]}
        if "margin" in example:
            result["margin"] = example["margin"]
        return result

    return dataset.map(filter_columns, remove_columns=dataset["train"].column_names)


def main():
    args = parse_args()
    is_main = int(os.environ.get("RANK", 0)) == 0

    # Load dataset
    dataset = load_preference_dataset(args.dataset)
    train_dataset = dataset["train"]
    eval_dataset = dataset.get(args.eval_split) if args.eval_split else None

    # LoRA config
    peft_config = None
    if args.use_lora:
        if args.trainer_type == "causal_lm":
            # For CausalLM, we don't need to save a score layer
            peft_config = LoraConfig(
                r=args.lora_r,
                lora_alpha=args.lora_alpha,
                target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
                task_type="CAUSAL_LM",
            )
        else:
            # For SequenceClassification, include the score head
            peft_config = LoraConfig(
                r=args.lora_r,
                lora_alpha=args.lora_alpha,
                target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
                modules_to_save=["score"],
                task_type="SEQ_CLS",
            )

    # Padding multiple for parallelism compatibility
    pad_multiple = 16  # Works for cp_size up to 8

    # Training config
    training_args = RewardConfig(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        max_length=args.max_length,
        max_steps=args.max_steps if args.max_steps else -1,
        warmup_ratio=args.warmup_ratio,
        bf16=args.bf16,
        gradient_checkpointing=args.gradient_checkpointing,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        save_total_limit=2,
        save_safetensors=False,  # Disable safetensors for FSDP2 + PEFT compatibility
        report_to="wandb",
        center_rewards_coefficient=0.01,
        pad_to_multiple_of=pad_multiple,
        # Model init
        model_init_kwargs={
            "torch_dtype": "bfloat16" if args.bf16 else "float32",
            "attn_implementation": "sdpa",
            **({"tp_plan": args.tp_plan} if args.tp_plan else {}),
        },
    )

    # Print config
    if is_main:
        from accelerate import Accelerator
        accelerator = Accelerator()
        world_size = accelerator.num_processes
        # Get parallelism config from accelerate (set in yaml)
        parallelism_config = getattr(accelerator.state, 'parallelism_config', None)
        cp_size = parallelism_config.cp_size if parallelism_config else 1
        tp_size = parallelism_config.tp_size if parallelism_config else 1
        # Data parallel size = world_size / (cp_size * tp_size)
        dp_size = world_size // (cp_size * tp_size)
        effective_batch = args.batch_size * args.gradient_accumulation_steps * dp_size
        if args.trainer_type == "causal_lm":
            if args.use_logit_diff:
                score_token_info = f"'{args.score_token}' vs '{args.negative_token}'"
            else:
                score_token_info = f"'{args.score_token}'"
        else:
            score_token_info = "N/A (SequenceClassification)"
        print(f"\n{'='*60}")
        print(f"Reward Model Training (CausalLM-based)")
        print(f"  Model:            {args.model}")
        print(f"  Trainer:          {args.trainer_type}")
        print(f"  Score token:      {score_token_info}")
        print(f"  Max length:       {args.max_length}")
        print(f"  World size:       {world_size} (tp_size={tp_size}, cp_size={cp_size}, dp_size={dp_size})")
        print(f"  Batch size:       {args.batch_size} x {args.gradient_accumulation_steps} x {dp_size} = {effective_batch}")
        print(f"  Padding multiple: {pad_multiple}")
        print(f"{'='*60}\n")
        del accelerator  # Clean up, trainer will create its own

    # Create trainer based on type
    if args.trainer_type == "causal_lm":
        trainer = CausalLMRewardTrainer(
            model=args.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            peft_config=peft_config,
            score_token=args.score_token,
            negative_token=args.negative_token,
            use_logit_diff=args.use_logit_diff,
        )
    else:
        trainer = RewardTrainer(
            model=args.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            peft_config=peft_config,
        )

    trainer.train()
    trainer.save_model(args.output_dir)


if __name__ == "__main__":
    main()
