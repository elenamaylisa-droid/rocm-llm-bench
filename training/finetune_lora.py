#!/usr/bin/env python3
"""
LoRA Fine-tuning Script for LLMs on AMD MI300X.

Supports Qwen2.5, Llama-3, DeepSeek models with configurable
LoRA rank, target modules, and training hyperparameters.

Usage:
    python training/finetune_lora.py --config configs/qwen_lora.yaml
    python training/finetune_lora.py --model Qwen/Qwen2.5-7B-Instruct --epochs 3
"""

import argparse
import json
import os
import time
from datetime import datetime
from pathlib import Path

import torch
import yaml
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    BitsAndBytesConfig,
)
from peft import LoraConfig, get_peft_model, TaskType, prepare_model_for_kbit_training
from trl import SFTTrainer, DataCollatorForCompletionOnlyLM


DEFAULT_CONFIG = {
    "model_name": "Qwen/Qwen2.5-7B-Instruct",
    "dataset": "tatsu-lab/alpaca",
    "dataset_split": "train[:5000]",
    "output_dir": "./output/lora_qwen25_7b",
    "lora_r": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.05,
    "lora_target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "num_epochs": 3,
    "batch_size": 4,
    "gradient_accumulation_steps": 4,
    "learning_rate": 2e-4,
    "lr_scheduler": "cosine",
    "warmup_ratio": 0.03,
    "max_seq_length": 2048,
    "weight_decay": 0.01,
    "logging_steps": 10,
    "save_steps": 100,
    "eval_steps": 100,
    "use_qlora": False,
    "quantization_bits": 4,
    "bf16": True,
    "gradient_checkpointing": True,
}


def load_config(config_path: str = None) -> dict:
    """Load config from YAML or use defaults."""
    config = DEFAULT_CONFIG.copy()
    if config_path and os.path.exists(config_path):
        with open(config_path) as f:
            user_config = yaml.safe_load(f)
            config.update(user_config)
    return config


def format_alpaca(example):
    """Format Alpaca dataset into instruction-following format."""
    if example.get("input"):
        return f"### Instruction:\n{example['instruction']}\n\n### Input:\n{example['input']}\n\n### Response:\n{example['output']}"
    return f"### Instruction:\n{example['instruction']}\n\n### Response:\n{example['output']}"


def load_and_prepare_dataset(config: dict, tokenizer):
    """Load and format training dataset."""
    dataset = load_dataset(config["dataset"], split=config.get("dataset_split", "train[:5000]"))

    def tokenize(example):
        text = format_alpaca(example)
        result = tokenizer(
            text,
            truncation=True,
            max_length=config["max_seq_length"],
            padding="max_length",
        )
        result["labels"] = result["input_ids"].copy()
        return result

    tokenized = dataset.map(tokenize, remove_columns=dataset.column_names)
    return tokenized


def create_model(config: dict):
    """Load model with optional QLoRA quantization."""
    model_name = config["model_name"]

    # Quantization config for QLoRA
    bnb_config = None
    if config.get("use_qlora"):
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16 if config.get("bf16") else torch.float16,
            bnb_4bit_use_double_quant=True,
        )

    # Load model
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        torch_dtype=torch.bfloat16 if config.get("bf16") else torch.float16,
        device_map="auto",
        trust_remote_code=True,
        attn_implementation="flash_attention_2" if torch.cuda.is_available() else "eager",
    )

    if bnb_config:
        model = prepare_model_for_kbit_training(model)

    if config.get("gradient_checkpointing"):
        model.gradient_checkpointing_enable()
        model.config.use_cache = False

    # LoRA config
    lora_config = LoraConfig(
        r=config["lora_r"],
        lora_alpha=config["lora_alpha"],
        lora_dropout=config["lora_dropout"],
        target_modules=config["lora_target_modules"],
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    return model


def main():
    parser = argparse.ArgumentParser(description="LoRA Fine-tuning for LLMs")
    parser.add_argument("--config", type=str, help="YAML config file")
    parser.add_argument("--model", type=str, help="Override model name")
    parser.add_argument("--epochs", type=int, help="Override epochs")
    parser.add_argument("--batch-size", type=int, help="Override batch size")
    parser.add_argument("--lr", type=float, help="Override learning rate")
    parser.add_argument("--lora-r", type=int, help="Override LoRA rank")
    parser.add_argument("--qlora", action="store_true", help="Enable QLoRA (4-bit)")
    parser.add_argument("--output-dir", type=str, help="Override output directory")
    args = parser.parse_args()

    config = load_config(args.config)

    # CLI overrides
    if args.model:
        config["model_name"] = args.model
    if args.epochs:
        config["num_epochs"] = args.epochs
    if args.batch_size:
        config["batch_size"] = args.batch_size
    if args.lr:
        config["learning_rate"] = args.lr
    if args.lora_r:
        config["lora_r"] = args.lora_r
    if args.qlora:
        config["use_qlora"] = True
    if args.output_dir:
        config["output_dir"] = args.output_dir

    print(f"\n{'='*60}")
    print(f"LoRA Fine-tuning")
    print(f"{'='*60}")
    print(f"Model: {config['model_name']}")
    print(f"LoRA Rank: {config['lora_r']}")
    print(f"QLoRA: {config.get('use_qlora', False)}")
    print(f"Epochs: {config['num_epochs']}")
    print(f"Batch Size: {config['batch_size']}")
    print(f"Learning Rate: {config['learning_rate']}")
    print(f"{'='*60}\n")

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        config["model_name"], trust_remote_code=True
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load dataset
    print("Loading dataset...")
    dataset = load_and_prepare_dataset(config, tokenizer)
    print(f"Dataset size: {len(dataset)} examples")

    # Load model
    print("Loading model...")
    t0 = time.time()
    model = create_model(config)
    load_time = time.time() - t0
    print(f"Model loaded in {load_time:.1f}s")

    # Training arguments
    training_args = TrainingArguments(
        output_dir=config["output_dir"],
        num_train_epochs=config["num_epochs"],
        per_device_train_batch_size=config["batch_size"],
        gradient_accumulation_steps=config["gradient_accumulation_steps"],
        learning_rate=config["learning_rate"],
        lr_scheduler_type=config["lr_scheduler"],
        warmup_ratio=config["warmup_ratio"],
        weight_decay=config["weight_decay"],
        logging_steps=config["logging_steps"],
        save_steps=config["save_steps"],
        bf16=config.get("bf16", True),
        gradient_checkpointing=config.get("gradient_checkpointing", True),
        report_to="wandb" if os.environ.get("WANDB_API_KEY") else "none",
        run_name=f"lora_{config['model_name'].split('/')[-1]}",
        dataloader_pin_memory=True,
        remove_unused_columns=False,
    )

    # Trainer
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        max_seq_length=config["max_seq_length"],
        tokenizer=tokenizer,
    )

    # Train
    print("Starting training...")
    t_start = time.time()
    train_result = trainer.train()
    train_time = time.time() - t_start

    # Save
    trainer.save_model(config["output_dir"])
    tokenizer.save_pretrained(config["output_dir"])

    # Summary
    summary = {
        "timestamp": datetime.now().isoformat(),
        "model": config["model_name"],
        "lora_r": config["lora_r"],
        "use_qlora": config.get("use_qlora", False),
        "num_epochs": config["num_epochs"],
        "batch_size": config["batch_size"],
        "learning_rate": config["learning_rate"],
        "train_loss": train_result.training_loss,
        "train_time_min": round(train_time / 60, 1),
        "peak_memory_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1),
        "dataset_size": len(dataset),
        "config": config,
    }

    summary_path = Path(config["output_dir"]) / "training_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n{'='*60}")
    print(f"Training Complete!")
    print(f"{'='*60}")
    print(f"Loss: {summary['train_loss']:.4f}")
    print(f"Time: {summary['train_time_min']} min")
    print(f"Peak Memory: {summary['peak_memory_gb']} GB")
    print(f"Output: {config['output_dir']}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
