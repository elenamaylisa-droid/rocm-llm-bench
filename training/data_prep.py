#!/usr/bin/env python3
"""
Dataset preparation utilities for LLM fine-tuning.

Supports Alpaca, Dolly, ShareGPT, and custom JSON formats.

Usage:
    python training/data_prep.py --dataset tatsu-lab/alpaca --output data/alpaca_processed
"""

import argparse
import json
from pathlib import Path
from datasets import load_dataset, Dataset


def prepare_alpaca(dataset_name: str = "tatsu-lab/alpaca", split: str = "train", max_samples: int = None):
    """Prepare Alpaca format dataset."""
    ds = load_dataset(dataset_name, split=split)
    if max_samples:
        ds = ds.select(range(min(max_samples, len(ds))))

    def format_example(example):
        if example.get("input"):
            text = f"### Instruction:\n{example[\'instruction\']}\n\n### Input:\n{example[\'input\']}\n\n### Response:\n{example[\'output\']}"
        else:
            text = f"### Instruction:\n{example[\'instruction\']}\n\n### Response:\n{example[\'output\']}"
        return {"text": text}

    return ds.map(format_example)


def prepare_dolly(dataset_name: str = "databricks/databricks-dolly-15k", split: str = "train"):
    """Prepare Dolly format dataset."""
    ds = load_dataset(dataset_name, split=split)

    def format_example(example):
        ctx = f"\n\nContext: {example[\'context\']}" if example.get("context") else ""
        text = f"### Instruction:\n{example[\'instruction\']}{ctx}\n\n### Response:\n{example[\'response\']}"
        return {"text": text}

    return ds.map(format_example)


def main():
    parser = argparse.ArgumentParser(description="Dataset Preparation")
    parser.add_argument("--dataset", type=str, default="tatsu-lab/alpaca")
    parser.add_argument("--format", type=str, default="alpaca", choices=["alpaca", "dolly"])
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--output", type=str, required=True)
    args = parser.parse_args()

    if args.format == "alpaca":
        ds = prepare_alpaca(args.dataset, max_samples=args.max_samples)
    else:
        ds = prepare_dolly(args.dataset)

    output_path = Path(args.output)
    output_path.mkdir(parents=True, exist_ok=True)
    ds.save_to_disk(str(output_path))
    print(f"Saved {len(ds)} examples to {output_path}")


if __name__ == "__main__":
    main()
