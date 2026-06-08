#!/usr/bin/env python3
"""
Benchmark Report Generator — aggregates results and produces comparison charts.

Usage:
    python benchmarks/report.py --results results/
"""

import argparse
import json
from pathlib import Path
from datetime import datetime

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def load_results(results_dir: str) -> list:
    """Load all JSON result files from directory."""
    results = []
    for f in Path(results_dir).glob("*.json"):
        with open(f) as fp:
            data = json.load(fp)
            data["_source_file"] = f.name
            results.append(data)
    return results


def generate_throughput_table(results: list) -> pd.DataFrame:
    """Generate throughput comparison table."""
    inference_results = [r for r in results if "throughput_tok_s" in r and "ttft_ms" not in r]
    if not inference_results:
        return pd.DataFrame()

    rows = []
    for r in inference_results:
        rows.append({
            "Model": r.get("model", "unknown").split("/")[-1],
            "Params": r.get("model_params", "—"),
            "Precision": r.get("dtype", "float16"),
            "Batch Size": r.get("batch_size", "—"),
            "Throughput (tok/s)": r.get("throughput_tok_s", 0),
            "Peak Memory (GB)": r.get("peak_memory_gb", 0),
            "Tensor Parallel": r.get("tensor_parallel", 1),
        })

    df = pd.DataFrame(rows)
    df = df.sort_values("Throughput (tok/s)", ascending=False)
    return df


def generate_latency_table(results: list) -> pd.DataFrame:
    """Generate latency comparison table."""
    latency_results = [r for r in results if "ttft_ms" in r]
    if not latency_results:
        return pd.DataFrame()

    rows = []
    for r in latency_results:
        rows.append({
            "Model": r.get("model", "unknown").split("/")[-1],
            "TTFT Mean (ms)": r["ttft_ms"]["mean"],
            "TTFT P99 (ms)": r["ttft_ms"]["p99"],
            "ITL Mean (ms)": r["itl_ms"]["mean"],
            "ITL P99 (ms)": r["itl_ms"]["p99"],
            "Throughput (tok/s)": r.get("throughput_tok_s", 0),
        })

    return pd.DataFrame(rows)


def plot_throughput_chart(df: pd.DataFrame, output_path: str):
    """Generate throughput bar chart."""
    if df.empty:
        return

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(data=df, x="Model", y="Throughput (tok/s)", hue="Precision", ax=ax)
    ax.set_title("LLM Inference Throughput on AMD MI300X", fontsize=14, fontweight="bold")
    ax.set_ylabel("Tokens/sec")
    ax.set_xlabel("")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Chart saved: {output_path}")


def plot_memory_chart(df: pd.DataFrame, output_path: str):
    """Generate memory usage chart."""
    if df.empty or "Peak Memory (GB)" not in df.columns:
        return

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(data=df, x="Model", y="Peak Memory (GB)", ax=ax, color="#e74c3c")
    ax.set_title("Peak GPU Memory Usage on AMD MI300X", fontsize=14, fontweight="bold")
    ax.set_ylabel("VRAM (GB)")
    ax.axhline(y=192, color="gray", linestyle="--", alpha=0.5, label="MI300X Capacity (192GB)")
    ax.legend()
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Chart saved: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Generate Benchmark Report")
    parser.add_argument("--results", type=str, default="results", help="Results directory")
    parser.add_argument("--output", type=str, default="results/report", help="Report output dir")
    args = parser.parse_args()

    results = load_results(args.results)
    if not results:
        print("No results found!")
        return

    print(f"Loaded {len(results)} result files")

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Tables
    throughput_df = generate_throughput_table(results)
    latency_df = generate_latency_table(results)

    if not throughput_df.empty:
        print("\n=== Inference Throughput ===")
        print(throughput_df.to_string(index=False))
        throughput_df.to_csv(output_dir / "throughput.csv", index=False)

    if not latency_df.empty:
        print("\n=== Latency ===")
        print(latency_df.to_string(index=False))
        latency_df.to_csv(output_dir / "latency.csv", index=False)

    # Charts
    plot_throughput_chart(throughput_df, str(output_dir / "throughput.png"))
    plot_memory_chart(throughput_df, str(output_dir / "memory.png"))

    print(f"\nReport generated in {output_dir}")


if __name__ == "__main__":
    main()
