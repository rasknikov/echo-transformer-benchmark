import argparse
import csv
import math
import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from baseline.transformer import CausalSelfAttention, TransformerStack
from utils import memory
from utils.metrics import count_params, measure_forward_backward


ARCHIVED_ATTENTION_ROWS = [
    (512, "0.0060s", "31.6", "170084.2", "0.0028s", "54.5", "366965.8", "OK"),
    (1024, "0.0106s", "46.9", "192409.6", "0.0071s", "156.7", "289975.2", "OK"),
    (2048, "0.0184s", "73.8", "222785.3", "0.0209s", "550.5", "196137.4", "OK"),
    (4096, "0.0356s", "123.5", "229989.5", "0.0696s", "2110.3", "117711.1", "OK"),
    (8192, "0.0884s", "228.0", "185423.6", "0.2843s", "8329.8", "57621.8", "OK"),
]


ARCHIVED_FULLBLOCK_ROWS = [
    (512, "0.0273s", "98.8", "37470.1", "0.0131s", "130.3", "78432.6", "OK"),
    (1024, "0.0458s", "176.0", "44709.2", "0.0256s", "344.7", "79996.4", "OK"),
    (2048, "0.0833s", "311.9", "49158.1", "0.0850s", "1104.9", "48187.1", "OK"),
    (4096, "0.1497s", "577.1", "54718.5", "0.3024s", "3989.2", "27091.5", "OK"),
    (8192, "0.3844s", "1116.6", "42621.8", "nan", "nan", "nan", "GPT OOM"),
]


def parse_contexts(value):
    contexts = [int(part.strip()) for part in value.split(",") if part.strip()]
    if not contexts:
        raise ValueError("at least one context size is required")
    if any(context <= 0 for context in contexts):
        raise ValueError("context sizes must be positive")
    return contexts


def resolve_device(device_arg):
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def build_transformer(mode, dim, heads, block_size, depth):
    if mode == "attention":
        return CausalSelfAttention(dim, num_heads=heads, block_size=block_size)
    if mode == "fullblock":
        return TransformerStack(dim, depth=depth, num_heads=heads, block_size=block_size)
    raise ValueError(f"unknown mode: {mode}")


def print_archived_report():
    print("Stress Test (Attention Only)")
    print("----------------------------")
    print("Archived CUDA T4 run. ECHO implementation is private; Transformer values are archived from the same run.")
    print("Context | ECHO time | ECHO mem | ECHO tps | GPT time | GPT mem | GPT tps | Status")
    print("------- | --------- | -------- | -------- | -------- | ------- | ------- | ------")
    for row in ARCHIVED_ATTENTION_ROWS:
        print("{:<7d} | {:>9s} | {:>8s} | {:>8s} | {:>8s} | {:>7s} | {:>7s} | {}".format(*row))

    print()
    print("Stress Test (Attention + FFN)")
    print("-----------------------------")
    print("Archived CUDA T4 run. Full blocks target about 1.5M parameters.")
    print("Context | ECHO time | ECHO mem | ECHO tps | GPT time | GPT mem | GPT tps | Status")
    print("------- | --------- | -------- | -------- | -------- | ------- | ------- | ------")
    for row in ARCHIVED_FULLBLOCK_ROWS:
        print("{:<7d} | {:>9s} | {:>8s} | {:>8s} | {:>8s} | {:>7s} | {:>7s} | {}".format(*row))


def run_transformer_benchmark(args):
    contexts = parse_contexts(args.contexts)
    device = resolve_device(args.device)
    torch.manual_seed(args.seed)

    rows = []
    print(f"device={device}")
    print(f"mode={args.mode} dim={args.dim} heads={args.heads} batch_size={args.batch_size} depth={args.depth}")
    print("Context | Params | Time(s) | PeakMem(MB) | Tokens/s | Status")
    print("------- | ------ | ------- | ----------- | -------- | ------")

    for context_size in contexts:
        model = None
        try:
            model = build_transformer(
                args.mode,
                dim=args.dim,
                heads=args.heads,
                block_size=context_size,
                depth=args.depth,
            ).to(device)
            params = count_params(model)
            metrics = measure_forward_backward(
                model,
                context_size=context_size,
                batch_size=args.batch_size,
                dim=args.dim,
                warmup=args.warmup,
                reps=args.reps,
                device=device,
                memory=memory,
            )
            row = {
                "context": context_size,
                "params": params,
                "time_s": metrics["time_s"],
                "peak_mem_mb": metrics["peak_mem_mb"],
                "tokens_s": metrics["tokens_s"],
                "status": "OK",
            }
        except RuntimeError as exc:
            memory.clear_device_cache(device)
            row = {
                "context": context_size,
                "params": count_params(model) if model is not None else math.nan,
                "time_s": math.nan,
                "peak_mem_mb": math.nan,
                "tokens_s": math.nan,
                "status": f"RuntimeError: {str(exc).splitlines()[0]}",
            }

        rows.append(row)
        print(
            "{context:7d} | {params:7.0f} | {time_s:7.4f} | "
            "{peak_mem_mb:11.1f} | {tokens_s:8.1f} | {status}".format(**row)
        )

        del model
        memory.clear_device_cache(device)

    if args.output_csv:
        output_dir = os.path.dirname(args.output_csv)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
        with open(args.output_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=["context", "params", "time_s", "peak_mem_mb", "tokens_s", "status"],
            )
            writer.writeheader()
            writer.writerows(rows)

    return rows


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, default="attention", choices=["attention", "fullblock"])
    parser.add_argument("--contexts", type=str, default="512,1024,2048")
    parser.add_argument("--dim", type=int, default=176)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-csv", type=str, default="")
    parser.add_argument("--report-only", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.report_only:
        print_archived_report()
        return
    run_transformer_benchmark(args)


if __name__ == "__main__":
    main()

