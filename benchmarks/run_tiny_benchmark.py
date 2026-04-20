import argparse
import csv
import json
import math
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from baseline.transformer import TransformerBaselineLM
from utils.memory import PeakMemoryMeter


ARCHIVED_ROWS = [
    {
        "run": "echo_v2_20260402_212709",
        "model": "ECHO v2",
        "block_size": 512,
        "d_model": 144,
        "params": "1,552,486",
        "best_val_loss": "0.860102",
        "ppl": "2.36340",
        "tokens_s": "207.113",
        "peak_mem_mb": "5288.09",
        "elapsed_s": "616.71",
    },
    {
        "run": "echo_v2_20260402_221342",
        "model": "ECHO v2",
        "block_size": 256,
        "d_model": 144,
        "params": "1,552,486",
        "best_val_loss": "0.851555",
        "ppl": "2.34329",
        "tokens_s": "186.64",
        "peak_mem_mb": "5300.12",
        "elapsed_s": "308.16",
    },
    {
        "run": "gpt_20260402_215757",
        "model": "GPT",
        "block_size": 256,
        "d_model": 144,
        "params": "1,554,798",
        "best_val_loss": "1.010435",
        "ppl": "2.74679",
        "tokens_s": "n/d",
        "peak_mem_mb": "1392.28*",
        "elapsed_s": "361.02",
    },
]


def print_archived_report():
    print("TinyStories GPT vs ECHO Report")
    print("------------------------------")
    print("Archived training comparison from 2026-04-02.")
    print("PPL is exp(best_val_loss). GPT memory uses the average of completed full-block stress contexts.")
    print()
    print("Run | Model | Block | d_model | Params | Best val | PPL | Tokens/s | PeakMem(MB) | Elapsed(s)")
    print("--- | ----- | ----- | ------- | ------ | -------- | --- | -------- | ----------- | ----------")
    for row in ARCHIVED_ROWS:
        print(
            "{run} | {model} | {block_size} | {d_model} | {params} | {best_val_loss} | "
            "{ppl} | {tokens_s} | {peak_mem_mb} | {elapsed_s}".format(**row)
        )
    print()
    print("* GPT peak memory is the average of contexts 512, 1024, 2048 and 4096 from the full-block T4 stress report.")
    print("  Context 8192 was excluded because GPT OOMed on the T4. Larger contexts were not tested to preserve parity.")


def resolve_device(device_arg):
    if device_arg == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device_arg


def load_text(path, max_chars):
    if not path:
        raise ValueError("--data-path is required when not using --report-only")

    with open(path, "r", encoding="utf-8") as f:
        text = f.read()

    if max_chars and max_chars > 0:
        return text[:max_chars]
    return text


def build_vocab(text):
    chars = sorted(set(text))
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for ch, i in stoi.items()}
    return stoi, itos


def make_data(text):
    stoi, _ = build_vocab(text)
    data = torch.tensor([stoi[ch] for ch in text], dtype=torch.long)
    split_idx = int(0.9 * len(data))
    return data[:split_idx], data[split_idx:], len(stoi)


def get_batch(data, block_size, batch_size, device):
    if len(data) <= block_size:
        raise ValueError("data length must be greater than block_size")

    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i : i + block_size] for i in ix])
    y = torch.stack([data[i + 1 : i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


@torch.no_grad()
def estimate_loss(model, data, block_size, batch_size, device, eval_iters):
    model.eval()
    losses = []

    for _ in range(eval_iters):
        xb, yb = get_batch(data, block_size, batch_size, device)
        logits = model(xb)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), yb.view(-1))
        losses.append(loss.item())

    model.train()
    return sum(losses) / len(losses)


@torch.no_grad()
def tokens_per_second(model, device, block_size, gen_tokens):
    model.eval()
    idx = torch.zeros((1, 1), dtype=torch.long, device=device)

    if torch.device(device).type == "cuda":
        torch.cuda.synchronize()

    start = time.perf_counter()
    for _ in range(gen_tokens):
        idx_cond = idx[:, -block_size:]
        logits = model(idx_cond)
        last_logits = logits[:, -1, :]
        next_idx = torch.argmax(last_logits, dim=-1, keepdim=True)
        idx = torch.cat([idx, next_idx], dim=1)

    if torch.device(device).type == "cuda":
        torch.cuda.synchronize()

    elapsed = time.perf_counter() - start
    return gen_tokens / elapsed


def write_log_header(path):
    if os.path.exists(path):
        return

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["iter", "train_loss", "val_loss", "ppl", "lr", "elapsed_s", "peak_mem_mb"])


def append_log(path, row):
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(row)


def train_gpt(model, train_data, val_data, args, device, save_dir):
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=2)
    memory = PeakMemoryMeter(device)
    memory.start()

    log_path = os.path.join(save_dir, "gpt_log.csv")
    ckpt_path = os.path.join(save_dir, "gpt_best.pt")
    write_log_header(log_path)

    best_val = float("inf")
    best_iter = -1
    bad_count = 0
    start_time = time.perf_counter()

    for it in range(args.max_iters):
        xb, yb = get_batch(train_data, args.block_size, args.batch_size, device)
        logits = model(xb)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), yb.view(-1))

        optimizer.zero_grad(set_to_none=True)
        loss.backward()

        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)

        optimizer.step()

        if it % args.eval_interval == 0 or it == args.max_iters - 1:
            train_loss = estimate_loss(
                model,
                train_data,
                args.block_size,
                args.batch_size,
                device,
                args.eval_iters,
            )
            val_loss = estimate_loss(
                model,
                val_data,
                args.block_size,
                args.batch_size,
                device,
                args.eval_iters,
            )
            ppl = math.exp(min(20, val_loss))
            lr = optimizer.param_groups[0]["lr"]
            elapsed = time.perf_counter() - start_time
            peak_mem_mb = memory.peak_mb()

            print(
                f"[GPT] iter {it:4d} | train {train_loss:.4f} | val {val_loss:.4f} | "
                f"ppl {ppl:.4f} | peak_mem_mb {peak_mem_mb:.2f}"
            )
            append_log(log_path, [it, train_loss, val_loss, ppl, lr, elapsed, peak_mem_mb])
            scheduler.step(val_loss)

            if val_loss + args.min_delta < best_val:
                best_val = val_loss
                best_iter = it
                bad_count = 0
                torch.save(
                    {
                        "model": model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "iter": it,
                        "val_loss": val_loss,
                    },
                    ckpt_path,
                )
            else:
                bad_count += 1
                if bad_count >= args.early_stop_patience:
                    print(f"[GPT] early stop at iter {it}")
                    break

    elapsed = time.perf_counter() - start_time
    best_ppl = math.exp(min(20, best_val))
    peak_mem_mb = memory.peak_mb()
    generation_tps = tokens_per_second(model, device, args.block_size, args.gen_tokens)

    return {
        "model": "gpt",
        "status": "OK",
        "best_iter": best_iter,
        "best_val_loss": best_val,
        "ppl": best_ppl,
        "peak_mem_mb": peak_mem_mb,
        "memory_metric": memory.metric_name(),
        "tokens_per_sec": generation_tps,
        "elapsed_s": elapsed,
    }


def write_report(path, summary):
    with open(path, "w", encoding="utf-8") as f:
        f.write("# TinyStories GPT Rerun\n\n")
        f.write(f"- status: {summary['status']}\n")
        f.write(f"- best_iter: {summary['best_iter']}\n")
        f.write(f"- best_val_loss: {summary['best_val_loss']:.6f}\n")
        f.write(f"- ppl: {summary['ppl']:.5f}\n")
        f.write(f"- peak_mem_mb: {summary['peak_mem_mb']:.2f}\n")
        f.write(f"- memory_metric: {summary['memory_metric']}\n")
        f.write(f"- tokens_per_sec: {summary['tokens_per_sec']:.3f}\n")
        f.write(f"- elapsed_s: {summary['elapsed_s']:.2f}\n")


def run_gpt(args):
    torch.manual_seed(args.seed)
    device = resolve_device(args.device)
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_dir = os.path.join(args.save_root, f"gpt_{run_id}")
    os.makedirs(save_dir, exist_ok=True)

    text = load_text(args.data_path, args.max_chars)
    train_data, val_data, vocab_size = make_data(text)
    model = TransformerBaselineLM(
        vocab_size,
        dim=args.dim,
        depth=args.depth,
        num_heads=args.heads,
        block_size=args.block_size,
    ).to(device)

    summary = train_gpt(model, train_data, val_data, args, device, save_dir)
    summary.update(
        {
            "run_id": run_id,
            "data_path": args.data_path,
            "vocab_size": vocab_size,
            "d_model": args.dim,
            "depth": args.depth,
            "heads": args.heads,
            "batch_size": args.batch_size,
            "block_size": args.block_size,
            "params": count_params(model),
            "device": device,
            "seed": args.seed,
        }
    )

    with open(os.path.join(save_dir, "gpt_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    write_report(os.path.join(save_dir, "report.md"), summary)
    print(f"saved run to {save_dir}")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--data-path", type=str, default="")
    parser.add_argument("--save-root", type=str, default="runs/tinystories")
    parser.add_argument("--max-chars", type=int, default=0)

    parser.add_argument("--dim", type=int, default=144)
    parser.add_argument("--depth", type=int, default=6)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--block-size", type=int, default=256)
    parser.add_argument("--max-iters", type=int, default=2000)
    parser.add_argument("--eval-interval", type=int, default=250)
    parser.add_argument("--eval-iters", type=int, default=5)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--early-stop-patience", type=int, default=4)
    parser.add_argument("--min-delta", type=float, default=1e-4)

    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gen-tokens", type=int, default=256)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.report_only:
        print_archived_report()
        return
    run_gpt(args)


if __name__ == "__main__":
    main()
