import statistics
import time

import torch


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def median(values):
    if not values:
        return float("nan")
    return statistics.median(values)


def tokens_per_second(tokens, elapsed_s):
    if elapsed_s <= 0:
        return float("inf")
    return tokens / elapsed_s


def measure_forward_backward(model, context_size, batch_size, dim, warmup, reps, device, memory):
    model.train()

    for _ in range(warmup):
        x = torch.randn(batch_size, context_size, dim, device=device)
        model.zero_grad(set_to_none=True)
        y = model(x)
        y.sum().backward()
        memory.synchronize(device)

    times = []
    mems = []
    tps_values = []

    for _ in range(reps):
        x = torch.randn(batch_size, context_size, dim, device=device)
        model.zero_grad(set_to_none=True)
        memory.reset_peak_memory(device)
        memory.synchronize(device)

        start = time.perf_counter()
        y = model(x)
        y.sum().backward()
        memory.synchronize(device)

        elapsed = time.perf_counter() - start
        token_count = batch_size * context_size

        times.append(elapsed)
        mems.append(memory.get_peak_memory_mb(device))
        tps_values.append(tokens_per_second(token_count, elapsed))

    return {
        "time_s": median(times),
        "peak_mem_mb": max(mems) if mems else 0.0,
        "tokens_s": median(tps_values),
    }


def markdown_table(headers, rows):
    lines = []
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for row in rows:
        lines.append("| " + " | ".join(str(item) for item in row) + " |")
    return "\n".join(lines)

