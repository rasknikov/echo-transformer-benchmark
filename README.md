<div align="center">

# ECHO vs Transformer Benchmark

**This is a benchmark-first repository focused on evaluation, not a production model release.**

### Benchmarking long-context efficiency, language-model quality, and retrieval limits under controlled conditions

[![Python](https://img.shields.io/badge/Python-3.9+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![CUDA](https://img.shields.io/badge/CUDA-T4-76B900?logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-zone)
[![Benchmark](https://img.shields.io/badge/Benchmark-Reproducible%20Harness-10B981)](./benchmarks)
[![Disclosure](https://img.shields.io/badge/ECHO-Private%20Backend-64748B)](./docs/methodology.md)

*A public benchmark package comparing archived ECHO prototype results against an executable causal Transformer baseline.*

</div>

---

## Value Proposition

Transformer attention is powerful, but its quadratic memory growth becomes expensive at long contexts. This project presents an engineering investigation into whether an alternative attention formulation can reduce long-context computational cost while preserving practical language-model behavior.

| Standard Transformer Benchmarking | This Public Benchmark Package |
|---|---|
| Single model result without comparable baseline | ECHO archived results compared against a GPT-style Transformer baseline |
| Memory claims without context scaling | Stress tests across **512 -> 8192** context sizes |
| Quality result detached from training metrics | TinyStories report with **validation loss + PPL** |
| Long-context success claims without failure analysis | NIAH report documents the retrieval failure directly |
| Private implementation could look like a black box | Clear separation between runnable baseline, evaluation methodology, and archived results |

Unlike typical benchmarks that only report success cases, this project explicitly includes failure analysis via NIAH.

This type of trade-off becomes relevant in scenarios where memory, latency, or compute cost are constrained (e.g., edge inference, high-throughput systems).

**Bottom line:** this repository exposes the trade-off between efficiency, quality, and retrieval behavior while keeping reproducible code separate from archived private ECHO results.

---

## Evaluation Metrics

The project is organized around metrics that make the trade-off visible.

| Metric | Formula / Source | Why It Matters |
|---|---|---|
| **Peak Memory** | `torch.cuda.max_memory_allocated() / (1024 ** 2)` | Tracks context-scaling pressure on the GPU |
| **Tokens/s** | `tokens_processed / elapsed_seconds` | Measures throughput under the same context setup |
| **Validation Loss** | Cross-entropy on validation split | Measures language-model quality |
| **PPL** | `exp(best_val_loss)` | Human-readable quality proxy for language modeling |
| **OOM Boundary** | Last context that completes on T4 | Exposes practical scaling limits |
| **NIAH Hit Rate** | Needle terms recovered in generation | Tests long-context retrieval instead of only fluency |

> ECHO rows are archived from private runs. Transformer benchmark code is included and can be rerun.

---

## Memory Scaling Visuals

Context size is plotted on the X axis and peak memory on the Y axis. The X axis uses a log2 scale because every benchmark step doubles the context window.

<div align="center">

<img src="./assets/stress_attention_memory.gif" alt="Attention-only peak memory scaling: ECHO vs GPT baseline" width="760">

**Attention-only stress test** - ECHO remains low-memory while GPT memory rises sharply as context grows.

<br/>

<img src="./assets/stress_fullblock_memory.gif" alt="Attention plus FFN peak memory scaling: ECHO vs GPT baseline" width="760">

**Attention + FFN stress test** - GPT reaches OOM at 8192 tokens on the T4, while ECHO completed the archived run.

</div>

---

## Architecture

```mermaid
flowchart TB
    subgraph INPUT["Benchmark Inputs"]
        STRESS["Stress contexts<br/>512 to 8192 tokens"]
        TINY["TinyStories<br/>quality comparison"]
        NIAH["Needle In A Haystack<br/>retrieval probe"]
    end

    subgraph PUBLIC["Public Code"]
        GPT["Causal Transformer baseline<br/>attention + FFN"]
        RUNNERS["Benchmark runners<br/>stress, TinyStories, NIAH"]
        METRICS["Metrics utilities<br/>time, memory, PPL"]
    end

    subgraph PRIVATE["Private Archive"]
        ECHO["ECHO prototype results<br/>implementation omitted"]
    end

    subgraph OUTPUT["Published Results"]
        R1["stress_attention.md"]
        R2["stress_fullblock.md"]
        R3["tinystories_report.md"]
        R4["niah_report.md"]
    end

    STRESS --> RUNNERS
    TINY --> RUNNERS
    NIAH --> RUNNERS
    RUNNERS --> GPT
    RUNNERS --> METRICS
    ECHO --> OUTPUT
    GPT --> OUTPUT
    METRICS --> OUTPUT
    OUTPUT --> R1
    OUTPUT --> R2
    OUTPUT --> R3
    OUTPUT --> R4

    style INPUT fill:#1e293b,stroke:#3b82f6,color:#fff
    style PUBLIC fill:#0f172a,stroke:#10b981,color:#fff
    style PRIVATE fill:#18181b,stroke:#f59e0b,color:#fff
    style OUTPUT fill:#111827,stroke:#8b5cf6,color:#fff
```

---

## Tech Stack & Why

| Technology | Version | Why This Choice |
|---|---|---|
| **Python** | 3.9+ | Simple benchmark scripting, broad PyTorch support, portable CLI entrypoints |
| **PyTorch** | 2.x | Native Transformer layers, autograd, CUDA memory APIs, reproducible tensor workloads |
| **CUDA / T4** | T4 run target | Practical GPU ceiling for memory pressure and OOM boundary reporting |
| **Markdown** | GitHub-rendered | Keeps results readable, diffable, and easy to publish |
| **Mermaid** | GitHub-rendered | Architecture diagrams without image assets |
| **CSV / JSON** | Standard library | Lightweight logs and summaries for benchmark reruns |
| **PowerShell-friendly CLI** | Python modules | Commands work cleanly on the current Windows workspace |

---

## Quick Start

### Prerequisites

- Python 3.9+
- PyTorch installed
- Optional CUDA GPU for meaningful memory stress tests

### 1. Enter The Public Layout

```powershell
cd public_benchmark_layout
```

### 2. Print Archived Stress Results

```powershell
python -m benchmarks.run_stress_test --report-only
```

### 3. Run A Small Transformer Smoke Benchmark

```powershell
python -m benchmarks.run_stress_test --mode attention --contexts 8,16 --dim 32 --heads 4 --batch-size 1 --warmup 0 --reps 1 --device cpu
```

### 4. Print TinyStories Quality Report

```powershell
python -m benchmarks.run_tiny_benchmark --report-only
```

### 5. Print NIAH Retrieval Report

```powershell
python -m benchmarks.run_niah_test --report-only
```

### 6. Optional GPT TinyStories Rerun

```powershell
python -m benchmarks.run_tiny_benchmark --data-path path\to\tinystories.txt --device cuda
```

This launches:

| Script | Purpose | Reproducibility |
|---|---|---|
| `run_stress_test.py` | Transformer stress benchmark + archived ECHO tables | Transformer rerunnable |
| `run_tiny_benchmark.py` | GPT-style TinyStories rerun + archived report | GPT rerunnable |
| `run_niah_test.py` | NIAH report + prompt-construction dry run | Dry run rerunnable |

---

## Project Structure

```text
public_benchmark_layout/
|-- README.md                         # Main public-facing project overview
|
|-- assets/                           # Visual benchmark assets
|   |-- stress_attention_memory.gif   # Animated memory scaling chart for attention-only stress
|   |-- stress_fullblock_memory.gif   # Animated memory scaling chart for full-block stress
|   |-- render_memory_gifs.py         # Rebuilds the GIFs from archived result values
|
|-- baseline/                         # Executable baseline model
|   |-- transformer.py                # Causal self-attention, Transformer block, LM wrapper
|
|-- benchmarks/                       # CLI benchmark entrypoints
|   |-- run_stress_test.py            # Stress benchmark and archived stress report
|   |-- run_tiny_benchmark.py         # TinyStories GPT rerun and archived quality report
|   |-- run_niah_test.py              # NIAH report and prompt dry run
|
|-- utils/                            # Shared measurement utilities
|   |-- metrics.py                    # Timing, tokens/s, parameter counts, Markdown table helper
|   |-- memory.py                     # CUDA peak memory and CPU RSS memory helpers
|
|-- results/                          # Published benchmark outputs
|   |-- stress_attention.md           # Attention-only stress results
|   |-- stress_fullblock.md           # Attention + FFN stress results
|   |-- tinystories_report.md         # TinyStories validation loss and PPL comparison
|   |-- niah_report.md                # Retrieval limitation report
|
|-- docs/                             # Deep-dive documentation
|   |-- methodology.md                # Measurement rules, disclosure boundary, benchmark meaning
```

---

## Results Snapshot

| Evaluation | Main Observation | Report |
|---|---|---|
| **Attention Stress** | ECHO memory stayed stable while Transformer memory scaled sharply | [`stress_attention.md`](./results/stress_attention.md) |
| **Full Block Stress** | GPT OOMed at 8192 tokens on T4; ECHO completed the archived run | [`stress_fullblock.md`](./results/stress_fullblock.md) |
| **TinyStories Quality** | ECHO showed lower validation loss and PPL under the tested configuration and model scale | [`tinystories_report.md`](./results/tinystories_report.md) |
| **NIAH Retrieval** | Failure analysis shows ECHO did not recover the inserted fact, highlighting a limitation in long-range retrieval under this formulation | [`niah_report.md`](./results/niah_report.md) |

---

## Disclosure & Safety

This repository is not intended to provide a reproducible implementation of the ECHO architecture.

- **Private backend boundary** - ECHO implementation code is intentionally not included.
- **No fake implementation** - the public package avoids ECHO stubs that would imply reproducibility.
- **Reproducible baseline** - Transformer code is included and can be rerun.
- **Archived result labeling** - ECHO numbers are presented as archived private-run outputs.
- **Dataset control** - TinyStories reruns require an explicit local dataset path.
- **Git hygiene** - generated runs and large raw assets should stay out of the public package unless intentionally published.

---

## Testing

Use the CLI smoke checks from inside `public_benchmark_layout`:

```powershell
python -m benchmarks.run_stress_test --report-only
python -m benchmarks.run_stress_test --mode attention --contexts 4 --dim 16 --heads 4 --batch-size 1 --warmup 0 --reps 1 --device cpu
python -m benchmarks.run_tiny_benchmark --report-only
python -m benchmarks.run_niah_test --dry-run
```

Current local validation: all public CLI checks above run successfully.

---

<div align="center">

**A benchmark-first public artifact for evaluating efficiency, quality, and failure modes without overstating reproducibility.**

[`Methodology`](./docs/methodology.md) · [`Stress Full Block`](./results/stress_fullblock.md) · [`TinyStories`](./results/tinystories_report.md) · [`NIAH`](./results/niah_report.md)

</div>
