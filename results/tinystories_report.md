# TinyStories GPT vs ECHO

Archived training comparison between ECHO v2 and a GPT-style causal Transformer on TinyStories.

## Objective

Compare validation quality under equivalent training settings where possible, with special attention to validation loss and perplexity.

## Sources (internal run references)

The following entries refer to internal experiment runs and archives used during development. These paths are not included in this public repository and are provided only for traceability.

- `gpt_vs_echo_tiny/archives/echo_v2_20260402_212709`
- `gpt_vs_echo_tiny/archives/echo_v2_20260402_221342`
- `gpt_vs_echo_tiny/archives/gpt_20260402_215757`
- `public_benchmark_layout/results/stress_fullblock.md`

## Dataset

- dataset: TinyStories train
- size: 524,288,000 bytes
- run date: 2026-04-02

## Shared Configuration

- target_params: 1,500,000
- depth: 6
- heads: 8
- batch_size: 64
- lr: 0.0005
- max_iters: 2000
- eval_interval: 250
- eval_iters: 5
- grad_clip: 1.0
- early_stop_patience: 4
- min_delta: 0.0001
- seed: 42

## Results

| Run | Model | block_size | d_model | params | best_val_loss | PPL | tokens/s | peak_mem_mb | elapsed_s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| echo_v2_20260402_212709 | ECHO v2 | 512 | 144 | 1,552,486 | 0.860102 | 2.36340 | 207.113 | 5288.09 | 616.71 |
| echo_v2_20260402_221342 | ECHO v2 | 256 | 144 | 1,552,486 | 0.851555 | 2.34329 | 186.64 | 5300.12 | 308.16 |
| gpt_20260402_215757 | GPT | 256 | 144 | 1,554,798 | 1.010435 | 2.74679 | n/d | 1392.28* | 361.02 |

Notes:

- PPL is `exp(best_val_loss)`.
- Context 8192 is excluded from that average because GPT OOMed on the T4.
- Larger contexts were not tested because the comparison was stopped where GPT could still complete, preserving parity with ECHO.

## Main Comparison

For the matched `block_size=256` runs:

- ECHO best validation loss: 0.851555
- GPT best validation loss: 1.010435
- ECHO PPL: 2.34329
- GPT PPL: 2.74679

Under the tested configuration, ECHO showed lower validation loss and perplexity.

## Interpretation

The primary quality comparison is ECHO 256 vs GPT 256. Under the tested configuration, ECHO showed lower validation loss and lower PPL.

For long-context memory behavior, the practical boundary in the public report is the GPT OOM at 8192 tokens on the T4 in the full-block stress test. Larger contexts are intentionally omitted from this report to keep the comparison aligned with what both sides could complete.
