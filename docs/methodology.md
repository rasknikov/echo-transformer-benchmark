# Methodology

This repository explicitly separates executable public code from archived private ECHO results to preserve transparency without exposing proprietary implementation details.

## Stress Benchmark

The stress benchmark measures forward and backward pass latency and memory behavior for synthetic tensors shaped like:

```text
batch_size x context_size x d_model
```

For each context size:

1. Build the model variant.
2. Run warm-up passes.
3. Run measured repetitions.
4. Record elapsed time.
5. Compute tokens per second based on processed tokens and elapsed time.
6. Record peak CUDA memory when running on CUDA.
7. Report median time and median tokens per second.

The public runner can execute the Transformer side:

```powershell
python -m benchmarks.run_stress_test --mode attention --device cuda
python -m benchmarks.run_stress_test --mode fullblock --device cuda
```

## Variants

These variants isolate the contribution of the attention mechanism versus the full Transformer block.

Attention-only:

- ECHO private attention implementation, archived result only.
- Public causal Transformer self-attention baseline.

Full block:

- ECHO private attention plus FFN block, archived result only.
- Public Transformer attention plus FFN block.

## NIAH

Needle In A Haystack inserts a unique statement into a longer context and evaluates whether the model can recover a specific fact embedded in long context, isolating long-range retrieval capability.

The public `run_niah_test.py` script includes:

- archived report printing
- prompt construction dry run
- simple generation scoring helper

It does not load the private ECHO checkpoint.

## TinyStories

The TinyStories comparison reports validation quality from controlled archived training runs under matched configurations.

The public `run_tiny_benchmark.py` script can rerun the GPT-style Transformer side when a local dataset path is provided:

```powershell
python -m benchmarks.run_tiny_benchmark --data-path path\to\tinystories.txt --device cuda
```

It records:

- best validation loss
- perplexity as `exp(best_val_loss)`
- peak memory
- elapsed training time
- generation tokens per second

Peak memory is standardized as:

- CUDA: `torch.cuda.max_memory_allocated() / (1024 ** 2)`
- CPU: peak RSS sampled during training

All memory values are reported in MB for consistency across runs.

ECHO TinyStories results remain archived only.

## Disclosure Boundary

No ECHO model code is published in this layout. That means:

- ECHO benchmark numbers are archived and documented.
- Transformer baseline measurements can be rerun.
- Methodology is visible.
- The repository does not pretend to provide a reproducible ECHO implementation.

This design ensures that results can be inspected and interpreted without implying full reproducibility of the private model.
