# Stress Test: Attention Only

Archived CUDA T4 benchmark comparing the private ECHO attention implementation against a causal Transformer attention baseline.

Measurement setup:

- device: cuda (T4)
- dtype: float32
- batch_size: 2
- d_model: 176
- heads: 4
- ECHO chunk: 64
- warmup: 1
- reps: 5
- context_sizes: [512, 1024, 2048, 4096, 8192]

| Context | ECHO time | ECHO mem | ECHO tps | GPT time | GPT mem | GPT tps | Status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 512 | 0.0060s | 31.6 | 170084.2 | 0.0028s | 54.5 | 366965.8 | OK |
| 1024 | 0.0106s | 46.9 | 192409.6 | 0.0071s | 156.7 | 289975.2 | OK |
| 2048 | 0.0184s | 73.8 | 222785.3 | 0.0209s | 550.5 | 196137.4 | OK |
| 4096 | 0.0356s | 123.5 | 229989.5 | 0.0696s | 2110.3 | 117711.1 | OK |
| 8192 | 0.0884s | 228.0 | 185423.6 | 0.2843s | 8329.8 | 57621.8 | OK |

The ECHO implementation used for this run is not included in this public layout.

