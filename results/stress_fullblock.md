# Stress Test: Attention + FFN

Archived CUDA T4 benchmark comparing private ECHO full blocks against causal Transformer full blocks.

Measurement setup:

- device: cuda (T4)
- dtype: float32
- batch_size: 2
- d_model: 176
- heads: 4
- depth: 4
- ffn_mult: 4
- warmup: 1
- reps: 5
- context_sizes: [512, 1024, 2048, 4096, 8192]
- params: about 1.496M for both stacks

| Context | ECHO time | ECHO mem | ECHO tps | GPT time | GPT mem | GPT tps | Status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 512 | 0.0273s | 98.8 | 37470.1 | 0.0131s | 130.3 | 78432.6 | OK |
| 1024 | 0.0458s | 176.0 | 44709.2 | 0.0256s | 344.7 | 79996.4 | OK |
| 2048 | 0.0833s | 311.9 | 49158.1 | 0.0850s | 1104.9 | 48187.1 | OK |
| 4096 | 0.1497s | 577.1 | 54718.5 | 0.3024s | 3989.2 | 27091.5 | OK |
| 8192 | 0.3844s | 1116.6 | 42621.8 | nan | nan | nan | GPT OOM |

Notes:

- GPT OOM at 8192 due to quadratic attention memory scaling.
- ECHO remained stable in the archived private run.
- The ECHO implementation used for this run is not included in this public layout.

