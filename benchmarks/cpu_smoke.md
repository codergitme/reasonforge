# ReasonForge Benchmark Report

- **Timestamp:** `2026-12-29T11:03:43Z`
- **Host:** `Linux-6.18.65-x86_64-with-glibc2.39` | CPUs: `4` | PyTorch: `2.16.0+cpu` | CUDA: `False`
- **Mode:** `fast_cpu` | Prefill: `64` tok | Decode: `24` tok | Tasks: `3`

## 1. Model Comparison

| Model | Source | Unique | Effective | FLOPs/tok | Prefill (tok/s) | Decode (tok/s) | Latency (ms/tok) | Peak Mem (MB) | Val PPL | Code pass@1 | Math EM | Logic EM | `<think>` Fmt |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ReasonForge-tiny` | fresh_init | 4.33M | 5.91M | 35.4 MF | 1298.2 | 10.1 | 99.01 | 312.3 | 4624.91 | 0.0% | 0.0% | 0.0% | 0.0% |

## 2. Axis A — Latent Recurrent Depth Scaling (`R`)

### `ReasonForge-tiny` (fresh_init)

| Loops (`R`) | Eff. Params | FLOPs/tok | Val NLL | Val PPL | Prefill (tok/s) | Decode (tok/s) | Latency (ms/tok) | Peak Mem (MB) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4.33M | 26.0 MF | 8.4459 | 4655.86 | 2239.1 | 48.0 | 20.81 | 312.1 |
| 2 | 5.91M | 35.4 MF | 8.4392 | 4624.91 | 1298.2 | 10.1 | 99.01 | 312.3 |
| 4 | 9.06M | 54.3 MF | 8.4503 | 4676.63 | 82.6 | 2.1 | 468.86 | 312.3 |
| 8 | 15.36M | 92.1 MF | 8.4598 | 4721.26 | 218.3 | 1.9 | 514.62 | 312.3 |

## 3. Axis B — Explicit Test-Time Compute Scaling

### `ReasonForge-tiny` (fresh_init)

| Think Budget | Best-of-N | Loops (`R`) | Tasks | Accuracy | Total Gen Tokens | Wall Time (s) |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1 | 2 | 2 | 0.0% | 24 | 38.891 |
| 0 | 2 | 2 | 2 | 0.0% | 40 | 16.464 |
| 16 | 1 | 2 | 2 | 0.0% | 26 | 2.199 |
| 16 | 2 | 2 | 2 | 0.0% | 39 | 4.366 |
