# EfficientViT Latency Optimization: Parallel Cascaded Attention + FlashAttention

Re-implementation of **EfficientViT** (Liu et al., CVPR 2023) with two latency-oriented modifications, evaluated on CIFAR-10.

**Result:** parallelizing the Stage-2 cascaded heads and adding FlashAttention cut inference latency **63.91 ms → 47.99 ms (−24.9%)**, while Top-1 accuracy stayed at or above the baseline.

## Motivation

EfficientViT's **Cascaded Group Attention (CGA)** feeds each head's output into the next head (H1 → H2 → H3). This improves feature diversity, but the RNN-like serial dependency prevents the GPU from running heads in parallel, so it adds latency.

## What I changed

| | Change | Idea |
| --- | --- | --- |
| **V1** | Partially parallel CGA in Stage 2: `(H1 → H2) ‖ H3` | Break one link of the head chain so that part of the work runs concurrently |
| **V2** | Alternative split: `(H1 ‖ H2) → H3` | Run the first heads in parallel and feed their sum to the last head |
| **+Flash** | FlashAttention inside each head | Tiling and recomputation keep attention in SRAM and reduce HBM traffic |

**Why Stage 2 only?** I applied the parallel structure to each stage separately.

| Parallelized stage | Latency (ms) | Top-1 (%) |
| --- | --- | --- |
| Stage 1 | 65.89 | 88.74 |
| **Stage 2** | **62.36** | **89.10** |
| Stage 3 | 64.20 | 87.20 |

- **Stage 1:** feature maps are large and channels are few.
- **Stage 3:** feature maps are small, so splitting overhead exceeds the compute saved.
- **Stage 2:** gives the best balance of feature-map size and channel depth for GPU utilization.

Implementation: `model/efficientvit.py` (`structure='parallel'`, `parallel_type='parallel' | 'parallel_v2'`).

## Results (CIFAR-10)

| Model | Inference latency (ms) | Top-1 (%) | Training time |
| --- | --- | --- | --- |
| Baseline (CGA) | 63.91 | 89.14 | 5:25:10 |
| V1 `(H1→H2)‖H3` | 62.36 | 89.10 | 5:27:09 |
| V2 `(H1‖H2)→H3` | 64.39 | 88.87 | 5:33:37 |
| Baseline + Flash | 61.70 | 89.87 | 7:50:18 |
| **V1 + Flash** | **47.99** | **92.42** | 7:58:32 |

**Stage-wise inference latency (ms)**

| | Stage 1 | Stage 2 | Stage 3 | Head | Total |
| --- | --- | --- | --- | --- | --- |
| Baseline | 18.08 | 23.62 | 19.21 | 0.06 | 63.91 |
| V1 | 17.57 | 22.44 | 19.58 | 0.07 | 62.36 |
| Baseline + Flash | 19.33 | 24.82 | 14.67 | 0.07 | 61.70 |
| V1 + Flash | 12.38 | 19.73 | 13.13 | 0.07 | 47.99 |

![Accuracy vs Latency](figure/accuracy_vs_latency.png)
![FlashAttention comparison](figure/flash_attn_comparison.png)

## Takeaways

- **V1** barely changes training time (about +2 min) and lowers inference latency. **V2** is slower and less accurate, so *which* dependency you break matters.
- **FlashAttention** raises training time (about +2.5 h in this setup) but gives the largest inference gain when combined with V1.

**Caveats**
- Each configuration is a **single run**. FlashAttention computes exact attention, so the accuracy gap between the Flash and non-Flash runs (about 89% vs 92%) most likely reflects run-to-run variance and different training runs rather than an effect of FlashAttention itself. Latency is the main claim.
- Latency was measured on a single GPU. The exact device and batch size were not recorded in the original report; `benchmarks/` contains the measurement scripts.

## Setup

| | CIFAR-10 (used) | ImageNet (supported) |
| --- | --- | --- |
| img_size / patch_size | 32 / 2 | 224 / 16 |
| embed_dim | [128, 192, 224] | [128, 192, 224] |
| depth | [1, 2, 3] | [1, 2, 3] |
| num_heads | [4, 3, 2] | [4, 3, 2] |
| window_size | [4, 4, 4] | [7, 7, 7] |
| kernels | [7, 5, 3, 3] | [7, 5, 3, 3] |

## Getting started

Install dependencies:

```bash
pip install -r requirements.txt
```

Train:

```bash
python main.py --model EfficientViT_M4 --data-path $PATH_TO_CIFAR10 --dist-eval
```

Evaluate:

```bash
python main.py --eval --model EfficientViT_M4 --resume ./efficientvit_m4.pth --data-path $PATH_TO_CIFAR10
```

**Benchmarks** (`benchmarks/`)
- `speed_test.py`: throughput on GPU and CPU
- `benchmark_stages.py` and `benchmark_stages_parallel.py`: stage-wise latency profiling
- `verify_flash_attn.py`: checks the FlashAttention integration
- `evaluate_accuracy.py`: accuracy evaluation

The full project slides (in Korean) are in [`docs/final_project_slides.pdf`](docs/final_project_slides.pdf).

## Acknowledgement

Based on the official [EfficientViT](https://github.com/microsoft/Cream/tree/main/EfficientViT) design. Code builds on [Swin Transformer](https://github.com/microsoft/swin-transformer), [LeViT](https://github.com/facebookresearch/LeViT), [pytorch-image-models](https://github.com/rwightman/pytorch-image-models), and [PyTorch](https://github.com/pytorch/pytorch).

## License

[MIT](LICENSE)
