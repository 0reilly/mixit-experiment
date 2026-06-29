# MixiT: Disentangling Trainable Components in the Transformer

MLX implementation of the experiments from **"Is Random Attention Sufficient for Sequence Modeling? Disentangling Trainable Components in the Transformer"** (Dong, Noci, Khodak, Li — arXiv:2506.01115).

## Overview

This code compares four transformer variants to disentangle the roles of different components:

| Variant | Attention | MLP | What it isolates |
|---------|-----------|-----|------------------|
| **Standard** | Full Q/K/V + RoPE | SwiGLU (trainable) | Baseline — all components trainable |
| **Frozen-QK** | Q/K frozen, V+O trainable | SwiGLU (trainable) | Can learnable attention weights form specialized circuits? |
| **Frozen-MLP** | Full Q/K/V + RoPE | SwiGLU (frozen) | Role of trainable MLPs in knowledge storage |
| **MixiT** | Random static mixing matrix (frozen), V+O trainable | SwiGLU (trainable) | Is *any* form of mixing sufficient, or must attention be learnable? |

All variants share the same Llama-style backbone: RoPE, SwiGLU, RMSNorm, decoder-only.

### MixiT Architecture

The MixiT attention head replaces softmax attention with a fixed random mixing matrix:

$$\text{Attn}(h_\ell) = W^v_\ell \cdot h_\ell \cdot (I + W^M_\ell - \bar{W}^M_\ell)$$

where:
- $W^v_{\ell, ij} \sim \mathcal{N}(0, 1/n)$ (trainable value projection)
- $W^M_{\ell, ij} \sim \mathcal{N}(0, 1/\sqrt{nm})$ (frozen random mixing)
- $\bar{W}^M_\ell$ contains the column-wise mean (ensures rows sum to 1)
- $I$ is the identity matrix (causal structure: each token can at least see itself)

The scaling ensures stable signal propagation across depth, provably avoiding rank collapse (Theorem 2.1).

## Tasks

Three synthetic next-token prediction tasks:

- **Retrieval (Needle in a Haystack):** Copy a token from an earlier position. Tests in-context retrieval.
- **Decimal Addition:** Sum two multi-digit numbers. Tests algorithmic reasoning.
- **Dyck-1 (Parentheses Balancing):** Predict the next token in a Dyck word. Tests stack-like state tracking.

## Results

All experiments: 4-layer transformer, hidden dim 256, 4 heads (64 per head), vocab size 256, max seq len 128.

| Variant | Retrieval | Addition | Dyck-1 |
|---------|:---------:|:--------:|:------:|
| **Standard** | 2.91% | 21.25% | 59.87% |
| **Frozen-QK** | 3.40% | 20.53% | 60.37% |
| **Frozen-MLP** | 3.13% | 41.44% | 60.36% |
| **MixiT** | **52.34%** | **99.99%** | **100.00%** |

Key findings (consistent with the paper):
1. **Frozen-QK** nearly matches Standard despite frozen Q/K — learnable attention weights aren't needed for induction heads.
2. **MixiT** dramatically outperforms on all three tasks — a fixed random mixing matrix with a trainable value projection is a powerful lookup mechanism.
3. **Frozen-MLP** does better on addition than Standard (41% vs 21%) — frozen MLPs act as a strong random feature map for arithmetic.

## Structure

```
mixit_experiment/
├── models.py        # All 4 transformer variants
├── tasks.py         # Task data generators (retrieval, addition, dyck)
├── train.py         # Training loop & evaluation
├── run.py           # Main entry point — run all experiments
└── final_results.json  # Benchmark results
```

## Usage

```bash
# Install dependencies
pip install mlx numpy

# Run all experiments
python run.py

# Run a single variant
python run.py --variant mixit --task retrieval --steps 2000
```

## Dependencies

- [MLX](https://github.com/ml-explore/mlx) — Apple Silicon framework
- NumPy

## Paper

> Yihe Dong, Lorenzo Noci, Mikhail Khodak, Mufan Li. *Is Random Attention Sufficient for Sequence Modeling? Disentangling Trainable Components in the Transformer.* arXiv:2506.01115, 2025.
