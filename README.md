# Transformer from Scratch

A character-level decoder-only Transformer trained on Tiny Shakespeare,
implemented end-to-end in plain NumPy. Self-attention, multi-head attention,
layer normalisation, position encodings, residual connections, and the
training loop are all written out by hand — no PyTorch, no JAX, no autograd.

The goal is the same as the [MLP-from-scratch repo](https://github.com/zaidanmir/mnist-nn-from-scratch):
make the maths visible. Every gradient is derived in the `notes/` directory
before the corresponding code is written, and the implementation matches
the derivation step for step.

## Status

Work in progress. See commits for granular progress.

## Architecture (planned)

```
input tokens
    │
    ├─► token embedding       (V × d_model)
    ├─► position encoding     (sinusoidal)
    │
    ├─► [Transformer Block] × N_layers
    │     ├─ LayerNorm
    │     ├─ Multi-Head Self-Attention (causal mask)
    │     ├─ Residual
    │     ├─ LayerNorm
    │     ├─ Position-wise MLP (2-layer)
    │     └─ Residual
    │
    ├─► LayerNorm
    ├─► Linear → V logits
    └─► softmax + cross-entropy
```

Initial sizing target: `d_model=128`, `n_heads=4`, `n_layers=4`, `block_size=128`,
trained on Tiny Shakespeare's ~1MB of text. Small enough to train on a laptop
in under an hour, big enough to produce coherent Shakespeare-like text.

## Planned components

- `src/data.py` — char tokeniser, train/val split, batched sequence iterator
- `src/attention.py` — scaled dot-product attention, multi-head attention
- `src/layers.py` — `Linear`, `LayerNorm`, position encoding, embedding lookup
- `src/model.py` — Transformer block and full decoder
- `src/losses.py` — softmax + cross-entropy with `log_softmax` for stability
- `src/train.py` — minibatch SGD/AdamW training loop
- `src/sample.py` — autoregressive generation with KV cache
- `notes/attention.md` — scaled dot-product attention derivation, sqrt(d_k) scaling
- `notes/layer_norm.md` — LayerNorm forward and gradient derivation
- `notes/kv_cache.md` — caching keys/values across decoding steps
- `train.py` — entrypoint

## Getting started

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m src.data       # downloads Tiny Shakespeare to data/
python train.py
python -m src.sample --prompt "ROMEO:"
```

## References

- Vaswani et al., *Attention Is All You Need* (2017) — the original Transformer paper.
- Karpathy, *nanoGPT* (2023) — minimal PyTorch reference; I deliberately
  avoid reading the implementation while building this, only the architectural
  description.
- Phuong & Hutter, *Formal Algorithms for Transformers* (2022) — concise
  pseudocode reference for verifying my derivations.

## Dataset

[Tiny Shakespeare](https://github.com/karpathy/char-rnn/blob/master/data/tinyshakespeare/input.txt)
— 40,000 lines of Shakespeare concatenated, ~1MB. Character-level
tokenisation gives a vocabulary of ~65 characters.
