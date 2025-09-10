"""Multi-head self-attention — forward pass.

Implements the operation derived in `notes/attention.md`:

    Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V

with multi-head decomposition computed jointly via reshape rather than as
separate per-head matmuls. The H heads share a single combined QKV
projection of shape (d_model, 3 d_model), and a single output projection
W_o of shape (d_model, d_model).

Causal masking is hardcoded — this is a decoder-only model, so position i
must never see positions j > i. The mask is applied to the pre-softmax
scores by setting future-position entries to -1e9, which after softmax
gives ~0 attention weight there.

Backward pass is implemented in a follow-up commit alongside the
notes/attention_backward.md derivation.
"""
from __future__ import annotations

import numpy as np


class MultiHeadSelfAttention:
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        *,
        rng: np.random.Generator,
    ) -> None:
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads

        scale = np.sqrt(2.0 / d_model)
        self.W_qkv = (rng.standard_normal((d_model, 3 * d_model)) * scale).astype(np.float32)
        self.b_qkv = np.zeros(3 * d_model, dtype=np.float32)
        self.W_o = (rng.standard_normal((d_model, d_model)) * scale).astype(np.float32)
        self.b_o = np.zeros(d_model, dtype=np.float32)

        self._cache: dict | None = None
        self.dW_qkv: np.ndarray | None = None
        self.db_qkv: np.ndarray | None = None
        self.dW_o: np.ndarray | None = None
        self.db_o: np.ndarray | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        """x: (B, T, d_model) -> output: (B, T, d_model). Causal."""
        B, T, D = x.shape
        H, dk = self.n_heads, self.d_k

        # 1. Project to combined QKV — one matmul, then split.
        qkv = x @ self.W_qkv + self.b_qkv                              # (B, T, 3D)
        Q = qkv[..., :D]
        K = qkv[..., D : 2 * D]
        V = qkv[..., 2 * D :]

        # 2. Reshape into multi-head form: (B, T, D) -> (B, H, T, dk).
        Q = Q.reshape(B, T, H, dk).transpose(0, 2, 1, 3)
        K = K.reshape(B, T, H, dk).transpose(0, 2, 1, 3)
        V = V.reshape(B, T, H, dk).transpose(0, 2, 1, 3)

        # 3. Scaled dot-product scores — (B, H, T, T).
        scores = (Q @ K.transpose(0, 1, 3, 2)) / np.sqrt(dk)

        # 4. Causal mask — disallow attending to future positions.
        causal = np.triu(np.ones((T, T), dtype=bool), k=1)             # True above main diag
        scores = np.where(causal, np.float32(-1e9), scores)

        # 5. Softmax along the last axis (the keys axis), numerically stable.
        scores_shifted = scores - scores.max(axis=-1, keepdims=True)
        exp_scores = np.exp(scores_shifted)
        A = exp_scores / exp_scores.sum(axis=-1, keepdims=True)        # (B, H, T, T)

        # 6. Apply attention to values.
        av = A @ V                                                     # (B, H, T, dk)

        # 7. Concatenate heads: (B, H, T, dk) -> (B, T, D).
        concat = av.transpose(0, 2, 1, 3).reshape(B, T, D)

        # 8. Output projection.
        out = concat @ self.W_o + self.b_o                             # (B, T, D)

        self._cache = {
            "x": x, "Q": Q, "K": K, "V": V, "A": A, "concat": concat,
        }
        return out


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    attn = MultiHeadSelfAttention(d_model=64, n_heads=4, rng=rng)
    x = rng.standard_normal((2, 8, 64)).astype(np.float32)
    out = attn.forward(x)
    print(f"x{x.shape} -> out{out.shape}")

    A = attn._cache["A"]
    print(f"\nattention weights A: shape {A.shape}")
    print(f"  rows of A sum to 1? {np.allclose(A.sum(axis=-1), 1.0, atol=1e-5)}")

    # Causal property: position i should give 0 attention to j > i.
    causal_violations = (A * np.triu(np.ones((8, 8), dtype=bool), k=1)).sum()
    print(f"  causal violations (attention to future): {causal_violations:.6f} (must be 0)")

    # Position 0 attends only to itself — its row should be one-hot at index 0.
    print(f"  position 0 row: {A[0, 0, 0]}")
