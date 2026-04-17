"""
Neural network building blocks implemented from scratch.
"""

from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import Module, Parameter
import math


class Linear(Module):
    """A linear transformation layer (fully connected).

    Computes y = xW^T where W is a weight matrix of shape (out_features, in_features).
    No bias term is included (common practice in modern LLMs).

    Args:
        in_features: Size of input features.
        out_features: Size of output features.
        device: Device to place parameters on.
        dtype: Data type for parameters.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        device=None,
        dtype=None,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        # Xavier/He initialization scaled for linear layers: sigma = sqrt(2 / (in + out))
        sigma = (2.0 / (in_features + out_features)) ** 0.5
        weight = torch.empty(out_features, in_features, device=device, dtype=dtype)
        torch.nn.init.trunc_normal_(weight, mean=0.0, std=sigma, a=-3 * sigma, b=3 * sigma)

        self.weight = Parameter(weight)

    def forward(self, x: Tensor) -> Tensor:
        """Apply linear transformation to input tensor.

        Args:
            x: Input tensor of shape (..., in_features).

        Returns:
            Output tensor of shape (..., out_features).
        """
        return torch.matmul(x, self.weight.T)


class Embedding(Module):
    """Token embedding layer that maps integer token IDs to dense vectors.

    Stores an embedding matrix of shape (num_embeddings, embedding_dim) and
    performs lookup by indexing into this matrix.

    Args:
        num_embeddings: Size of vocabulary (number of unique tokens).
        embedding_dim: Dimensionality of each embedding vector.
        device: Device to place parameters on.
        dtype: Data type for embeddings.
    """

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        device=None,
        dtype=None,
    ) -> None:
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim

        # Initialize with N(0, 1) truncated to [-3, 3]
        weight = torch.empty(num_embeddings, embedding_dim, device=device, dtype=dtype)
        torch.nn.init.trunc_normal_(weight, mean=0.0, std=1.0, a=-3.0, b=3.0)

        self.weight = Parameter(weight)

    def forward(self, token_ids: Tensor) -> Tensor:
        """Look up embedding vectors for token IDs.

        Args:
            token_ids: Token indices of shape (...,).

        Returns:
            Embedding vectors of shape (..., embedding_dim).
        """
        return self.weight[token_ids]


class LayerNorm(Module):
    """Layer normalization module.

    Normalizes activations by subtracting mean and dividing by standard deviation
    along the last dimension, then applies a learnable affine transformation.

    Formula: output = (input - mean) / sqrt(var + eps) * weight + bias

    Args:
        dmodel: Dimensionality of the input features.
        eps: Small constant for numerical stability (prevents division by zero).
        device: Device to place parameters on.
        dtype: Data type for parameters.
    """

    def __init__(
        self,
        dmodel: int,
        eps: float = 1e-5,
        device=None,
        dtype=None,
    ) -> None:
        super().__init__()
        self.dmodel = dmodel
        self.eps = eps

        weight = torch.ones(dmodel, device=device, dtype=dtype)
        bias = torch.zeros(dmodel, device=device, dtype=dtype)

        self.weight = Parameter(weight)
        self.bias = Parameter(bias)

    def forward(self, x: Tensor) -> Tensor:
        """Apply layer normalization to input.

        Args:
            x: Input tensor of shape (batch, ..., dmodel).

        Returns:
            Normalized tensor of same shape as input.
        """
        in_dtype = x.dtype
        # Upcast to float32 for numerical stability during normalization
        x = x.to(torch.float32)

        # Compute mean and variance along the feature dimension (last dim)
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)

        # Normalize and apply learnable scale (weight) and shift (bias)
        x_normalized = (x - mean) / torch.sqrt(var + self.eps)
        result = x_normalized * self.weight + self.bias

        # Return in original dtype
        return result.to(in_dtype)


class FeedForward(Module):
    """Position-wise feed-forward network (FFN).

    Two linear layers with ReLU activation in between, applied independently
    to each position. The inner dimension is typically 4x the model dimension.

    Formula: FFN(x) = W2(ReLU(W1*x))

    Args:
        d_model: Input and output dimensionality.
        d_ff: Inner feed-forward dimension (defaults to 4 * d_model).
    """

    def __init__(self, d_model: int, d_ff: int | None = None) -> None:
        super().__init__()
        if d_ff is None:
            d_ff = 4 * d_model
        self.d_model = d_model
        self.d_ff = d_ff
        self.fc1 = Linear(d_model, d_ff)
        self.fc2 = Linear(d_ff, d_model)

    def forward(self, x: Tensor) -> Tensor:
        """Apply feed-forward network to input.

        Args:
            x: Input tensor of shape (batch, seq_len, d_model).

        Returns:
            Output tensor of same shape.
        """
        # First linear projection to higher dimension
        hidden = self.fc1(x)
        # ReLU activation: max(0, x)
        hidden = torch.clamp(hidden, min=0)
        # Project back to model dimension
        return self.fc2(hidden)


class SinusoidalPositionalEncoding(Module):
    """Fixed sinusoidal positional embeddings.

    Injects position information into token representations using sine and cosine
    functions at different frequencies. Each dimension uses a different frequency.

    PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))

    Unlike learned positional embeddings, these are fixed (not learnable).

    Args:
        d_model: Dimensionality of embeddings.
        max_seq_len: Maximum sequence length to precompute positional encodings for.
        device: Device to store the encoding buffer on.
        dtype: Data type for encodings.
    """

    def __init__(
        self,
        d_model: int,
        max_seq_len: int,
        device=None,
        dtype=None,
    ) -> None:
        super().__init__()

        # Create position indices: [0, 1, 2, ..., max_seq_len-1] shaped (max_seq_len, 1)
        position = torch.arange(max_seq_len, device=device).unsqueeze(1)
        # Frequency terms: exp(-log(10000) * 2i/d_model) for even indices i
        div_term = torch.exp(
            torch.arange(0, d_model, 2, device=device, dtype=torch.float32) * (-math.log(10000.0) / d_model)
        )

        # Precompute all positional encodings
        pe = torch.zeros(max_seq_len, d_model, device=device, dtype=torch.float32)
        # Even dimensions: sin(position * div_term)
        pe[:, 0::2] = torch.sin(position * div_term)
        # Odd dimensions: cos(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        if dtype is not None:
            pe = pe.to(dtype)

        # Register as non-persistent buffer (not saved in state_dict)
        self.register_buffer("pe", pe, persistent=False)

    def forward(self, token_positions: Tensor) -> Tensor:
        """Retrieve positional embeddings for given positions.

        Args:
            token_positions: Position indices of shape (..., seq_len).

        Returns:
            Positional embeddings of shape (..., seq_len, d_model).
        """
        return self.pe[token_positions]


def softmax(x: Tensor, dim: int) -> Tensor:
    """Numerically stable softmax function.

    Applies softmax along the specified dimension, using max subtraction
    for numerical stability (prevents overflow in exp).

    Args:
        x: Input tensor.
        dim: Dimension to apply softmax along.

    Returns:
        Probability distribution (sums to 1) along the specified dimension.
    """
    # Subtract max for numerical stability (exp(x - max) prevents overflow)
    x_max = x.max(dim=dim, keepdim=True).values
    exp_x = torch.exp(x - x_max)
    # Normalize to get probabilities
    return exp_x / exp_x.sum(dim=dim, keepdim=True)


def cross_entropy(logits: Tensor, targets: Tensor) -> Tensor:
    """Compute cross-entropy loss for language modeling.

    Computes negative log-likelihood of the correct class:
    -log(softmax(logits)[target])

    Uses numerical stabilization techniques: max subtraction and log-sum-exp trick.

    Args:
        logits: Raw model outputs of shape (batch, vocab_size).
        targets: Correct token indices of shape (batch,).

    Returns:
        Scalar loss value (mean across batch).
    """
    x_max = logits.max(dim=-1, keepdim=True).values
    exp_x = torch.exp(logits - x_max)
    log_sum_exp = torch.log(exp_x.sum(dim=-1))
    correct_class_logits = (logits - x_max).gather(1, targets.unsqueeze(1)).squeeze(1)
    return (-correct_class_logits + log_sum_exp).mean()


def scaled_dot_product_attention(
    Q: Tensor,
    K: Tensor,
    V: Tensor,
    mask: Tensor | None = None,
) -> Tensor:
    """Scaled dot-product attention mechanism.

    Computes attention weights from query-key comparisons and applies them to values.

    Formula: softmax(QK^T / sqrt(d_k)) * V

    Args:
        Q: Query tensor of shape (..., seq_len_q, d_k).
        K: Key tensor of shape (..., seq_len_k, d_k).
        V: Value tensor of shape (..., seq_len_v, d_v). Typically seq_len_k == seq_len_v.
        mask: Optional boolean mask of shape (seq_len_q, seq_len_k).
              True = allow attention, False = prevent attention.

    Returns:
        Attention output of shape (..., seq_len_q, d_v).
    """
    # Compute scaled attention scores: QK^T / sqrt(d_k)
    d_k = Q.shape[-1]
    scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d_k)

    # Apply mask if provided (True=allow attention, False=block)
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))

    # Apply softmax to get attention weights, then weighted sum of values
    attn_weights = softmax(scores, dim=-1)
    return torch.matmul(attn_weights, V)


class MultiHeadSelfAttention(Module):
    """Multi-head self-attention layer with causal masking.

    Applies multiple attention heads in parallel, allowing the model to attend
    to different representation subspaces at different positions.

    Includes causal masking to prevent attending to future tokens (autoregressive).

    Args:
        d_model: Input and output dimensionality.
        num_heads: Number of attention heads (d_k = d_model / num_heads).
    """

    def __init__(self, d_model: int, num_heads: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        # Each head gets d_k dimensions (key/query/value)
        self.d_k = d_model // num_heads
        self.d_v = self.d_k

        # Learnable projection matrices for Q, K, V, and output
        self.q_proj = Linear(d_model, d_model)
        self.k_proj = Linear(d_model, d_model)
        self.v_proj = Linear(d_model, d_model)
        self.o_proj = Linear(d_model, d_model)

    def forward(self, x: Tensor) -> Tensor:
        """Apply multi-head self-attention with causal masking.

        Args:
            x: Input tensor of shape (batch, seq_len, d_model).

        Returns:
            Output tensor of shape (batch, seq_len, d_model).
        """
        batch_size, seq_len, _ = x.shape

        # Project input to query, key, and value vectors
        Q = self.q_proj(x)
        K = self.k_proj(x)
        V = self.v_proj(x)

        # Reshape for multi-head attention: (batch, seq_len, heads, d_k) -> (batch, heads, seq_len, d_k)
        Q = Q.view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        K = K.view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        V = V.view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)

        # Create causal mask: upper triangle (future positions) = False
        causal_mask = torch.triu(torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool), diagonal=1)

        # Apply scaled dot-product attention with causal masking
        attn_output = scaled_dot_product_attention(Q, K, V, ~causal_mask)

        # Reshape back: (batch, heads, seq_len, d_k) -> (batch, seq_len, d_model)
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)

        # Final output projection
        return self.o_proj(attn_output)
