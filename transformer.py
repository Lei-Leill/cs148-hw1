"""
Transformer language model architecture.
"""

from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import Module, Parameter, ModuleList

from eecs148b_hw1.nn_utils import (
    LayerNorm,
    MultiHeadSelfAttention,
    FeedForward,
    Embedding,
    SinusoidalPositionalEncoding,
    Linear,
)


class TransformerBlock(Module):
    """Pre-norm Transformer block.

    Contains two sub-layers: multi-head self-attention and feed-forward network.
    Uses pre-normalization (LayerNorm before sub-layer, then residual connection).

    Architecture:
        x = x + Attention(LayerNorm(x))
        x = x + FFN(LayerNorm(x))

    Args:
        d_model: Dimensionality of input and output.
        num_heads: Number of attention heads.
        d_ff: Inner dimension of feed-forward network.
    """

    def __init__(self, d_model: int, num_heads: int, d_ff: int) -> None:
        super().__init__()
        # Pre-norm for attention sub-layer
        self.ln1 = LayerNorm(d_model)
        self.attn = MultiHeadSelfAttention(d_model, num_heads)

        # Pre-norm for feed-forward sub-layer
        self.ln2 = LayerNorm(d_model)
        self.ffn = FeedForward(d_model, d_ff)

    def forward(self, x: Tensor) -> Tensor:
        """Apply one Transformer block.

        Args:
            x: Input tensor of shape (batch, seq_len, d_model).

        Returns:
            Output tensor of same shape.
        """
        # Self-attention with residual connection
        x = x + self.attn(self.ln1(x))
        # Feed-forward with residual connection
        x = x + self.ffn(self.ln2(x))
        return x


class TransformerBlockNoLN(Module):
    """Transformer block without LayerNorm (ablation).

    Contains two sub-layers: multi-head self-attention and feed-forward network.
    No layer normalization - uses direct residual connections.

    Architecture:
        x = x + Attention(x)
        x = x + FFN(x)

    Args:
        d_model: Dimensionality of input and output.
        num_heads: Number of attention heads.
        d_ff: Inner dimension of feed-forward network.
    """

    def __init__(self, d_model: int, num_heads: int, d_ff: int) -> None:
        super().__init__()
        self.attn = MultiHeadSelfAttention(d_model, num_heads)
        self.ffn = FeedForward(d_model, d_ff)

    def forward(self, x: Tensor) -> Tensor:
        """Apply one Transformer block without LayerNorm.

        Args:
            x: Input tensor of shape (batch, seq_len, d_model).

        Returns:
            Output tensor of same shape.
        """
        # Self-attention with residual connection (no LayerNorm)
        x = x + self.attn(x)
        # Feed-forward with residual connection (no LayerNorm)
        x = x + self.ffn(x)
        return x


class TransformerLM(Module):
    """Transformer language model.

    Full Transformer decoder that computes probability distributions over vocabulary
    for next-token prediction. Combines token embeddings, positional encodings,
    stacked Transformer blocks, and a language modeling head.

    Args:
        vocab_size: Size of vocabulary for output logits.
        context_length: Maximum sequence length (determines positional encoding size).
        d_model: Dimensionality of model embeddings and hidden states.
        num_layers: Number of Transformer blocks.
        num_heads: Number of attention heads per block.
        d_ff: Inner dimension of feed-forward networks (defaults to 4 * d_model).
    """

    def __init__(
        self,
        vocab_size: int,
        context_length: int,
        d_model: int,
        num_layers: int,
        num_heads: int,
        d_ff: int | None = None,
    ) -> None:
        super().__init__()
        # Token embedding layer: maps token IDs to dense vectors
        self.token_embeddings = Embedding(vocab_size, d_model)
        # Fixed sinusoidal positional encodings
        self.pos_encoding = SinusoidalPositionalEncoding(d_model, context_length)

        if d_ff is None:
            d_ff = 4 * d_model
        # Stack of Transformer blocks
        self.layers = ModuleList([TransformerBlock(d_model, num_heads, d_ff) for _ in range(num_layers)])

        # Final layer norm before LM head
        self.ln_final = LayerNorm(d_model)
        # Language modeling head: projects hidden states to vocabulary logits
        self.lm_head = Linear(d_model, vocab_size)

    def forward(self, token_ids: Tensor) -> Tensor:
        """Compute logits for next-token prediction.

        Args:
            token_ids: Input token IDs of shape (batch, seq_len).

        Returns:
            Logits of shape (batch, seq_len, vocab_size). Position i contains
            logits for predicting token i+1 given tokens 0..i.
        """
        batch_size, seq_len = token_ids.shape

        # Create position indices for each sequence in batch: [0, 1, 2, ..., seq_len-1]
        positions = torch.arange(seq_len, device=token_ids.device).unsqueeze(0).expand(batch_size, -1)

        # Add token embeddings and positional encodings
        x = self.token_embeddings(token_ids) + self.pos_encoding(positions)

        # Pass through all Transformer blocks
        for layer in self.layers:
            x = layer(x)

        # Final normalization and project to vocabulary
        x = self.ln_final(x)
        return self.lm_head(x)


class TransformerLMNoLN(Module):
    """Transformer language model without LayerNorm (ablation).

    Full Transformer decoder that computes probability distributions over vocabulary
    for next-token prediction. No layer normalization anywhere - neither in the
    transformer blocks nor at the final output.

    Args:
        vocab_size: Size of vocabulary for output logits.
        context_length: Maximum sequence length (determines positional encoding size).
        d_model: Dimensionality of model embeddings and hidden states.
        num_layers: Number of Transformer blocks.
        num_heads: Number of attention heads per block.
        d_ff: Inner dimension of feed-forward networks (defaults to 4 * d_model).
    """

    def __init__(
        self,
        vocab_size: int,
        context_length: int,
        d_model: int,
        num_layers: int,
        num_heads: int,
        d_ff: int | None = None,
    ) -> None:
        super().__init__()
        # Token embedding layer: maps token IDs to dense vectors
        self.token_embeddings = Embedding(vocab_size, d_model)
        # Fixed sinusoidal positional encodings
        self.pos_encoding = SinusoidalPositionalEncoding(d_model, context_length)

        if d_ff is None:
            d_ff = 4 * d_model
        # Stack of Transformer blocks without LayerNorm
        self.layers = ModuleList([TransformerBlockNoLN(d_model, num_heads, d_ff) for _ in range(num_layers)])

        # Language modeling head: projects hidden states to vocabulary logits (no final LayerNorm)
        self.lm_head = Linear(d_model, vocab_size)

    def forward(self, token_ids: Tensor) -> Tensor:
        """Compute logits for next-token prediction.

        Args:
            token_ids: Input token IDs of shape (batch, seq_len).

        Returns:
            Logits of shape (batch, seq_len, vocab_size). Position i contains
            logits for predicting token i+1 given tokens 0..i.
        """
        batch_size, seq_len = token_ids.shape

        # Create position indices for each sequence in batch: [0, 1, 2, ..., seq_len-1]
        positions = torch.arange(seq_len, device=token_ids.device).unsqueeze(0).expand(batch_size, -1)

        # Add token embeddings and positional encodings
        x = self.token_embeddings(token_ids) + self.pos_encoding(positions)

        # Pass through all Transformer blocks (no LayerNorm)
        for layer in self.layers:
            x = layer(x)

        # Project to vocabulary (no final LayerNorm)
        return self.lm_head(x)


class TransformerLMNoPE(Module):
    """Transformer language model without Positional Embeddings (ablation).

    Full Transformer decoder that computes probability distributions over vocabulary
    for next-token prediction. No positional encodings - the model must learn
    to infer position implicitly through attention mechanisms.

    Args:
        vocab_size: Size of vocabulary for output logits.
        context_length: Maximum sequence length (determines positional encoding size).
        d_model: Dimensionality of model embeddings and hidden states.
        num_layers: Number of Transformer blocks.
        num_heads: Number of attention heads per block.
        d_ff: Inner dimension of feed-forward networks (defaults to 4 * d_model).
    """

    def __init__(
        self,
        vocab_size: int,
        context_length: int,
        d_model: int,
        num_layers: int,
        num_heads: int,
        d_ff: int | None = None,
    ) -> None:
        super().__init__()
        # Token embedding layer: maps token IDs to dense vectors
        self.token_embeddings = Embedding(vocab_size, d_model)

        if d_ff is None:
            d_ff = 4 * d_model
        # Stack of Transformer blocks (with LayerNorm)
        self.layers = ModuleList([TransformerBlock(d_model, num_heads, d_ff) for _ in range(num_layers)])

        # Final layer norm before LM head
        self.ln_final = LayerNorm(d_model)
        # Language modeling head: projects hidden states to vocabulary logits
        self.lm_head = Linear(d_model, vocab_size)

    def forward(self, token_ids: Tensor) -> Tensor:
        """Compute logits for next-token prediction.

        Args:
            token_ids: Input token IDs of shape (batch, seq_len).

        Returns:
            Logits of shape (batch, seq_len, vocab_size). Position i contains
            logits for predicting token i+1 given tokens 0..i.
        """
        # Add token embeddings only (NO positional encodings)
        x = self.token_embeddings(token_ids)

        # Pass through all Transformer blocks
        for layer in self.layers:
            x = layer(x)

        # Final normalization and project to vocabulary
        x = self.ln_final(x)
        return self.lm_head(x)
