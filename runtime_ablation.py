from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch.optim import AdamW

from eecs148b_hw1.bpe import Tokenizer
from eecs148b_hw1.transformer import TransformerLM, TransformerLMNoLN, TransformerLMNoPE

DEFAULT_SPECIAL_TOKENS = ["<|endoftext|>"]


def get_device(preferred_device: str | None = None) -> str:
    """Resolve the device to use for training or inference."""
    if preferred_device is not None:
        return preferred_device
    if torch.cuda.is_available():
        return "cuda:0"
    return "cpu"


def default_tokenizer_paths() -> tuple[str, str]:
    """Return the repo-local default tokenizer artifact paths."""
    package_dir = Path(__file__).resolve().parent
    return str(package_dir / "vocab.json"), str(package_dir / "merges.txt")


def build_model_from_config_ablation(config: dict[str, Any], device: str = "cpu"):
    """Construct appropriate TransformerLM variant from config.

    Automatically selects between baseline TransformerLM, TransformerLMNoLN,
    or TransformerLMNoPE based on config flags.
    """
    if config.get("no_ln", False):
        return TransformerLMNoLN(
            vocab_size=config["vocab_size"],
            context_length=config["context_length"],
            d_model=config["d_model"],
            num_layers=config["num_layers"],
            num_heads=config["num_heads"],
            d_ff=config.get("d_ff"),
        ).to(device)
    elif config.get("nope", False):
        return TransformerLMNoPE(
            vocab_size=config["vocab_size"],
            context_length=config["context_length"],
            d_model=config["d_model"],
            num_layers=config["num_layers"],
            num_heads=config["num_heads"],
            d_ff=config.get("d_ff"),
        ).to(device)
    else:
        return TransformerLM(
            vocab_size=config["vocab_size"],
            context_length=config["context_length"],
            d_model=config["d_model"],
            num_layers=config["num_layers"],
            num_heads=config["num_heads"],
            d_ff=config.get("d_ff"),
        ).to(device)


def load_tokenizer(
    vocab_path: str | None = None,
    merges_path: str | None = None,
    special_tokens: list[str] | None = None,
) -> Tokenizer:
    """Load the tokenizer from serialized vocabulary and merge files."""
    if vocab_path is None or merges_path is None:
        default_vocab_path, default_merges_path = default_tokenizer_paths()
        vocab_path = vocab_path or default_vocab_path
        merges_path = merges_path or default_merges_path

    return Tokenizer.from_files(
        vocab_filepath=vocab_path,
        merges_filepath=merges_path,
        special_tokens=special_tokens or DEFAULT_SPECIAL_TOKENS,
    )


def load_model_from_checkpoint_ablation(
    checkpoint_path: str, device: str = "cpu"
) -> tuple[TransformerLM | TransformerLMNoLN | TransformerLMNoPE, dict[str, Any]]:
    """Rebuild a model (any variant) from checkpoint metadata and load its weights.

    Automatically detects whether this is a baseline, NoLN, or NoPE model
    based on the config stored in the checkpoint.
    """
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model = build_model_from_config_ablation(checkpoint["config"], device=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint
