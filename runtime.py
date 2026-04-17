from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch.optim import AdamW

from eecs148b_hw1.bpe import Tokenizer
from eecs148b_hw1.transformer import TransformerLM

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


def build_model_from_config(config: dict[str, Any], device: str = "cpu") -> TransformerLM:
    """Construct a TransformerLM from a saved config dictionary."""
    model = TransformerLM(
        vocab_size=config["vocab_size"],
        context_length=config["context_length"],
        d_model=config["d_model"],
        num_layers=config["num_layers"],
        num_heads=config["num_heads"],
        d_ff=config.get("d_ff"),
    )
    return model.to(device)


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


def save_checkpoint(
    checkpoint_path: str,
    model: TransformerLM,
    optimizer: AdamW,
    scheduler: torch.optim.lr_scheduler.LambdaLR,
    step: int,
    config: dict[str, Any],
    metrics: dict[str, Any] | None = None,
) -> None:
    """Save a training checkpoint to a single file path."""
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "step": step,
        "config": config,
    }
    if metrics is not None:
        checkpoint["metrics"] = metrics

    checkpoint_file = Path(checkpoint_path)
    checkpoint_file.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, checkpoint_file)


def load_checkpoint(
    checkpoint_path: str,
    model: TransformerLM,
    optimizer: AdamW | None = None,
    scheduler: torch.optim.lr_scheduler.LambdaLR | None = None,
    map_location: str = "cpu",
) -> dict[str, Any]:
    """Load a checkpoint into the provided objects and return the full payload."""
    checkpoint = torch.load(checkpoint_path, map_location=map_location)

    model.load_state_dict(checkpoint["model_state_dict"])

    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    if scheduler is not None and "scheduler_state_dict" in checkpoint:
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

    return checkpoint


def load_model_from_checkpoint(checkpoint_path: str, device: str = "cpu") -> tuple[TransformerLM, dict[str, Any]]:
    """Rebuild a model from checkpoint metadata and load its weights."""
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model = build_model_from_config(checkpoint["config"], device=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint
