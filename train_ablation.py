import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor
from torch.optim import AdamW

from eecs148b_hw1.nn_utils import cross_entropy
from eecs148b_hw1.runtime import (
    DEFAULT_SPECIAL_TOKENS,
    default_tokenizer_paths,
    get_device,
    load_checkpoint,
    save_checkpoint,
)
from eecs148b_hw1.transformer import TransformerLM, TransformerLMNoLN, TransformerLMNoPE

ModelType = TransformerLM | TransformerLMNoLN | TransformerLMNoPE


def get_batch(
    dataset: np.ndarray, batch_size: int, context_length: int, device: str
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Given a dataset (a 1D numpy array of integers) and a desired batch size and
    context length, sample language modeling input sequences and their corresponding
    labels from the dataset.
    """
    num_samples = len(dataset) - context_length
    start_indices = np.random.randint(0, num_samples, size=(batch_size,))

    x = np.stack([dataset[i : i + context_length] for i in start_indices])
    y = np.stack([dataset[i + 1 : i + context_length + 1] for i in start_indices])

    x_tensor = torch.from_numpy(x).long().to(device)
    y_tensor = torch.from_numpy(y).long().to(device)
    return x_tensor, y_tensor


def get_linear_schedule_with_warmup(optimizer: AdamW, num_warmup_steps: int, num_training_steps: int):
    """Create a linear warmup + linear decay schedule."""

    def lr_lambda(current_step: int) -> float:
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        return max(
            0.0,
            float(num_training_steps - current_step) / float(max(1, num_training_steps - num_warmup_steps)),
        )

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def compute_loss(model: ModelType, x: Tensor, y: Tensor) -> tuple[Tensor, float]:
    """Compute next-token cross-entropy loss and perplexity."""
    logits = model(x)
    batch_size, seq_len, vocab_size = logits.shape
    logits_flat = logits.view(batch_size * seq_len, vocab_size)
    targets_flat = y.view(batch_size * seq_len)

    loss = cross_entropy(logits_flat, targets_flat)
    perplexity = math.exp(loss.item())
    return loss, perplexity


def evaluate(
    model: ModelType,
    dataset: np.ndarray,
    context_length: int,
    device: str,
    eval_batch_size: int = 32,
    max_eval_batches: int = 100,
) -> tuple[float, float]:
    """Evaluate the model on validation data."""
    was_training = model.training
    model.eval()

    num_samples = len(dataset) - context_length
    num_batches = min(num_samples // eval_batch_size, max_eval_batches)
    if num_batches <= 0:
        if was_training:
            model.train()
        return float("inf"), float("inf")

    total_loss = 0.0

    with torch.no_grad():
        for _ in range(num_batches):
            x, y = get_batch(dataset, eval_batch_size, context_length, device)
            loss, _ = compute_loss(model, x, y)
            total_loss += loss.item()

    if was_training:
        model.train()

    avg_loss = total_loss / num_batches
    avg_perplexity = math.exp(avg_loss)
    return avg_loss, avg_perplexity


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    """Append one JSON record to a metrics file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def build_config(args: argparse.Namespace, d_ff: int, vocab_path: str, merges_path: str) -> dict[str, Any]:
    """Build a serializable run config for checkpointing and later inference."""
    return {
        "vocab_size": args.vocab_size,
        "context_length": args.context_length,
        "d_model": args.d_model,
        "num_layers": args.num_layers,
        "num_heads": args.num_heads,
        "d_ff": d_ff,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "warmup_steps": args.warmup_steps,
        "beta1": args.beta1,
        "beta2": args.beta2,
        "epsilon": args.epsilon,
        "batch_size": args.batch_size,
        "max_steps": args.max_steps,
        "eval_interval": args.eval_interval,
        "eval_batch_size": args.eval_batch_size,
        "max_eval_batches": args.max_eval_batches,
        "grad_clip": args.grad_clip,
        "seed": args.seed,
        "train_data": args.train_data,
        "valid_data": args.valid_data,
        "tokenizer_vocab_path": vocab_path,
        "tokenizer_merges_path": merges_path,
        "special_tokens": list(args.special_tokens),
        "no_ln": args.no_ln,
        "nope": args.nope,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Transformer LM from scratch (ablation)")

    # Model architecture
    parser.add_argument("--vocab-size", type=int, default=10000, help="Vocabulary size")
    parser.add_argument("--context-length", type=int, default=256, help="Maximum sequence length")
    parser.add_argument("--d-model", type=int, default=512, help="Model embedding dimension")
    parser.add_argument("--num-layers", type=int, default=4, help="Number of Transformer layers")
    parser.add_argument("--num-heads", type=int, default=8, help="Number of attention heads")
    parser.add_argument("--d-ff", type=int, default=None, help="Feed-forward inner dimension (default: 4*d_model)")

    # Ablation options
    parser.add_argument("--no-ln", action="store_true", default=False, help="Remove all LayerNorm layers")
    parser.add_argument("--nope", action="store_true", default=False, help="Remove positional embeddings (NoPE)")

    # Optimizer hyperparameters
    parser.add_argument("--learning-rate", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--weight-decay", type=float, default=0.01, help="Weight decay for AdamW")
    parser.add_argument("--warmup-steps", type=int, default=100, help="Learning rate warmup steps")
    parser.add_argument("--beta1", type=float, default=0.9, help="Adam beta1")
    parser.add_argument("--beta2", type=float, default=0.95, help="Adam beta2")
    parser.add_argument("--epsilon", type=float, default=1e-8, help="Adam epsilon")
    parser.add_argument("--grad-clip", type=float, default=1.0, help="Gradient clipping threshold")

    # Training loop
    parser.add_argument("--batch-size", type=int, default=32, help="Training batch size")
    parser.add_argument("--max-steps", type=int, default=5000, help="Total training steps")
    parser.add_argument("--train-log-interval", type=int, default=10, help="Steps between training logs")
    parser.add_argument("--eval-interval", type=int, default=100, help="Steps between validation evaluations")
    parser.add_argument("--eval-batch-size", type=int, default=32, help="Validation batch size")
    parser.add_argument("--max-eval-batches", type=int, default=100, help="Maximum validation batches per eval")
    parser.add_argument("--checkpoint-interval", type=int, default=1000, help="Steps between checkpoint saves")

    # Data paths
    parser.add_argument("--train-data", type=str, required=True, help="Path to training .npy file")
    parser.add_argument("--valid-data", type=str, required=True, help="Path to validation .npy file")
    parser.add_argument("--tokenizer-vocab-path", type=str, default=None, help="Path to tokenizer vocab JSON")
    parser.add_argument("--tokenizer-merges-path", type=str, default=None, help="Path to tokenizer merges TXT")
    parser.add_argument(
        "--special-tokens",
        nargs="+",
        default=list(DEFAULT_SPECIAL_TOKENS),
        help="Special tokens that must be preserved by the tokenizer",
    )

    # Output and resuming
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints", help="Directory to save checkpoints")
    parser.add_argument("--resume-from-checkpoint", type=str, default=None, help="Path to checkpoint to resume from")
    parser.add_argument("--device", type=str, default=None, help="PyTorch device string, e.g. cpu or cuda:0")

    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")

    args = parser.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = get_device(args.device)
    print(f"Using device: {device}")

    tokenizer_vocab_path, tokenizer_merges_path = default_tokenizer_paths()
    if args.tokenizer_vocab_path is not None:
        tokenizer_vocab_path = args.tokenizer_vocab_path
    if args.tokenizer_merges_path is not None:
        tokenizer_merges_path = args.tokenizer_merges_path

    d_ff = args.d_ff if args.d_ff is not None else 4 * args.d_model
    checkpoint_dir = Path(args.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = checkpoint_dir / "metrics.jsonl"
    summary_path = checkpoint_dir / "summary.json"

    print(f"Loading training data from {args.train_data}...")
    train_dataset = np.load(args.train_data, mmap_mode="r")
    print(f"Training data shape: {train_dataset.shape}")
    print(f"Loading validation data from {args.valid_data}...")
    valid_dataset = np.load(args.valid_data, mmap_mode="r")
    print(f"Validation data shape: {valid_dataset.shape}")

    print("Initializing model...")
    if args.no_ln:
        model = TransformerLMNoLN(
            vocab_size=args.vocab_size,
            context_length=args.context_length,
            d_model=args.d_model,
            num_layers=args.num_layers,
            num_heads=args.num_heads,
            d_ff=d_ff,
        ).to(device)
        print("Using TransformerLMNoLN (no LayerNorm)")
    elif args.nope:
        model = TransformerLMNoPE(
            vocab_size=args.vocab_size,
            context_length=args.context_length,
            d_model=args.d_model,
            num_layers=args.num_layers,
            num_heads=args.num_heads,
            d_ff=d_ff,
        ).to(device)
        print("Using TransformerLMNoPE (no Positional Embeddings)")
    else:
        model = TransformerLM(
            vocab_size=args.vocab_size,
            context_length=args.context_length,
            d_model=args.d_model,
            num_layers=args.num_layers,
            num_heads=args.num_heads,
            d_ff=d_ff,
        ).to(device)
        print("Using TransformerLM (with LayerNorm and Sinusoidal PE)")

    num_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {num_params:,}")

    optimizer = AdamW(
        model.parameters(),
        lr=args.learning_rate,
        betas=(args.beta1, args.beta2),
        eps=args.epsilon,
        weight_decay=args.weight_decay,
    )
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=args.warmup_steps,
        num_training_steps=args.max_steps,
    )

    config = build_config(args, d_ff, tokenizer_vocab_path, tokenizer_merges_path)

    start_step = 0
    best_val_loss = float("inf")
    if args.resume_from_checkpoint is not None:
        checkpoint = load_checkpoint(
            args.resume_from_checkpoint,
            model,
            optimizer,
            scheduler,
            map_location="cpu",
        )
        start_step = checkpoint.get("step", 0)
        best_val_loss = checkpoint.get("metrics", {}).get("best_val_loss", float("inf"))
        print(f"Loaded checkpoint from {args.resume_from_checkpoint}, resuming at step {start_step}")

    model.train()
    print(f"Starting training for {args.max_steps} steps...")

    start_time = time.time()
    tokens_processed = start_step * args.batch_size * args.context_length
    last_train_loss = float("nan")
    last_train_perplexity = float("nan")
    last_val_loss = float("inf")
    last_val_perplexity = float("inf")

    for step in range(start_step, args.max_steps):
        step_start_time = time.time()
        x, y = get_batch(train_dataset, args.batch_size, args.context_length, device)

        optimizer.zero_grad(set_to_none=True)
        loss, perplexity = compute_loss(model, x, y)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=args.grad_clip)
        optimizer.step()
        scheduler.step()

        step_num = step + 1
        step_time = time.time() - step_start_time
        elapsed_time = time.time() - start_time
        tokens_processed += args.batch_size * args.context_length
        lr = scheduler.get_last_lr()[0]
        last_train_loss = loss.item()
        last_train_perplexity = perplexity

        if step_num % args.train_log_interval == 0:
            train_record = {
                "type": "train",
                "step": step_num,
                "train_loss": last_train_loss,
                "train_perplexity": last_train_perplexity,
                "learning_rate": lr,
                "grad_norm": float(grad_norm),
                "tokens_processed": tokens_processed,
                "step_time_sec": step_time,
                "wallclock_time_sec": elapsed_time,
            }
            append_jsonl(metrics_path, train_record)
            print(
                f"Step {step_num}/{args.max_steps} | "
                f"Loss: {last_train_loss:.4f} | "
                f"Perplexity: {last_train_perplexity:.2f} | "
                f"LR: {lr:.6f} | "
                f"GradNorm: {float(grad_norm):.3f} | "
                f"Tokens: {tokens_processed:,}"
            )

        if step_num % args.eval_interval == 0:
            last_val_loss, last_val_perplexity = evaluate(
                model,
                valid_dataset,
                args.context_length,
                device,
                eval_batch_size=args.eval_batch_size,
                max_eval_batches=args.max_eval_batches,
            )
            eval_record = {
                "type": "eval",
                "step": step_num,
                "val_loss": last_val_loss,
                "val_perplexity": last_val_perplexity,
                "tokens_processed": tokens_processed,
                "wallclock_time_sec": elapsed_time,
            }
            append_jsonl(metrics_path, eval_record)
            print(f"Validation | Loss: {last_val_loss:.4f} | Perplexity: {last_val_perplexity:.2f}")

            if last_val_loss < best_val_loss:
                best_val_loss = last_val_loss
                save_checkpoint(
                    str(checkpoint_dir / "best.pt"),
                    model,
                    optimizer,
                    scheduler,
                    step_num,
                    config,
                    metrics={
                        "best_val_loss": best_val_loss,
                        "val_loss": last_val_loss,
                        "val_perplexity": last_val_perplexity,
                        "tokens_processed": tokens_processed,
                        "wallclock_time_sec": elapsed_time,
                    },
                )

        if step_num % args.checkpoint_interval == 0:
            save_checkpoint(
                str(checkpoint_dir / f"checkpoint_{step_num}.pt"),
                model,
                optimizer,
                scheduler,
                step_num,
                config,
                metrics={
                    "best_val_loss": best_val_loss,
                    "train_loss": last_train_loss,
                    "train_perplexity": last_train_perplexity,
                    "val_loss": last_val_loss,
                    "val_perplexity": last_val_perplexity,
                    "tokens_processed": tokens_processed,
                    "wallclock_time_sec": elapsed_time,
                },
            )

    total_wallclock = time.time() - start_time
    final_metrics = {
        "best_val_loss": best_val_loss,
        "train_loss": last_train_loss,
        "train_perplexity": last_train_perplexity,
        "val_loss": last_val_loss,
        "val_perplexity": last_val_perplexity,
        "tokens_processed": tokens_processed,
        "wallclock_time_sec": total_wallclock,
    }

    save_checkpoint(
        str(checkpoint_dir / "last.pt"),
        model,
        optimizer,
        scheduler,
        args.max_steps,
        config,
        metrics=final_metrics,
    )

    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "config": config,
                "num_parameters": num_params,
                "final_metrics": final_metrics,
                "checkpoint_dir": str(checkpoint_dir.resolve()),
            },
            f,
            indent=2,
        )

    print(f"Training complete! Final checkpoint: {checkpoint_dir / 'last.pt'}")
    print(f"Best checkpoint: {checkpoint_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
