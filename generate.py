import argparse
from typing import Any

import torch

from eecs148b_hw1.runtime import (
    DEFAULT_SPECIAL_TOKENS,
    get_device,
    load_model_from_checkpoint,
    load_tokenizer,
)


def sample_next_token(logits: torch.Tensor, temperature: float, top_p: float) -> int:
    """Sample the next token from logits using temperature and nucleus sampling."""
    if temperature <= 0:
        return int(torch.argmax(logits).item())

    scaled_logits = logits / temperature
    probs = torch.softmax(scaled_logits, dim=-1)

    if 0.0 < top_p < 1.0:
        sorted_probs, sorted_indices = torch.sort(probs, descending=True)
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
        keep_mask = cumulative_probs <= top_p
        keep_mask[..., 0] = True

        filtered_probs = sorted_probs * keep_mask
        filtered_probs = filtered_probs / filtered_probs.sum()
        sampled_pos = torch.multinomial(filtered_probs, num_samples=1)
        return int(sorted_indices[sampled_pos].item())

    return int(torch.multinomial(probs, num_samples=1).item())


def generate_tokens(
    model: torch.nn.Module,
    prompt_ids: list[int],
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    context_length: int,
    eos_token_id: int | None = None,
    device: str = "cpu",
) -> list[int]:
    """Generate tokens autoregressively from a prompt."""
    generated = list(prompt_ids)

    with torch.no_grad():
        for _ in range(max_new_tokens):
            window = generated[-context_length:]
            x = torch.tensor(window, dtype=torch.long, device=device).unsqueeze(0)
            logits = model(x)[0, -1, :]
            next_token = sample_next_token(logits, temperature=temperature, top_p=top_p)
            generated.append(next_token)
            if eos_token_id is not None and next_token == eos_token_id:
                break

    return generated


def resolve_tokenizer_args(args: argparse.Namespace, checkpoint_config: dict[str, Any]) -> tuple[str | None, str | None]:
    """Resolve tokenizer artifact paths from CLI overrides or checkpoint config."""
    vocab_path = args.vocab_path or checkpoint_config.get("tokenizer_vocab_path")
    merges_path = args.merges_path or checkpoint_config.get("tokenizer_merges_path")
    return vocab_path, merges_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate text from a trained Transformer LM checkpoint")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to a saved training checkpoint")
    parser.add_argument("--prompt", type=str, required=True, help="Prompt text to continue")
    parser.add_argument("--vocab-path", type=str, default=None, help="Optional tokenizer vocab JSON override")
    parser.add_argument("--merges-path", type=str, default=None, help="Optional tokenizer merges TXT override")
    parser.add_argument(
        "--special-tokens",
        nargs="+",
        default=None,
        help="Optional tokenizer special tokens override",
    )
    parser.add_argument("--max-new-tokens", type=int, default=256, help="Maximum number of new tokens to sample")
    parser.add_argument("--temperature", type=float, default=1.0, help="Sampling temperature; 0 means greedy decode")
    parser.add_argument("--top-p", type=float, default=0.9, help="Top-p / nucleus sampling threshold")
    parser.add_argument("--device", type=str, default=None, help="PyTorch device string, e.g. cpu or cuda:0")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible sampling")
    parser.add_argument("--print-token-ids", action="store_true", help="Print prompt and generated token IDs")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = get_device(args.device)
    model, checkpoint = load_model_from_checkpoint(args.checkpoint, device=device)
    config = checkpoint["config"]

    vocab_path, merges_path = resolve_tokenizer_args(args, config)
    special_tokens = args.special_tokens or config.get("special_tokens") or list(DEFAULT_SPECIAL_TOKENS)
    tokenizer = load_tokenizer(vocab_path=vocab_path, merges_path=merges_path, special_tokens=special_tokens)

    prompt_ids = tokenizer.encode(args.prompt)
    if not prompt_ids:
        raise ValueError("Prompt encodes to an empty token sequence; provide a non-empty prompt.")

    eos_token = special_tokens[0] if special_tokens else None
    eos_token_id = tokenizer.bytes_to_id.get(eos_token.encode("utf-8")) if eos_token is not None else None

    generated_ids = generate_tokens(
        model=model,
        prompt_ids=prompt_ids,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        context_length=config["context_length"],
        eos_token_id=eos_token_id,
        device=device,
    )

    generated_text = tokenizer.decode(generated_ids)
    print(generated_text)

    if args.print_token_ids:
        print("\nPrompt IDs:")
        print(prompt_ids)
        print("\nGenerated IDs:")
        print(generated_ids)


if __name__ == "__main__":
    main()
