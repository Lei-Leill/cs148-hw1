#!/usr/bin/env python3
"""Section 2.7: Experiments with Tokenizers

This script performs experiments on the TinyStories dataset using the trained BPE tokenizer:
(a) Compute compression ratio (bytes/token) on 10 sampled documents
(b) Encode training and validation datasets as NumPy uint16 arrays

Usage:
    python experiments.py              # Run both parts
    python experiments.py --part a     # Run only part (a)
    python experiments.py --part b     # Run only part (b)
"""

from __future__ import annotations

import os
import sys

import numpy as np
from tqdm import tqdm

from eecs148b_hw1.runtime import load_tokenizer


def part_a_compression_ratio():
    """Part (a): Compute compression ratio on 10 documents."""
    print("=" * 70)
    print("Part (a): Compression Ratio on 10 Documents")
    print("=" * 70)

    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    DATA_DIR = os.path.join(os.path.dirname(SCRIPT_DIR), "data")
    TRAIN_PATH = os.path.join(DATA_DIR, "TinyStoriesV2-GPT4-train.txt")

    tokenizer = load_tokenizer()
    print(f"Tokenizer loaded. Vocab size: {len(tokenizer.vocab)}, Merges: {len(tokenizer.merges)}")

    # Read first 10 documents from training data
    with open(TRAIN_PATH, "r", encoding="utf-8") as f:
        content = f.read()

    # Split on special token to get individual documents
    # The dataset format is: doc1<|endoftext|>doc2<|endoftext|>...
    special_token = "<|endoftext|>"
    documents = content.split(special_token)

    # Take first 10 non-empty documents
    documents = [doc.strip() for doc in documents if doc.strip()][:10]

    print(f"\nAnalyzing {len(documents)} documents...\n")

    total_bytes = 0
    total_tokens = 0

    for i, doc in enumerate(documents):
        # Count raw bytes (UTF-8 encoding)
        doc_bytes = len(doc.encode("utf-8"))

        # Encode to token IDs
        token_ids = tokenizer.encode(doc)
        num_tokens = len(token_ids)

        # Compute ratio for this document
        if num_tokens > 0:
            doc_ratio = doc_bytes / num_tokens
        else:
            doc_ratio = 0.0

        total_bytes += doc_bytes
        total_tokens += num_tokens

        print(f"Document {i + 1}:")
        print(f"  Bytes: {doc_bytes}, Tokens: {num_tokens}, Ratio: {doc_ratio:.2f} bytes/token")
        print(f"  Preview: {doc[:50]}..." if len(doc) > 50 else f"  Content: {doc}")
        print(f"  Tokens: {token_ids[:15]}..." if len(token_ids) > 50 else f"  Tokens: {token_ids}")
        print()

    overall_ratio = total_bytes / total_tokens if total_tokens > 0 else 0.0
    print("-" * 70)
    print(f"OVERALL COMPRESSION RATIO: {overall_ratio:.2f} bytes/token")
    print(f"Total: {total_bytes} bytes, {total_tokens} tokens")
    print("-" * 70)

    return overall_ratio


def part_b_encode_datasets():
    """Part (b): Encode train and validation datasets as uint16 NumPy arrays.

    This function encodes the entire TinyStories training and validation datasets
    into sequences of token IDs, then saves them as NumPy arrays in uint16 format.

    The choice of uint16 is optimal for this task because:
    - Our vocabulary size is 10,000 (token IDs: 0-9999)
    - uint16 can store values from 0 to 65,535 (sufficient range)
    - Using a smaller dtype saves 50% memory vs uint32 (2 bytes vs 4 bytes per token)

    Output files:
        - train_ids.npy: NumPy array of training token IDs (uint16)
        - valid_ids.npy: NumPy array of validation token IDs (uint16)

    Each line in the input file is treated as a separate document and encoded
    independently. The progress bar shows how many documents have been processed.
    """
    print("=" * 70)
    print("Part (b): Encode Datasets as NumPy Arrays")
    print("=" * 70)

    # Define file paths relative to this script's location
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    DATA_DIR = os.path.join(os.path.dirname(SCRIPT_DIR), "data")
    TRAIN_PATH = os.path.join(DATA_DIR, "TinyStoriesV2-GPT4-train.txt")
    VALID_PATH = os.path.join(DATA_DIR, "TinyStoriesV2-GPT4-valid.txt")
    TRAIN_OUTPUT_PATH = os.path.join(DATA_DIR, "train_ids.npy")
    VALID_OUTPUT_PATH = os.path.join(DATA_DIR, "valid_ids.npy")

    # Load the pre-trained tokenizer (vocabulary + merges)
    tokenizer = load_tokenizer()
    print(f"Tokenizer loaded. Vocab size: {len(tokenizer.vocab)}, Merges: {len(tokenizer.merges)}")

    # =========================================================================
    # Encode training set
    # =========================================================================
    print("\nEncoding training dataset...")

    # First pass: count total number of non-empty lines (documents) for progress bar.
    # This is a cheap operation since we just count newlines, not process content.
    with open(TRAIN_PATH, "r", encoding="utf-8") as f:
        total_train_lines = sum(1 for line in f if line.strip())
    print(f"Total documents: {total_train_lines:,}")

    # Second pass: actually encode each document to token IDs.
    # We use tqdm to display a progress bar showing documents processed.
    train_ids_list: list[int] = []
    with open(TRAIN_PATH, "r", encoding="utf-8") as f:
        for line in tqdm(f, total=total_train_lines, desc="Training", unit="doc"):
            line = line.strip()
            if line:
                ids = tokenizer.encode(line)
                train_ids_list.extend(ids)

    # Convert list of token IDs to a NumPy array with uint16 dtype.
    # Using uint16 saves memory: 2 bytes per token vs 4 bytes for int32.
    train_array = np.array(train_ids_list, dtype=np.uint16)
    print(f"Training set: {len(train_array)} tokens")
    print(f"  Memory: {train_array.nbytes / (1024**2):.2f} MB")
    print(f"  Max token ID: {train_array.max()}, Min: {train_array.min()}")

    # Save to .npy file for use in later sections (language model training)
    np.save(TRAIN_OUTPUT_PATH, train_array)
    print(f"  Saved to {TRAIN_OUTPUT_PATH}")

    # =========================================================================
    # Encode validation set (same process as training set)
    # =========================================================================
    print("\nEncoding validation dataset...")

    # Count total lines in validation set for progress bar
    with open(VALID_PATH, "r", encoding="utf-8") as f:
        total_valid_lines = sum(1 for line in f if line.strip())
    print(f"Total documents: {total_valid_lines:,}")

    # Encode validation documents with progress bar
    valid_ids_list: list[int] = []
    with open(VALID_PATH, "r", encoding="utf-8") as f:
        for line in tqdm(f, total=total_valid_lines, desc="Validation", unit="doc"):
            line = line.strip()
            if line:
                ids = tokenizer.encode(line)
                valid_ids_list.extend(ids)

    # Convert to NumPy array (uint16 for memory efficiency)
    valid_array = np.array(valid_ids_list, dtype=np.uint16)
    print(f"Validation set: {len(valid_array)} tokens")
    print(f"  Memory: {valid_array.nbytes / (1024**2):.2f} MB")
    print(f"  Max token ID: {valid_array.max()}, Min: {valid_array.min()}")

    # Save validation token IDs
    np.save(VALID_OUTPUT_PATH, valid_array)
    print(f"  Saved to {VALID_OUTPUT_PATH}")

    # --- Summary ---
    print("\nWhy uint16?")
    print("  - Vocab size is ~10,000 (token IDs: 0-9999)")
    print("  - uint16 range: 0 to 65,535 (sufficient for all IDs)")
    print("  - uint16 uses 2 bytes vs 4 bytes for uint32 (50% memory savings)")
    print("=" * 70)

    return len(train_array), len(valid_array)


def main():
    # Parse command line arguments
    if len(sys.argv) > 1 and sys.argv[1] == "--part":
        if len(sys.argv) < 3:
            print("Usage: python experiments.py --part [a|b]")
            sys.exit(1)
        part = sys.argv[2]
    else:
        part = "both"

    if part in ("a", "both"):
        ratio = part_a_compression_ratio()
    else:
        ratio = None

    if part in ("b", "both"):
        train_tokens, valid_tokens = part_b_encode_datasets()

    if part == "both":
        print("\n" + "=" * 70)
        print("Summary")
        print("=" * 70)
        print(f"Compression ratio (bytes/token): {ratio:.2f}")
        print(f"Training tokens: {train_tokens:,}")
        print(f"Validation tokens: {valid_tokens:,}")
        print("=" * 70)


if __name__ == "__main__":
    main()
