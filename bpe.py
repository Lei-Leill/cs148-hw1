from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator

import regex


# Regex pattern for pre-tokenization (GPT-2 style)
# Matches: contractions ('re, 'll, etc.), words (\p{L}+), numbers (\p{N}+),
# punctuation/other ([^\s\p{L}\p{N}]+), trailing whitespace (\s+(?!\S)), or regular whitespace
PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""


def _split_on_special_tokens(text: str, special_tokens: list[str]) -> list[str]:
    """Split the corpus so BPE merges never cross special-token boundaries.

    This ensures that document delimiters like <|endoftext|> are never split
    or merged with adjacent content, preserving them as atomic tokens.

    Args:
        text: The input corpus string
        special_tokens: List of special token strings (e.g., ['<|endoftext|>'])

    Returns:
        List of text chunks, split on special token boundaries (including the special tokens)
    """
    if not special_tokens:
        return [text]

    # Sort special tokens by length (longest first) to ensure longer tokens
    # are matched before shorter ones when they overlap
    sorted_tokens = sorted(special_tokens, key=len, reverse=True)

    # Build a regex pattern that matches any of the special tokens (escaped for safety)
    # Use capturing groups to include the matched tokens in the result
    pattern = "|".join(f"({regex.escape(token)})" for token in sorted_tokens)

    # Find all matches and build the result with special tokens preserved
    result: list[str] = []
    last_end = 0

    for match in regex.finditer(pattern, text):
        # Add the text before this match
        if match.start() > last_end:
            result.append(text[last_end : match.start()])
        # Add the matched special token
        result.append(match.group())
        last_end = match.end()

    # Add any remaining text after the last match
    if last_end < len(text):
        result.append(text[last_end:])

    return result


def _merge_token_pair(token_ids: list[int], pair: tuple[int, int], new_token_id: int) -> list[int]:
    """Apply a BPE merge greedily from left to right within one pre-token.

    Scans through the token IDs and replaces each occurrence of the specified
    pair with the new merged token ID. Uses left-to-right (greedy) matching.

    Args:
        token_ids: List of byte/token IDs representing a pre-token
        pair: Tuple of (first_id, second_id) to merge
        new_token_id: The ID assigned to the merged token

    Returns:
        New list of IDs with all instances of pair replaced by new_token_id
    """
    merged: list[int] = []
    i = 0
    while i < len(token_ids):
        # Check if current position matches the pair we're looking for
        if i + 1 < len(token_ids) and token_ids[i] == pair[0] and token_ids[i + 1] == pair[1]:
            # Replace the pair with the new merged token
            merged.append(new_token_id)
            i += 2  # Skip both tokens in the pair
        else:
            # Keep current token as-is
            merged.append(token_ids[i])
            i += 1
    return merged


def _iter_adjacent_pairs(token_ids: list[int]):
    """Yield all adjacent pairs of token IDs in a sequence.

    For example, [1, 2, 3] yields (1, 2) and (2, 3).
    These pairs are the candidates for BPE merging.

    Args:
        token_ids: List of token IDs

    Yields:
        Tuple of (token_id[i], token_id[i+1]) for each adjacent pair
    """
    for i in range(len(token_ids) - 1):
        yield (token_ids[i], token_ids[i + 1])


def train_bpe(
    input_path: str,
    vocab_size: int,
    special_tokens: list[str],
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    """Train a byte-level BPE tokenizer on the corpus at ``input_path``.

    The algorithm:
    1. Initialize vocabulary with base bytes (0-255) and special tokens
    2. Pre-tokenize text into words using regex pattern
    3. Count byte pair frequencies across all pre-tokens (weighted by word frequency)
    4. Iteratively merge the most frequent pair, update vocabulary and pair counts
    5. Continue until target vocab_size is reached

    Args:
        input_path: Path to the training corpus (text file)
        vocab_size: Target vocabulary size (includes base bytes + merges + special tokens)
        special_tokens: List of special token strings to add to vocabulary

    Returns:
        vocab: Dict mapping token_id -> bytes (the learned vocabulary)
        merges: List of (bytes, bytes) tuples in the order they were merged
    """
    # Read entire corpus into memory
    with open(input_path, "r", encoding="utf-8") as f:
        text = f.read()

    # Initialize vocabulary with base byte values (0-255)
    # Each ID maps to a single byte
    vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
    next_token_id = 256

    # Add special tokens to vocabulary (e.g., <|endoftext|> = 256)
    # Special tokens occupy IDs but are not included in BPE merge training
    for special_token in special_tokens:
        vocab[next_token_id] = special_token.encode("utf-8")
        next_token_id += 1

    # Pre-tokenization step: split text into coarse chunks using regex
    # This gives us "words" that we'll further split with BPE merges.
    # We count unique pre-tokens so repeated words contribute weighted counts
    # instead of forcing us to rescan identical byte sequences every merge.
    pretoken_counts: Counter[tuple[int, ...]] = Counter()
    for chunk in _split_on_special_tokens(text, special_tokens):
        # Skip chunks that are exactly special tokens - they should be preserved as-is
        if chunk in special_tokens:
            continue
        # Find all pre-tokens using the regex pattern
        for match in regex.finditer(PAT, chunk):
            pretoken = match.group().encode("utf-8")
            if pretoken:
                # Convert bytes to tuple of ints for hashability in Counter
                pretoken_counts[tuple(pretoken)] += 1

    # Convert pre-tokens to mutable lists of byte IDs for efficient in-place updates
    # Each word is now represented as a list like [104, 101, 108, 108, 111] for "hello"
    words: list[list[int]] = [list(token_ids) for token_ids in pretoken_counts]
    # Track how often each distinct word appears (for weighted pair counting)
    word_frequencies: list[int] = [pretoken_counts[tuple(word)] for word in words]

    # Initialize pair counting infrastructure
    # pair_counts: Maps (id1, id2) -> total frequency across all words
    # pair_to_words: Maps (id1, id2) -> set of word IDs containing this pair
    # This caching enables O(1) updates after each merge instead of O(n) rescanning
    pair_counts: Counter[tuple[int, int]] = Counter()
    pair_to_words: dict[tuple[int, int], set[int]] = defaultdict(set)

    # Initial scan: count all adjacent pairs in all words
    for word_id, token_ids in enumerate(words):
        word_freq = word_frequencies[word_id]
        seen_pairs_in_word = set()
        for pair in _iter_adjacent_pairs(token_ids):
            # Add word's frequency to pair count (weighted by how often this word appears)
            pair_counts[pair] += word_freq
            seen_pairs_in_word.add(pair)
        # Track which words contain each pair (for efficient updates after merges)
        for pair in seen_pairs_in_word:
            pair_to_words[pair].add(word_id)

    merges: list[tuple[bytes, bytes]] = []

    # Main merge loop: continue until we reach target vocabulary size
    while len(vocab) < vocab_size and pair_counts:
        # Find the most frequent pair
        # Tie-breaking: prefer lexicographically greater byte pair (as per assignment spec)
        # We compare by vocab[pair[0]] and vocab[pair[1]] (the byte sequences)
        best_pair = max(
            pair_counts,
            key=lambda pair: (pair_counts[pair], vocab[pair[0]], vocab[pair[1]]),
        )

        # Create new merged token in vocabulary
        left_bytes = vocab[best_pair[0]]
        right_bytes = vocab[best_pair[1]]
        vocab[next_token_id] = left_bytes + right_bytes
        merges.append((left_bytes, right_bytes))

        # Get list of words that contain this pair (only these need updated statistics)
        affected_word_ids = list(pair_to_words.pop(best_pair, ()))

        # Update pair counts for each affected word
        for word_id in affected_word_ids:
            old_word = words[word_id]
            word_freq = word_frequencies[word_id]

            # Skip single-token words (can't have pairs)
            if len(old_word) < 2:
                continue

            # Step 1: Remove old pairs from statistics
            old_pairs = list(_iter_adjacent_pairs(old_word))
            for pair in old_pairs:
                pair_counts[pair] -= word_freq
                if pair_counts[pair] == 0:
                    del pair_counts[pair]

            # Clean up pair_to_words index for old pairs
            for pair in set(old_pairs):
                pair_words = pair_to_words.get(pair)
                if pair_words is not None:
                    pair_words.discard(word_id)
                    if not pair_words:
                        del pair_to_words[pair]

            # Step 2: Apply the merge to create new word representation
            new_word = _merge_token_pair(old_word, best_pair, next_token_id)
            words[word_id] = new_word

            # Step 3: Add new pairs to statistics (from the merged word)
            new_pairs = list(_iter_adjacent_pairs(new_word))
            for pair in new_pairs:
                pair_counts[pair] += word_freq

            # Update the index for new pairs
            for pair in set(new_pairs):
                pair_to_words[pair].add(word_id)

        # Increment token ID for next merge
        next_token_id += 1

    return vocab, merges


class Tokenizer:
    """BPE Tokenizer that encodes text to token IDs and decodes token IDs back to text.

    This tokenizer uses a vocabulary and list of merges trained by the train_bpe function.
    It supports special tokens, lazy encoding via iterables, and proper handling of Unicode.

    Attributes:
        vocab: Dict mapping token ID -> bytes
        merges: List of (bytes, bytes) tuples representing merge operations in order
        special_tokens: List of special token strings
    """

    def __init__(
        self,
        vocab: dict[int, bytes],
        merges: list[tuple[bytes, bytes]],
        special_tokens: list[str] | None = None,
    ):
        """Initialize tokenizer with vocabulary and merges.

        Args:
            vocab: Dict mapping token ID to bytes (from train_bpe)
            merges: List of merge operations in order of creation
            special_tokens: Optional list of special token strings to handle during encoding
        """
        self.vocab = vocab
        self.merges = merges
        self.special_tokens = special_tokens or []

        # Build reverse lookup: bytes -> token ID for encoding
        self.bytes_to_id: dict[bytes, int] = {v: k for k, v in vocab.items()}

        # Ensure special tokens are in the vocabulary (add if missing)
        for token in self.special_tokens:
            token_bytes = token.encode("utf-8")
            if token_bytes not in self.bytes_to_id:
                # Find next available ID
                new_id = max(vocab.keys()) + 1
                self.vocab[new_id] = token_bytes
                self.bytes_to_id[token_bytes] = new_id

    @classmethod
    def from_files(
        cls,
        vocab_filepath: str,
        merges_filepath: str,
        special_tokens: list[str] | None = None,
    ) -> "Tokenizer":
        """Construct tokenizer from serialized vocabulary and merges files.

        Args:
            vocab_filepath: Path to JSON file containing vocabulary
            merges_filepath: Path to text file containing merge operations
            special_tokens: Optional list of special token strings

        Returns:
            Tokenizer instance
        """
        import json

        # Load vocabulary from JSON (strings -> convert back to bytes)
        with open(vocab_filepath, "r", encoding="utf-8") as f:
            vocab_data = json.load(f)

        # Convert string keys back to int, and string values back to bytes
        vocab: dict[int, bytes] = {}
        for key_str, value_str in vocab_data.items():
            key = int(key_str)
            # Handle the case where JSON stores strings but we need bytes
            if isinstance(value_str, str):
                value = value_str.encode("utf-8")
            else:
                value = bytes(value_str)
            vocab[key] = value

        # Load merges from text file (each line: "left_byte right_byte")
        merges: list[tuple[bytes, bytes]] = []
        with open(merges_filepath, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split(" ", 1)
                left = parts[0].encode("utf-8")
                right = parts[1].encode("utf-8") if len(parts) > 1 else b""
                merges.append((left, right))

        return cls(vocab, merges, special_tokens)

    def _pre_tokenize(self, text: str) -> list[bytes]:
        """Pre-tokenize text into chunks using regex pattern.

        Splits on special tokens first, then applies GPT-2 style regex tokenization
        within each chunk. Each pre-token is converted to UTF-8 bytes.

        Args:
            text: Input string

        Returns:
            List of pre-tokens as bytes
        """
        chunks = _split_on_special_tokens(text, self.special_tokens)
        pretokens: list[bytes] = []

        for chunk in chunks:
            # Check if this chunk is exactly a special token (matches any one of them)
            if chunk in self.special_tokens:
                pretokens.append(chunk.encode("utf-8"))
            else:
                # Apply regex pre-tokenization
                for match in regex.finditer(PAT, chunk):
                    pretoken = match.group().encode("utf-8")
                    if pretoken:
                        pretokens.append(pretoken)

        return pretokens

    def _apply_merges(self, token_bytes: list[bytes]) -> list[bytes]:
        """Apply BPE merges to a sequence of byte tokens.

        Iterates through the merge list in order, applying each merge greedily
        from left to right within the token sequence.

        Args:
            token_bytes: List of byte tokens (initially single bytes)

        Returns:
            List of merged byte sequences, each as a separate element
        """
        if not token_bytes:
            return []

        # Convert bytes to list of single-byte tokens for merging
        segments: list[bytes] = [b for b in token_bytes]

        # Apply each merge in order
        for left, right in self.merges:
            merged_pair = left + right
            new_segments: list[bytes] = []
            i = 0
            while i < len(segments):
                # Check if current pair matches the merge we're applying
                if i + 1 < len(segments) and segments[i] == left and segments[i + 1] == right:
                    # Merge the pair into a single token
                    new_segments.append(merged_pair)
                    i += 2
                else:
                    # Keep current segment as-is
                    new_segments.append(segments[i])
                    i += 1

            segments = new_segments

            # Optimization: if only one segment remains, no more merges possible
            if len(segments) == 1:
                break

        return segments

    def encode(self, text: str) -> list[int]:
        """Encode text into a sequence of token IDs.

        Steps:
            1. Pre-tokenize using regex (GPT-2 style)
            2. Split each pre-token into individual bytes
            3. Apply merges in order to merge bytes into subword tokens
            4. Convert final byte sequences to token IDs via vocabulary lookup

        Args:
            text: Input string to encode

        Returns:
            List of integer token IDs
        """
        pretokens = self._pre_tokenize(text)
        token_ids: list[int] = []

        for pretoken in pretokens:
            # Check if this is a special token
            if pretoken in self.bytes_to_id:
                token_ids.append(self.bytes_to_id[pretoken])
                continue

            # Convert pretoken bytes to list of single-byte tokens
            byte_tokens = [bytes([b]) for b in pretoken]

            # Apply BPE merges
            merged = self._apply_merges(byte_tokens)

            # Convert final byte sequences to token IDs
            for token in merged:
                if token in self.bytes_to_id:
                    token_ids.append(self.bytes_to_id[token])
                else:
                    # Fallback: encode as individual bytes (should not happen for valid vocab)
                    for b in token:
                        token_ids.append(b)

        return token_ids

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        """Lazily encode an iterable of strings to token IDs.

        This is a generator function that yields token IDs one at a time
        without loading the entire input into memory.

        Args:
            iterable: Iterable of strings (e.g., file handle, list of lines)

        Yields:
            Token IDs one at a time
        """
        for text in iterable:
            yield from self.encode(text)

    def decode(self, ids: list[int]) -> str:
        """Decode a sequence of token IDs back to text.

        Looks up each token ID in the vocabulary, concatenates all bytes,
        and decodes to a Unicode string. Malformed UTF-8 sequences are
        replaced with the Unicode replacement character (U+FFFD).

        Args:
            ids: List of token IDs to decode

        Returns:
            Decoded text string
        """
        # Concatenate all bytes from token IDs
        all_bytes = b""
        for token_id in ids:
            if token_id in self.vocab:
                all_bytes += self.vocab[token_id]
            else:
                # Handle invalid token IDs gracefully
                all_bytes += bytes([token_id]) if token_id < 256 else b""

        # Decode to Unicode, replacing malformed bytes
        return all_bytes.decode("utf-8", errors="replace")


if __name__ == "__main__":
    # BPE Training on TinyStories Dataset
    #
    # This script trains a byte-level BPE tokenizer on the TinyStories dataset
    # as specified in Homework 1, Section 2.5 (Problem: trainbpetinystories).
    #
    # The tokenizer learns to merge frequently co-occurring bytes into subword
    # tokens, resulting in a vocabulary that balances compression with semantic
    # coherence (e.g., common words like "the" become single tokens).

    import json

    import pickle

    # Configuration constants
    INPUT_PATH = "data/TinyStoriesV2-GPT4-train.txt"  # Path to TinyStories training data
    VOCAB_SIZE = 10000  # Target vocabulary size (256 base bytes + merges + special tokens)
    SPECIAL_TOKENS = ["<|endoftext|>"]  # Special token for document boundaries
    VOCAB_OUTPUT_PATH = "./eecs148b_hw1/vocab.json"  # Output file for vocabulary (JSON)
    MERGES_TXT_OUTPUT_PATH = "./eecs148b_hw1/merges.txt"  # Output file for merge operations (human-readable)
    MERGES_PKL_OUTPUT_PATH = "./eecs148b_hw1/merges.pkl"  # Output file for merge operations (binary)

    print(f"Training BPE tokenizer on {INPUT_PATH}...")
    print(f"Target vocabulary size: {VOCAB_SIZE}")

    # Train the BPE tokenizer using the train_bpe function defined above.
    # This performs the following:
    #   1. Initialize vocab with bytes 0-255 and special tokens
    #   2. Pre-tokenize text using regex pattern (GPT-2 style)
    #   3. Iteratively count byte pairs and merge most frequent ones
    #   4. Continue until vocab_size is reached
    #
    # Returns:
    #   vocab: dict[int, bytes] mapping token IDs to their byte representation
    #   merges: list[tuple[bytes, bytes]] ordered list of merge operations
    vocab, merges = train_bpe(INPUT_PATH, VOCAB_SIZE, SPECIAL_TOKENS)

    print(f"Training complete!")
    print(f"Final vocabulary size: {len(vocab)}")
    print(f"Number of merges: {len(merges)}")

    # Serialize vocabulary to JSON for later use by the Tokenizer class.
    # Convert bytes to strings for JSON serialization (using errors="replace"
    # to handle any non-UTF-8 byte sequences gracefully).
    vocab_serializable = {str(k): v.decode("utf-8", errors="replace") for k, v in vocab.items()}
    with open(VOCAB_OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(vocab_serializable, f, ensure_ascii=False, indent=2)
    print(f"Saved vocabulary to {VOCAB_OUTPUT_PATH}")

    # Serialize merges to a text file, one merge per line.
    # Each line contains two space-separated byte strings representing
    # the pair that was merged (e.g., "t h" means bytes b't' and b'h'
    # were merged into b'th').
    with open(MERGES_TXT_OUTPUT_PATH, "w", encoding="utf-8") as f:
        for left, right in merges:
            f.write(f"{left.decode('utf-8', errors='replace')} {right.decode('utf-8', errors='replace')}\n")
    print(f"Saved merges to {MERGES_TXT_OUTPUT_PATH}")

    # Serialize merges to a binary file (pickle) for direct Python loading.
    with open(MERGES_PKL_OUTPUT_PATH, "wb") as f:
        pickle.dump(merges, f)
    print(f"Saved merges to {MERGES_PKL_OUTPUT_PATH}")

    # Find and report the longest token in the vocabulary.
    # This answers part of the homework question: "What is the longest
    # token in the vocabulary? Does it make sense?"
    #
    # The longest token is typically a common word or phrase that appears
    # frequently enough in the training data to warrant its own token ID.
    longest_token_id = max(vocab, key=lambda k: len(vocab[k]))
    longest_token = vocab[longest_token_id]
    print(f"Longest token: {longest_token} (length={len(longest_token)}, id={longest_token_id})")
