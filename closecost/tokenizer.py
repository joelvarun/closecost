"""Tokenizer access and the shortest tokenisation of a closing string.

The decoder emits whole tokens, so the cost of closing a document is measured
in tokens, not characters. Production vocabularies merge structural characters
into single tokens (in cl100k_base, `"},` is one token and so is `":"`), which
means the character length of a completion is a poor proxy for its cost. The
DP below returns the exact minimum number of tokens that spell a given string,
which is what the decoder reserves.
"""

from __future__ import annotations

import functools

import tiktoken

DEFAULT_ENCODING = "cl100k_base"


class Tokenizer:
    """A tiktoken encoding plus a pruned table for shortest path tokenisation."""

    def __init__(self, alphabet, encoding_name=DEFAULT_ENCODING):
        self.encoding_name = encoding_name
        self.encoding = tiktoken.get_encoding(encoding_name)
        self.alphabet = set(alphabet)
        self.table, self.max_len = self._build_table()

    def _build_table(self):
        table = {}
        max_len = 1
        for token_id, piece in _all_pieces(self.encoding_name):
            if all(ch in self.alphabet for ch in piece):
                table[piece] = token_id
                if len(piece) > max_len:
                    max_len = len(piece)
        return table, max_len

    def encode(self, text):
        return self.encoding.encode(text)

    def decode(self, ids):
        return self.encoding.decode(ids)

    def piece(self, token_id):
        return self.encoding.decode([token_id])

    def shortest(self, text):
        """Minimum token sequence spelling ``text``.

        Returns ``(count, ids)``. Every single character of the alphabet is a
        token in the vocabulary, so a solution always exists.
        """
        n = len(text)
        best = [0] * (n + 1)
        pick = [None] * (n + 1)
        for i in range(n - 1, -1, -1):
            choice = None
            score = None
            limit = min(self.max_len, n - i)
            for length in range(1, limit + 1):
                token_id = self.table.get(text[i:i + length])
                if token_id is None:
                    continue
                candidate = 1 + best[i + length]
                if score is None or candidate < score:
                    score = candidate
                    choice = (token_id, length)
            if choice is None:
                raise ValueError("character outside the vocabulary: %r" % text[i])
            best[i] = score
            pick[i] = choice
        ids = []
        position = 0
        while position < n:
            token_id, length = pick[position]
            ids.append(token_id)
            position += length
        return best[0], ids


@functools.lru_cache(maxsize=4)
def _all_pieces(encoding_name):
    """Decoded text of every ordinary token, cached per encoding."""
    encoding = tiktoken.get_encoding(encoding_name)
    pieces = []
    for token_id in range(encoding.n_vocab):
        try:
            raw = encoding.decode_single_token_bytes(token_id)
        except Exception:
            continue
        try:
            pieces.append((token_id, raw.decode("utf-8")))
        except UnicodeDecodeError:
            continue
    return tuple(pieces)
