"""Budget aware decoding: never start something the budget cannot finish.

``BudgetedDecoder`` wraps a token stream. Before it accepts a token it asks the
closure cost of the state that token leads to; if the remaining budget would no
longer cover that cost, it stops taking content and emits the closing sequence
instead. The result is a document that is schema valid by construction and
never longer than the cap.

The two baselines in this module share the same stream and the same cap, so the
comparison is like for like:

    truncate  cut the stream at the cap, which is what max_tokens does today
    repair    cut at the cap, then run the schema blind repair pass
"""

from __future__ import annotations

import json

from .closure import INFINITE, ClosureCost
from .grammar import Grammar
from .schema import Schema
from .tokenizer import Tokenizer


class DecodeResult:
    __slots__ = ("text", "tokens", "forced_at", "closed", "value", "valid")

    def __init__(self, text, tokens, forced_at, closed):
        self.text = text
        self.tokens = tokens
        self.forced_at = forced_at   # token index where content stopped, or None
        self.closed = closed         # True if the decoder emitted a closing run
        try:
            self.value = json.loads(text)
            self.valid = True
        except (ValueError, TypeError):
            self.value = None
            self.valid = False

    def __repr__(self):
        return "DecodeResult(tokens=%d, closed=%s, valid=%s)" % (
            self.tokens,
            self.closed,
            self.valid,
        )


class BudgetedDecoder:
    """Schema constrained decoding with a reservation for the closing sequence."""

    def __init__(self, schema, tokenizer=None):
        if isinstance(schema, dict):
            schema = Schema(schema)
        self.schema = schema
        self.grammar = Grammar(schema)
        self.tokenizer = tokenizer or Tokenizer(schema.alphabet())
        self.closure = ClosureCost(self.grammar, self.tokenizer)
        self.steps = 0          # decode steps taken, for the overhead measurement

    def floor(self):
        """Smallest cap for which any valid document exists."""
        return self.closure.cost(self.grammar.initial())

    def decode(self, stream, budget):
        """Run ``stream`` through the decoder under a cap of ``budget`` tokens."""
        state = self.grammar.initial()
        if self.closure.cost(state) > budget:
            raise ValueError(
                "budget %d is below the schema floor of %d tokens"
                % (budget, self.closure.cost(state))
            )
        emitted = []
        forced_at = None
        for position, token_id in enumerate(stream):
            piece = self.tokenizer.piece(token_id)
            nxt = self.grammar.feed(state, piece)
            self.steps += 1
            if nxt is None:
                forced_at = position
                break  # off grammar token, a constrained decoder would resample
            reserve = self.closure.cost(nxt)
            if len(emitted) + 1 + reserve > budget:
                forced_at = position
                break
            emitted.append(token_id)
            state = nxt
            if self.grammar.is_accepting(state):
                break
        closing = []
        if not self.grammar.is_accepting(state):
            closing = self.closure.closing_tokens(state)
        tokens = emitted + closing
        return DecodeResult(
            self.tokenizer.decode(tokens), len(tokens), forced_at, bool(closing)
        )

    # -- baselines --------------------------------------------------------

    def truncate(self, stream, budget):
        tokens = list(stream[:budget])
        return DecodeResult(self.tokenizer.decode(tokens), len(tokens), None, False)

    def repair(self, stream, budget):
        from .repair import repair as repair_text

        tokens = list(stream[:budget])
        text = repair_text(self.tokenizer.decode(tokens))
        # The closers are appended after the cap, so the repaired document can
        # be longer than the cap allowed. That overrun is measured too.
        return DecodeResult(text, len(self.tokenizer.encode(text)), None, True)
