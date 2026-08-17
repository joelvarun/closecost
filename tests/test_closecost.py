"""Tests for the grammar, the closing cost and the guarantee the decoder makes.

Run with:  python -m unittest discover -s tests -v
"""

from __future__ import annotations

import json
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from closecost import BudgetedDecoder, ContentSource, Grammar, Schema, repair
from closecost.schemas import ALL

CAPS = (48, 64, 96, 128, 192, 256)


def build(name, raw):
    schema = Schema(raw, name)
    return schema, BudgetedDecoder(schema)


class GrammarTest(unittest.TestCase):
    def test_accepts_generated_documents(self):
        for name, raw in ALL:
            schema = Schema(raw, name)
            grammar = Grammar(schema)
            source = ContentSource(schema, seed=3, verbosity=2.0)
            for _ in range(50):
                text = json.dumps(source.document(), separators=(",", ":"))
                state = grammar.feed(grammar.initial(), text)
                self.assertIsNotNone(state, "rejected a valid document: %s" % text)
                self.assertTrue(grammar.is_accepting(state))

    def test_rejects_missing_required_property(self):
        schema, _ = build("ticket", ALL[0][1])
        grammar = Grammar(schema)
        bad = '{"ticket_id":1,"category":"other","priority":"low","resolved":true}'
        state = grammar.feed(grammar.initial(), bad)
        self.assertIsNone(state)  # summary is required and was skipped

    def test_rejects_unknown_property_and_bad_enum(self):
        schema, _ = build("ticket", ALL[0][1])
        grammar = Grammar(schema)
        self.assertIsNone(grammar.feed(grammar.initial(), '{"nope"'))
        self.assertIsNone(
            grammar.feed(grammar.initial(), '{"ticket_id":1,"category":"blue"')
        )

    def test_prefix_of_valid_document_is_alive(self):
        schema, decoder = build("incident", ALL[2][1])
        grammar = Grammar(schema)
        source = ContentSource(schema, seed=5, verbosity=2.0)
        text = json.dumps(source.document(), separators=(",", ":"))
        for cut in range(1, len(text)):
            self.assertIsNotNone(
                grammar.feed(grammar.initial(), text[:cut]),
                "prefix rejected at %d" % cut,
            )


class ClosureTest(unittest.TestCase):
    def test_closing_sequence_lands_the_document(self):
        for name, raw in ALL:
            schema, decoder = build(name, raw)
            grammar = decoder.grammar
            source = ContentSource(schema, seed=11, verbosity=2.0)
            for _ in range(20):
                text = json.dumps(source.document(), separators=(",", ":"))
                for cut in range(1, len(text)):
                    state = grammar.feed(grammar.initial(), text[:cut])
                    closing = decoder.closure.closing_text(state)
                    if closing is None:
                        continue
                    landed = grammar.feed(state, closing)
                    self.assertIsNotNone(landed, "closing rejected: %r" % closing)
                    self.assertTrue(grammar.is_accepting(landed))
                    value = json.loads(text[:cut] + closing)
                    self.assertTrue(schema.validate(value))

    def test_cost_matches_emitted_tokens(self):
        schema, decoder = build("product", ALL[1][1])
        grammar = decoder.grammar
        source = ContentSource(schema, seed=13, verbosity=2.0)
        text = json.dumps(source.document(), separators=(",", ":"))
        for cut in range(1, len(text)):
            state = grammar.feed(grammar.initial(), text[:cut])
            tokens = decoder.closure.closing_tokens(state)
            self.assertEqual(len(tokens), decoder.closure.cost(state))
            self.assertEqual(
                decoder.tokenizer.decode(tokens),
                decoder.closure.closing_text(state),
            )

    def test_shortest_tokenisation_is_optimal(self):
        schema, decoder = build("ticket", ALL[0][1])
        tokenizer = decoder.tokenizer
        samples = [
            '","summary":"","resolved":false}',
            '"}',
            '0,"category":"other","priority":"low","summary":"","resolved":false}',
            '{"ticket_id":0,"category":"other","priority":"low","summary":"",'
            '"resolved":false}',
        ]
        for text in samples:
            count, ids = tokenizer.shortest(text)
            self.assertEqual(tokenizer.decode(ids), text)
            self.assertEqual(count, len(ids))
            self.assertEqual(count, _brute_force_shortest(tokenizer, text))
            # Never worse than what ordinary greedy merging would spend.
            self.assertLessEqual(count, len(tokenizer.encode(text)))


class DecoderTest(unittest.TestCase):
    def test_output_is_always_valid_and_within_budget(self):
        for name, raw in ALL:
            schema, decoder = build(name, raw)
            source = ContentSource(schema, seed=17, verbosity=2.4)
            for _ in range(40):
                text = json.dumps(source.document(), separators=(",", ":"))
                ids = decoder.tokenizer.encode(text)
                for cap in CAPS:
                    if cap < decoder.floor():
                        continue
                    out = decoder.decode(ids, cap)
                    self.assertTrue(out.valid, "unparseable at cap %d" % cap)
                    self.assertTrue(
                        schema.validate(out.value),
                        "schema invalid at cap %d: %s" % (cap, out.text),
                    )
                    self.assertLessEqual(out.tokens, cap)

    def test_budget_below_floor_is_rejected(self):
        schema, decoder = build("incident", ALL[2][1])
        with self.assertRaises(ValueError):
            decoder.decode([], decoder.floor() - 1)

    def test_untruncated_stream_is_passed_through(self):
        schema, decoder = build("product", ALL[1][1])
        source = ContentSource(schema, seed=19, verbosity=1.0)
        text = json.dumps(source.document(), separators=(",", ":"))
        ids = decoder.tokenizer.encode(text)
        out = decoder.decode(ids, len(ids) + 64)
        self.assertEqual(out.text, text)
        self.assertFalse(out.closed)


class RepairTest(unittest.TestCase):
    def test_repair_always_parses(self):
        schema, decoder = build("incident", ALL[2][1])
        source = ContentSource(schema, seed=23, verbosity=2.0)
        for _ in range(10):
            text = json.dumps(source.document(), separators=(",", ":"))
            for cut in range(1, len(text)):
                json.loads(repair(text[:cut]))


def _brute_force_shortest(tokenizer, text):
    """Independent shortest path over token boundaries, for cross checking."""
    n = len(text)
    best = {n: 0}
    for i in range(n - 1, -1, -1):
        options = []
        for j in range(i + 1, n + 1):
            if text[i:j] in tokenizer.table and j in best:
                options.append(1 + best[j])
        if options:
            best[i] = min(options)
    return best[0]


if __name__ == "__main__":
    unittest.main()
