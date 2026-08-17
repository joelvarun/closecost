"""Walkthrough: one document, one token cap, three ways of hitting it.

Run:  python examples/demo.py --cap 128 --schema incident
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from closecost import BudgetedDecoder, ContentSource, Schema
from closecost.schemas import ALL

SCHEMAS = dict(ALL)


def show(title, result, schema):
    ok = result.valid and schema.validate(result.value)
    print("%s  tokens=%d  parses=%s  schema valid=%s"
          % (title, result.tokens, result.valid, ok))
    text = result.text
    if len(text) > 320:
        text = text[:200] + " ... " + text[-100:]
    print("   " + text)
    print()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--schema", default="ticket", choices=sorted(SCHEMAS))
    parser.add_argument("--cap", type=int, default=128)
    parser.add_argument("--seed", type=int, default=4)
    parser.add_argument("--verbosity", type=float, default=2.2)
    args = parser.parse_args()

    schema = Schema(SCHEMAS[args.schema], args.schema)
    decoder = BudgetedDecoder(schema)
    source = ContentSource(schema, seed=args.seed, verbosity=args.verbosity)

    print("schema: %s" % args.schema)
    print("closing floor: %d tokens" % decoder.floor())
    print("  %s" % decoder.closure.closing_text(decoder.grammar.initial()))
    print()

    document = source.document()
    text = json.dumps(document, separators=(",", ":"))
    stream = decoder.tokenizer.encode(text)
    print("model output: %d tokens, cap is %d" % (len(stream), args.cap))
    print()

    show("truncate ", decoder.truncate(stream, args.cap), schema)
    show("repair   ", decoder.repair(stream, args.cap), schema)
    show("closecost", decoder.decode(stream, args.cap), schema)

    print("reservation trace, last steps before the decoder lands the document")
    print("%6s %14s %10s %10s" % ("step", "token", "left", "close cost"))
    state = decoder.grammar.initial()
    used = 0
    rows = []
    for token_id in stream:
        piece = decoder.tokenizer.piece(token_id)
        nxt = decoder.grammar.feed(state, piece)
        if nxt is None:
            break
        cost = decoder.closure.cost(nxt)
        if used + 1 + cost > args.cap:
            rows.append((used + 1, piece, args.cap - used, cost, "refused"))
            break
        rows.append((used + 1, piece, args.cap - used, cost, "kept"))
        state = nxt
        used += 1
    for step, piece, left, cost, verdict in rows[-8:]:
        print("%6d %14r %10d %10d  %s" % (step, piece, left, cost, verdict))
    closing = decoder.closure.closing_tokens(state)
    print()
    print("closing sequence: %d tokens  %r"
          % (len(closing), decoder.tokenizer.decode(closing)))


if __name__ == "__main__":
    main()
