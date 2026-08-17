"""Benchmark: schema validity of structured output under a token cap.

For every schema and every cap the same generated document is decoded three
ways, from the same token stream:

    truncate   stop at the cap, which is what max_tokens does
    repair     stop at the cap, then close the document with a schema blind pass
    closecost  reserve the closing cost and land the document inside the cap

The script writes results/metrics.json and prints the summary table that the
README quotes.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from closecost import BudgetedDecoder, ContentSource, Schema
from closecost.schemas import ALL

CAPS = (64, 96, 128, 160, 192, 256, 320)
METHODS = ("truncate", "repair", "closecost")


def fidelity(schema, reference, value):
    """Fraction of the reference leaf values that survived intact."""
    want = dict(schema.leaves(reference))
    if not want:
        return 1.0
    got = dict(schema.leaves(value)) if value is not None else {}
    kept = sum(1 for path, leaf in want.items() if got.get(path) == leaf)
    return kept / len(want)


def run(samples, verbosity, seed):
    results = {}
    timing = {"steps": 0, "seconds": 0.0}
    per_schema = {}
    for name, raw in ALL:
        schema = Schema(raw, name)
        decoder = BudgetedDecoder(schema)
        source = ContentSource(schema, seed=seed, verbosity=verbosity)
        documents = []
        for _ in range(samples):
            value = source.document()
            text = json.dumps(value, separators=(",", ":"))
            documents.append((value, text, decoder.tokenizer.encode(text)))
        lengths = sorted(len(ids) for _, _, ids in documents)
        per_schema[name] = {
            "floor_tokens": decoder.floor(),
            "floor_text": decoder.closure.closing_text(decoder.grammar.initial()),
            "median_document_tokens": lengths[len(lengths) // 2],
            "p90_document_tokens": lengths[int(0.9 * len(lengths))],
        }
        for cap in CAPS:
            if cap < decoder.floor():
                continue
            for method in METHODS:
                bucket = results.setdefault((cap, method), _empty())
                for value, text, ids in documents:
                    started = time.perf_counter()
                    before = decoder.steps
                    if method == "truncate":
                        out = decoder.truncate(ids, cap)
                    elif method == "repair":
                        out = decoder.repair(ids, cap)
                    else:
                        out = decoder.decode(ids, cap)
                    elapsed = time.perf_counter() - started
                    if method == "closecost":
                        timing["steps"] += decoder.steps - before
                        timing["seconds"] += elapsed
                    bucket["n"] += 1
                    bucket["parse"] += 1 if out.valid else 0
                    ok = out.valid and schema.validate(out.value)
                    bucket["schema"] += 1 if ok else 0
                    bucket["fidelity"] += fidelity(schema, value, out.value)
                    bucket["tokens"] += out.tokens
                    bucket["overrun"] += max(0, out.tokens - cap)
    return results, per_schema, timing


def _empty():
    return {
        "n": 0,
        "parse": 0,
        "schema": 0,
        "fidelity": 0.0,
        "tokens": 0,
        "overrun": 0,
    }


def summarise(results):
    table = {}
    for (cap, method), bucket in results.items():
        if bucket["n"] == 0:
            continue
        n = bucket["n"]
        schema_rate = bucket["schema"] / n
        mean_tokens = bucket["tokens"] / n
        table.setdefault(str(cap), {})[method] = {
            "samples": n,
            "parse_valid": round(bucket["parse"] / n, 4),
            "schema_valid": round(schema_rate, 4),
            "content_fidelity": round(bucket["fidelity"] / n, 4),
            "mean_tokens": round(mean_tokens, 2),
            "mean_overrun": round(bucket["overrun"] / n, 2),
            "tokens_per_valid_object": (
                round(mean_tokens / schema_rate, 1) if schema_rate > 0 else None
            ),
        }
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=400)
    parser.add_argument("--verbosity", type=float, default=2.2)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    started = time.perf_counter()
    results, per_schema, timing = run(args.samples, args.verbosity, args.seed)
    table = summarise(results)
    payload = {
        "config": vars(args),
        "encoding": "cl100k_base",
        "schemas": per_schema,
        "caps": table,
        "decode_overhead_us_per_token": round(
            1e6 * timing["seconds"] / max(1, timing["steps"]), 2
        ),
        "wall_seconds": round(time.perf_counter() - started, 2),
    }

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out_path = args.out or os.path.join(root, "results", "metrics.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)

    header = "%6s %10s %8s %8s %10s %8s %8s" % (
        "cap", "method", "parse", "schema", "fidelity", "tokens", "overrun",
    )
    print(header)
    print("-" * len(header))
    for cap in sorted(table, key=int):
        for method in METHODS:
            row = table[cap].get(method)
            if row is None:
                continue
            print(
                "%6s %10s %7.1f%% %7.1f%% %9.1f%% %8.1f %8.1f"
                % (
                    cap,
                    method,
                    100 * row["parse_valid"],
                    100 * row["schema_valid"],
                    100 * row["content_fidelity"],
                    row["mean_tokens"],
                    row["mean_overrun"],
                )
            )
    print()
    print("decode overhead: %.2f us per token"
          % payload["decode_overhead_us_per_token"])
    print("written to %s" % out_path)


if __name__ == "__main__":
    main()
