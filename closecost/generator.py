"""A verbose content source standing in for the model.

The decoder does not care where its tokens come from, only that they arrive one
at a time and are schema legal. This module produces schema valid documents
with realistic value lengths (short keys, long free text fields, arrays that
run on) and hands them to the decoder as a token stream. Lengths are drawn from
a seeded generator, so every number in the benchmark is reproducible.
"""

from __future__ import annotations

import json
import random

from .schema import ARRAY, BOOLEAN, INTEGER, NULL, NUMBER, OBJECT, STRING

WORDS = (
    "adapter", "alert", "anomaly", "backlog", "batch", "buffer", "cache",
    "capacity", "cluster", "commit", "config", "connection", "consumer",
    "container", "context", "control", "counter", "dashboard", "deadline",
    "delay", "deploy", "device", "downstream", "driver", "endpoint", "engine",
    "error", "event", "failover", "feature", "gateway", "handler", "header",
    "health", "index", "ingest", "instance", "interval", "kernel", "latency",
    "limit", "listener", "loader", "log", "memory", "message", "metric",
    "monitor", "network", "node", "notice", "offset", "operator", "outage",
    "packet", "partition", "payload", "pipeline", "pointer", "policy", "pool",
    "port", "primary", "priority", "process", "producer", "profile", "proxy",
    "queue", "quota", "record", "region", "registry", "replica", "report",
    "request", "reset", "resource", "response", "restart", "retry", "route",
    "runtime", "sample", "scheduler", "segment", "sensor", "service", "session",
    "shard", "signal", "socket", "storage", "stream", "subscriber", "summary",
    "table", "target", "thread", "threshold", "timeout", "token", "topic",
    "trace", "traffic", "transfer", "trigger", "upstream", "usage", "value",
    "vector", "version", "volume", "warning", "window", "worker", "write",
)


class ContentSource:
    """Draws schema valid documents with long, model like field values."""

    def __init__(self, schema, seed=0, verbosity=1.0, optional_rate=0.8):
        self.schema = schema
        self.rng = random.Random(seed)
        self.verbosity = verbosity
        self.optional_rate = optional_rate

    def document(self):
        return self._value(self.schema.root)

    def text(self):
        """A compact JSON document, the form a constrained decoder emits."""
        return json.dumps(self.document(), separators=(",", ":"))

    def _value(self, index):
        node = self.schema.node(index)
        kind = node.kind
        if kind == OBJECT:
            out = {}
            for key, child, required in node.props:
                if required or self.rng.random() < self.optional_rate:
                    out[key] = self._value(child)
            return out
        if kind == ARRAY:
            span = max(node.min_items, 1)
            count = min(
                node.max_items,
                max(node.min_items, span + int(self.rng.expovariate(1 / (2 * self.verbosity)))),
            )
            return [self._value(node.item) for _ in range(count)]
        if kind == STRING:
            if node.enum:
                return self.rng.choice(node.enum)
            return self._sentence()
        if kind == INTEGER:
            return self.rng.randint(0, 100000)
        if kind == NUMBER:
            return round(self.rng.uniform(0, 1000), 3)
        if kind == BOOLEAN:
            return self.rng.random() < 0.5
        if kind == NULL:
            return None
        raise ValueError("unsupported kind: %s" % kind)

    def _sentence(self):
        count = 1 + int(self.rng.lognormvariate(1.1 * self.verbosity, 0.7))
        count = min(count, 40)
        return " ".join(self.rng.choice(WORDS) for _ in range(count))
