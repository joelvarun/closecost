"""JSON Schema subset: compilation to a flat node table, plus a validator.

The supported subset is deliberately small and covers what structured-output
endpoints actually emit: objects with a fixed property order and required or
optional members, arrays with item bounds, strings with an optional enum,
integers, numbers, booleans and null. Objects are closed (no additional
properties) and property order follows the schema, which is the same
convention grammar-constrained decoders use.
"""

from __future__ import annotations

OBJECT = "object"
ARRAY = "array"
STRING = "string"
INTEGER = "integer"
NUMBER = "number"
BOOLEAN = "boolean"
NULL = "null"


class Node:
    """One compiled schema node. Children are referenced by table index."""

    __slots__ = ("kind", "props", "item", "min_items", "max_items", "enum")

    def __init__(self, kind):
        self.kind = kind
        self.props = ()      # object: tuple of (key, node_index, required)
        self.item = -1       # array: node index of the item schema
        self.min_items = 0
        self.max_items = 64
        self.enum = None     # string: tuple of allowed literals

    def required_from(self, start):
        """Indices of required properties at or after position ``start``."""
        return [i for i in range(start, len(self.props)) if self.props[i][2]]


class Schema:
    """A compiled schema: a flat table of nodes with node 0 as the root."""

    def __init__(self, raw, name="schema"):
        self.name = name
        self.raw = raw
        self.nodes = []
        self.root = self._compile(raw)

    def _add(self, node):
        self.nodes.append(node)
        return len(self.nodes) - 1

    def _compile(self, raw):
        kind = raw["type"]
        node = Node(kind)
        index = self._add(node)
        if kind == OBJECT:
            required = set(raw.get("required", ()))
            props = []
            for key, sub in raw["properties"].items():
                props.append((key, self._compile(sub), key in required))
            node.props = tuple(props)
        elif kind == ARRAY:
            node.item = self._compile(raw["items"])
            node.min_items = raw.get("minItems", 0)
            node.max_items = raw.get("maxItems", 64)
        elif kind == STRING:
            if "enum" in raw:
                node.enum = tuple(raw["enum"])
        elif kind not in (INTEGER, NUMBER, BOOLEAN, NULL):
            raise ValueError("unsupported schema type: %s" % kind)
        return index

    def node(self, index):
        return self.nodes[index]

    def alphabet(self):
        """Every character that can appear in a forced completion.

        Used to prune the tokenizer vocabulary down to the tokens that can
        ever take part in a closing sequence.
        """
        chars = set('{}[]",:0123456789-.truefalsn')
        for node in self.nodes:
            for key, _, _ in node.props:
                chars.update(key)
            if node.enum:
                for option in node.enum:
                    chars.update(option)
        return chars

    def validate(self, value, index=None):
        """Full validation of a decoded value against the compiled schema."""
        if index is None:
            index = self.root
        node = self.nodes[index]
        kind = node.kind
        if kind == OBJECT:
            if not isinstance(value, dict):
                return False
            allowed = {key: (child, req) for key, child, req in node.props}
            for key in value:
                if key not in allowed:
                    return False
            for key, (child, req) in allowed.items():
                if key not in value:
                    if req:
                        return False
                    continue
                if not self.validate(value[key], child):
                    return False
            return True
        if kind == ARRAY:
            if not isinstance(value, list):
                return False
            if not node.min_items <= len(value) <= node.max_items:
                return False
            return all(self.validate(item, node.item) for item in value)
        if kind == STRING:
            if not isinstance(value, str):
                return False
            return node.enum is None or value in node.enum
        if kind == INTEGER:
            return isinstance(value, int) and not isinstance(value, bool)
        if kind == NUMBER:
            return isinstance(value, (int, float)) and not isinstance(value, bool)
        if kind == BOOLEAN:
            return isinstance(value, bool)
        if kind == NULL:
            return value is None
        return False

    def leaves(self, value, index=None, path="$"):
        """Flatten a value into (path, leaf) pairs for content comparison."""
        if index is None:
            index = self.root
        node = self.nodes[index]
        out = []
        if node.kind == OBJECT and isinstance(value, dict):
            for key, child, _ in node.props:
                if key in value:
                    out.extend(self.leaves(value[key], child, path + "." + key))
        elif node.kind == ARRAY and isinstance(value, list):
            for position, item in enumerate(value):
                out.extend(self.leaves(item, node.item, "%s[%d]" % (path, position)))
        else:
            out.append((path, value))
        return out
