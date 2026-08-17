"""Closing cost: how many tokens it takes to land the document safely.

For any parser state this module builds the canonical completion, the shortest
character string that turns the partial document into one the schema accepts.
It closes the value currently being written, emits every still missing required
property with a placeholder value, and pops the open containers. The cost of
that string is then the exact minimum number of tokens that spell it, computed
by the shortest path DP in ``tokenizer.py`` and cached per parser state.

The decoder uses the cost as a reservation: a token is only accepted if the
budget still covers the closing cost of the state that token leads to.
"""

from __future__ import annotations

from .schema import ARRAY, BOOLEAN, INTEGER, NULL, NUMBER, OBJECT, STRING

INFINITE = float("inf")


class ClosureCost:
    """Canonical completions and their token cost for a schema."""

    def __init__(self, grammar, tokenizer):
        self.grammar = grammar
        self.schema = grammar.schema
        self.tokenizer = tokenizer
        self._text_cache = {}
        self._cost_cache = {}
        self._min_value = {}

    # -- placeholder values ----------------------------------------------

    def min_value(self, index):
        """Shortest schema valid literal for a node, used as a placeholder."""
        if index in self._min_value:
            return self._min_value[index]
        node = self.schema.node(index)
        kind = node.kind
        if kind == STRING:
            if node.enum:
                text = '"%s"' % min(node.enum, key=len)
            else:
                text = '""'
        elif kind in (INTEGER, NUMBER):
            text = "0"
        elif kind == BOOLEAN:
            text = "false"
        elif kind == NULL:
            text = "null"
        elif kind == OBJECT:
            members = [
                '"%s":%s' % (key, self.min_value(child))
                for key, child, required in node.props
                if required
            ]
            text = "{%s}" % ",".join(members)
        elif kind == ARRAY:
            items = [self.min_value(node.item)] * node.min_items
            text = "[%s]" % ",".join(items)
        else:
            raise ValueError("unsupported kind: %s" % kind)
        self._min_value[index] = text
        return text

    # -- container tails --------------------------------------------------

    def _object_tail(self, index, after):
        """Members still owed by an object whose last written member is ``after``."""
        node = self.schema.node(index)
        parts = [
            ',"%s":%s' % (node.props[j][0], self.min_value(node.props[j][1]))
            for j in node.required_from(after + 1)
        ]
        return "".join(parts) + "}"

    def _array_tail(self, index, count):
        node = self.schema.node(index)
        missing = max(0, node.min_items - count)
        return "," .join([""] + [self.min_value(node.item)] * missing) + "]"

    # -- completions ------------------------------------------------------

    def closing_text(self, state):
        """Canonical completion of ``state``, or ``None`` if none exists."""
        if state in self._text_cache:
            return self._text_cache[state]
        text = self._closing_text(state)
        self._text_cache[state] = text
        return text

    def _closing_text(self, state):
        if self.grammar.is_accepting(state):
            return ""
        parts = []
        top = state[-1]
        head = self._close_top(top)
        if head is None:
            return None
        parts.append(head)
        for frame in reversed(state[:-1]):
            if frame[0] == "objv":
                parts.append(self._object_tail(frame[1], frame[2]))
            elif frame[0] == "arrv":
                parts.append(self._array_tail(frame[1], frame[2] + 1))
            else:
                return None
        return "".join(parts)

    def _close_top(self, frame):
        tag = frame[0]
        if tag == "val":
            return self.min_value(frame[1])
        if tag == "str":
            return ('n"' if frame[2] == 1 else '"')
        if tag == "estr":
            options = self.schema.node(frame[1]).enum
            best = min(frame[2], key=lambda pair: len(options[pair[0]]) - pair[1])
            return options[best[0]][best[1]:] + '"'
        if tag == "num":
            return "0" if frame[2] in ("need", "fneed") else ""
        if tag == "lit":
            return frame[1][frame[2]:]
        if tag == "objw":
            return self._close_objw(frame)
        if tag == "objk":
            node = self.schema.node(frame[1])
            best = min(
                frame[2], key=lambda pair: len(node.props[pair[0]][0]) - pair[1]
            )
            index, matched = best
            key, child, _ = node.props[index]
            return (
                key[matched:]
                + '":'
                + self.min_value(child)
                + self._object_tail(frame[1], index)
            )
        if tag == "objs":
            child = self.schema.node(frame[1]).props[frame[2]][1]
            return (
                ":"
                + self.min_value(child)
                + self._object_tail(frame[1], frame[2])
            )
        if tag == "objc":
            return self._object_tail(frame[1], frame[2])
        if tag == "arrw":
            node = self.schema.node(frame[1])
            if frame[3] == 0 and frame[2] >= node.min_items:
                return "]"
            if frame[2] >= node.max_items:
                return None
            return self.min_value(node.item) + self._array_tail(
                frame[1], frame[2] + 1
            )
        if tag == "arrc":
            return self._array_tail(frame[1], frame[2])
        return None

    def _close_objw(self, frame):
        """Right after an opening brace or a comma, expecting a key."""
        index, start, after_comma = frame[1], frame[2], frame[3]
        node = self.schema.node(index)
        required = node.required_from(start)
        if not required:
            if after_comma == 0:
                return "}"
            if start >= len(node.props):
                return None  # a dangling comma with no property left to write
            required = [start]
        members = [
            '"%s":%s' % (node.props[j][0], self.min_value(node.props[j][1]))
            for j in required
        ]
        return ",".join(members) + self._object_tail(index, required[-1])

    # -- cost -------------------------------------------------------------

    def cost(self, state):
        """Minimum number of tokens needed to close ``state``."""
        cached = self._cost_cache.get(state)
        if cached is not None:
            return cached
        text = self.closing_text(state)
        if text is None:
            value = INFINITE
        elif text == "":
            value = 0
        else:
            value = self.tokenizer.shortest(text)[0]
        self._cost_cache[state] = value
        return value

    def closing_tokens(self, state):
        """The token ids the decoder emits when it lands the document."""
        text = self.closing_text(state)
        if text is None:
            return None
        if text == "":
            return []
        return self.tokenizer.shortest(text)[1]
