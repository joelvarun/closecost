"""Incremental character level parser for schema constrained JSON.

The parser state is an immutable tuple of frames, so it is hashable and can be
used as a memoisation key. ``step`` consumes one character and returns the next
state or ``None`` if the character is not legal at that point. The same machine
drives three things: legality checking of a candidate token, the closing cost
computation in ``closure.py``, and the guarantee check in ``decoder.py``.

Frame tags
    val   expecting the first character of a value
    str   inside a plain string
    estr  inside a string with an enum, tracking the surviving options
    num   inside a number
    lit   inside true, false or null
    objw  inside an object, expecting a key or the closing brace
    objk  inside an object key, tracking the surviving property indices
    objs  inside an object, expecting the colon
    objv  parent marker while an object member value is on the stack
    objc  inside an object, expecting a comma or the closing brace
    arrw  inside an array, expecting an item or the closing bracket
    arrv  parent marker while an array item is on the stack
    arrc  inside an array, expecting a comma or the closing bracket
"""

from __future__ import annotations

from .schema import ARRAY, BOOLEAN, INTEGER, NULL, NUMBER, OBJECT, STRING

DIGITS = "0123456789"
TERMINATORS = ",}]"
ESCAPES = '"\\/bfnrt'
NUM_TERMINAL = ("zero", "int", "frac")


class Grammar:
    """Character level acceptor for the documents a schema allows."""

    def __init__(self, schema):
        self.schema = schema

    # -- construction ----------------------------------------------------

    def initial(self):
        return (("val", self.schema.root),)

    def is_accepting(self, state):
        if state == ():
            return True
        # A bare number at the top level is complete once it has a digit.
        return (
            len(state) == 1
            and state[0][0] == "num"
            and state[0][2] in NUM_TERMINAL
        )

    # -- helpers ---------------------------------------------------------

    def key_candidates(self, node, start):
        """Property indices whose key may legally start at position ``start``."""
        out = []
        for index in range(start, len(node.props)):
            out.append(index)
            if node.props[index][2]:  # a required property cannot be skipped
                break
        return out

    def _ascend(self, stack):
        """Pop a completed value and advance the parent frame."""
        stack = stack[:-1]
        if not stack:
            return stack
        parent = stack[-1]
        if parent[0] == "objv":
            return stack[:-1] + (("objc", parent[1], parent[2]),)
        if parent[0] == "arrv":
            return stack[:-1] + (("arrc", parent[1], parent[2] + 1),)
        return None

    # -- transition ------------------------------------------------------

    def step(self, state, ch):
        stack = state
        while True:
            if not stack:
                return None  # the document is finished, nothing may follow
            top = stack[-1]
            tag = top[0]
            head = stack[:-1]

            if tag == "val":
                node = self.schema.node(top[1])
                kind = node.kind
                if kind == OBJECT and ch == "{":
                    return head + (("objw", top[1], 0, 0),)
                if kind == ARRAY and ch == "[":
                    return head + (("arrw", top[1], 0, 0),)
                if kind == STRING and ch == '"':
                    if node.enum is None:
                        return head + (("str", top[1], 0),)
                    cands = frozenset((i, 0) for i in range(len(node.enum)))
                    return head + (("estr", top[1], cands),)
                if kind in (INTEGER, NUMBER):
                    if ch == "-":
                        return head + (("num", top[1], "need"),)
                    if ch == "0":
                        return head + (("num", top[1], "zero"),)
                    if ch in DIGITS:
                        return head + (("num", top[1], "int"),)
                    return None
                if kind == BOOLEAN and ch in "tf":
                    text = "true" if ch == "t" else "false"
                    return head + (("lit", text, 1),)
                if kind == NULL and ch == "n":
                    return head + (("lit", "null", 1),)
                return None

            if tag == "str":
                if top[2] == 1:
                    if ch in ESCAPES:
                        return head + (("str", top[1], 0),)
                    return None
                if ch == '"':
                    return self._ascend(stack)
                if ch == "\\":
                    return head + (("str", top[1], 1),)
                if ord(ch) < 0x20:
                    return None
                return stack

            if tag == "estr":
                options = self.schema.node(top[1]).enum
                if ch == '"':
                    if any(m == len(options[i]) for i, m in top[2]):
                        return self._ascend(stack)
                    return None
                nxt = frozenset(
                    (i, m + 1)
                    for i, m in top[2]
                    if m < len(options[i]) and options[i][m] == ch
                )
                if not nxt:
                    return None
                return head + (("estr", top[1], nxt),)

            if tag == "num":
                phase = top[2]
                is_float = self.schema.node(top[1]).kind == NUMBER
                if phase == "need":
                    if ch == "0":
                        return head + (("num", top[1], "zero"),)
                    if ch in DIGITS:
                        return head + (("num", top[1], "int"),)
                    return None
                if phase == "fneed":
                    if ch in DIGITS:
                        return head + (("num", top[1], "frac"),)
                    return None
                if phase == "int" and ch in DIGITS:
                    return stack
                if phase == "frac" and ch in DIGITS:
                    return stack
                if phase in ("zero", "int") and ch == "." and is_float:
                    return head + (("num", top[1], "fneed"),)
                if phase in NUM_TERMINAL and ch in TERMINATORS:
                    stack = self._ascend(stack)
                    if stack is None:
                        return None
                    continue  # the terminator belongs to the parent frame
                return None

            if tag == "lit":
                text, pos = top[1], top[2]
                if pos < len(text) and text[pos] == ch:
                    if pos + 1 == len(text):
                        return self._ascend(stack)
                    return head + (("lit", text, pos + 1),)
                return None

            if tag == "objw":
                node = self.schema.node(top[1])
                if ch == '"':
                    cands = frozenset(
                        (i, 0) for i in self.key_candidates(node, top[2])
                    )
                    if not cands:
                        return None
                    return head + (("objk", top[1], cands),)
                if ch == "}" and top[3] == 0 and not node.required_from(top[2]):
                    return self._ascend(stack)
                return None

            if tag == "objk":
                props = self.schema.node(top[1]).props
                if ch == '"':
                    exact = [i for i, m in top[2] if m == len(props[i][0])]
                    if len(exact) != 1:
                        return None
                    return head + (("objs", top[1], exact[0]),)
                nxt = frozenset(
                    (i, m + 1)
                    for i, m in top[2]
                    if m < len(props[i][0]) and props[i][0][m] == ch
                )
                if not nxt:
                    return None
                return head + (("objk", top[1], nxt),)

            if tag == "objs":
                if ch == ":":
                    child = self.schema.node(top[1]).props[top[2]][1]
                    return head + (("objv", top[1], top[2]), ("val", child))
                return None

            if tag == "objc":
                node = self.schema.node(top[1])
                if ch == ",":
                    if top[2] + 1 >= len(node.props):
                        return None
                    return head + (("objw", top[1], top[2] + 1, 1),)
                if ch == "}" and not node.required_from(top[2] + 1):
                    return self._ascend(stack)
                return None

            if tag == "arrw":
                node = self.schema.node(top[1])
                if ch == "]" and top[3] == 0 and top[2] >= node.min_items:
                    return self._ascend(stack)
                if top[2] >= node.max_items:
                    return None
                stack = head + (("arrv", top[1], top[2]), ("val", node.item))
                continue  # dispatch the character at the item value

            if tag == "arrc":
                node = self.schema.node(top[1])
                if ch == "," and top[2] < node.max_items:
                    return head + (("arrw", top[1], top[2], 1),)
                if ch == "]" and top[2] >= node.min_items:
                    return self._ascend(stack)
                return None

            return None

    def feed(self, state, text):
        """Consume a whole string, returning ``None`` on the first illegal char."""
        for ch in text:
            state = self.step(state, ch)
            if state is None:
                return None
        return state
