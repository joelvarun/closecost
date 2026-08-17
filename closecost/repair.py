"""Post hoc repair of a truncated JSON document.

This is the baseline that production systems reach for today: take whatever the
model produced before it hit the token cap, drop the half written tail and
close the containers. It is schema blind, so it can restore syntax but it
cannot know that a required property never got written.
"""

from __future__ import annotations

import re

NUMBER_RE = re.compile(r"^-?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][+-]?[0-9]+)?$")
WORDS = ("true", "false", "null")
NUMBER_CHARS = set("0123456789+-.eE")
WORD_CHARS = set("abcdefghijklmnopqrstuvwxyz")


def repair(text):
    """Return a syntactically valid JSON document derived from ``text``."""
    frames = []          # [kind, safe index, expect]
    root_end = -1
    in_string = False
    escaped = False
    run_start = -1       # start index of a bare number or literal
    run_kind = None

    def complete(position):
        nonlocal root_end
        if frames:
            frames[-1][1] = position
            frames[-1][2] = "comma"
        else:
            root_end = position

    index = 0
    length = len(text)
    while index < length:
        ch = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
                if frames and frames[-1][0] == "{" and frames[-1][2] == "key":
                    frames[-1][2] = "colon"
                else:
                    complete(index + 1)
            index += 1
            continue

        if run_kind is not None:
            allowed = NUMBER_CHARS if run_kind == "number" else WORD_CHARS
            if ch in allowed:
                index += 1
                continue
            _end_run(text, run_start, index, run_kind, complete)
            run_kind = None

        if ch in " \t\r\n":
            index += 1
            continue
        if ch == '"':
            in_string = True
        elif ch in "{[":
            frames.append([ch, index + 1, "key" if ch == "{" else "value"])
        elif ch in "}]":
            if frames:
                frames.pop()
            complete(index + 1)
        elif ch == ":":
            if frames:
                frames[-1][2] = "value"
        elif ch == ",":
            if frames:
                frames[-1][2] = "key" if frames[-1][0] == "{" else "value"
        elif ch in "-0123456789":
            run_kind = "number"
            run_start = index
        elif ch in WORD_CHARS:
            run_kind = "word"
            run_start = index
        index += 1

    if run_kind is not None:
        _end_run(text, run_start, length, run_kind, complete)

    if not frames and root_end == length:
        return text
    if not frames:
        return text[:root_end] if root_end > 0 else "{}"

    cut = frames[-1][1]
    closers = "".join("}" if frame[0] == "{" else "]" for frame in reversed(frames))
    return text[:cut] + closers


def _end_run(text, start, end, kind, complete):
    """A bare number or literal ended: keep it only if it is well formed."""
    piece = text[start:end]
    if kind == "number":
        if NUMBER_RE.match(piece):
            complete(end)
    elif piece in WORDS:
        complete(end)
