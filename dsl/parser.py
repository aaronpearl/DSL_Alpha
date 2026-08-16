"""Parser for the canonical expression form.

Exists so expressions survive a round trip through storage: the alpha library keeps
the canonical string, and this turns it back into a tree. Arity comes from the
registry, so the split between children and window params is unambiguous.
"""

from __future__ import annotations

import re

from .expr import Const, Expr, Feature, Op, TypeError_
from .registry import FEATURES, OPERATORS

_TOKEN = re.compile(
    r"""\s*(?:
        (?P<number>-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)
      | (?P<name>[A-Za-z_][A-Za-z0-9_]*)
      | (?P<punct>[(),])
    )""",
    re.VERBOSE,
)


class ParseError(Exception):
    """The text is not a well-formed expression."""


def _tokenize(text: str) -> list[tuple[str, str]]:
    tokens: list[tuple[str, str]] = []
    pos = 0
    while pos < len(text):
        if text[pos].isspace():
            pos += 1
            continue
        m = _TOKEN.match(text, pos)
        if not m:
            raise ParseError(f"unexpected character {text[pos]!r} at position {pos}")
        kind = m.lastgroup
        if kind is None:  # defensive: every branch in _TOKEN is named
            raise ParseError(f"unclassified token at position {pos}")
        tokens.append((kind, m.group(kind)))
        pos = m.end()
    return tokens


def parse(text: str) -> Expr:
    """Parse canonical text into a type-checked expression tree."""
    tokens = _tokenize(text)
    if not tokens:
        raise ParseError("empty expression")
    expr, pos = _parse_expr(tokens, 0)
    if pos != len(tokens):
        raise ParseError(f"trailing input after position {pos}: {tokens[pos:]!r}")
    return expr


def _expect(tokens: list[tuple[str, str]], pos: int, value: str) -> int:
    if pos >= len(tokens) or tokens[pos][1] != value:
        got = tokens[pos][1] if pos < len(tokens) else "end of input"
        raise ParseError(f"expected {value!r}, got {got!r}")
    return pos + 1


def _parse_expr(tokens: list[tuple[str, str]], pos: int) -> tuple[Expr, int]:
    if pos >= len(tokens):
        raise ParseError("unexpected end of input")
    kind, value = tokens[pos]

    if kind == "number":
        return Const(float(value)), pos + 1

    if kind != "name":
        raise ParseError(f"expected a value, got {value!r}")

    # A bare name is a feature; a name followed by '(' is an operator application.
    if pos + 1 >= len(tokens) or tokens[pos + 1][1] != "(":
        if value not in FEATURES:
            raise ParseError(f"unknown feature {value!r}")
        return Feature(value), pos + 1

    sig = OPERATORS.get(value)
    if sig is None:
        raise ParseError(f"unknown operator {value!r}")

    pos = _expect(tokens, pos + 1, "(")
    args: list[Expr | int] = []
    while True:
        # Window params are bare integers in trailing positions.
        if len(args) >= sig.arity and tokens[pos][0] == "number":
            args.append(int(tokens[pos][1]))
            pos += 1
        else:
            child, pos = _parse_expr(tokens, pos)
            args.append(child)
        if pos < len(tokens) and tokens[pos][1] == ",":
            pos += 1
            continue
        break
    pos = _expect(tokens, pos, ")")

    children = tuple(a for a in args[: sig.arity])
    params = tuple(a for a in args[sig.arity :])
    if any(not isinstance(p, int) for p in params):
        raise ParseError(f"{value}: window params must be integer literals")
    try:
        return Op(value, children, params), pos  # type: ignore[arg-type]
    except TypeError_ as e:
        raise ParseError(str(e)) from e
