"""Specctra S-expression reader (DSN / SES).

Clean-room tokenizer and parser supporting bare atoms, double-quoted strings,
and single-quoted atoms emitted by EasyEDA Pro / KiCad.
"""
from __future__ import annotations


class Sym(str):
    """Atom token."""


def tokenize(text: str):
    i, n = 0, len(text)
    quote_chars = {'"', "'"}
    while i < n:
        c = text[i]
        if c in " \t\r\n":
            i += 1
        elif c == "(" or c == ")":
            yield c
            i += 1
        elif c in quote_chars:
            j = text.find(c, i + 1)
            if j < 0:
                j = n
            yield Sym(text[i + 1 : j])
            i = j + 1
        else:
            j = i
            while j < n and text[j] not in " \t\r\n()":
                j += 1
            yield Sym(text[i:j])
            i = j


def parse(text: str):
    stack = [[]]
    for tok in tokenize(text):
        if tok == "(":
            stack.append([])
        elif tok == ")":
            if len(stack) == 1:
                continue
            node = stack.pop()
            stack[-1].append(node)
        else:
            stack[-1].append(tok)
    while len(stack) > 1:
        node = stack.pop()
        stack[-1].append(node)
    return stack[0][0] if stack[0] else []


def head(node):
    return node[0] if isinstance(node, list) and node and isinstance(node[0], str) else None


def children(node, name=None):
    for c in (node[1:] if isinstance(node, list) else []):
        if isinstance(c, list) and (name is None or head(c) == name):
            yield c


def child(node, name):
    for c in children(node, name):
        return c
    return None


def atoms(node):
    return [c for c in node[1:] if not isinstance(c, list)]
