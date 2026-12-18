"""Trie over canonical token sequences, one remaining instance set per request."""

from functools import lru_cache


class Grammar:
    def __init__(self, tokenizer):
        self.tok = tokenizer

    @lru_cache(maxsize=2048)
    def tokens(self, label, comma):
        text = ("," if comma else "") + label
        ids = tuple(self.tok.encode(text, add_special_tokens=False))
        if not ids or self.tok.decode(ids) != text:
            raise ValueError("token roundtrip")
        return ids

    @lru_cache(maxsize=128)
    def trie(self, n, comma):
        root = {}
        for i in range(n):
            node = root
            for token in self.tokens(f"c{i+1:03}", comma):
                if None in node:
                    raise ValueError("ambiguous prefix")
                node = node.setdefault(token, {})
            if node:
                raise ValueError("label collision")
            node[None] = i
        return root


class State:
    def __init__(self, grammar, n):
        self.g = grammar
        self.n = n
        self.node = grammar.trie(n, False)
        self.used = set()

    def possible(self, node):
        if None in node:
            return node[None] not in self.used
        return any(self.possible(v) for v in node.values())

    def allowed(self):
        return [k for k, v in self.node.items() if self.possible(v)]

    def step(self, t):
        if t not in self.node:
            raise ValueError("illegal token")
        self.node = self.node[t]
        if None in self.node:
            i = self.node[None]
            if i in self.used:
                raise ValueError("duplicate")
            self.used.add(i)
            if len(self.used) == min(10, self.n):
                return True
            self.node = self.g.trie(self.n, True)
        return False
