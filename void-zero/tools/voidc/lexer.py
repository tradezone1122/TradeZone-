"""VOID LANG lexer."""
import re

KEYWORDS = {"model", "const", "weight", "experts", "fn", "entry", "let", "for", "in", "return", "dispatch", "on",
            "as", "from", "tensor", "expert_set", "exact", "approx", "int"}
TOKEN_RE = re.compile(r"""
    (?P<ws>[ \t\r\n]+) | (?P<comment>//[^\n]*) |
    (?P<float>\d+\.\d*(?:[eE][+-]?\d+)?|\d+[eE][+-]?\d+) | (?P<int>\d+) |
    (?P<string>"[^"\n]*") | (?P<ident>[A-Za-z_][A-Za-z0-9_]*) |
    (?P<op>->|\.\.|==|[@(){}\[\]<>,:;=+\-*/.])
""", re.VERBOSE)


class CompileError(Exception):
    def __init__(self, msg, line=0, col=0):
        super().__init__(f"{line}:{col}: {msg}" if line else msg)
        self.line, self.col = line, col


class Tok:
    __slots__ = ("kind", "text", "line", "col")

    def __init__(self, kind, text, line, col):
        self.kind, self.text, self.line, self.col = kind, text, line, col

    def __repr__(self):
        return f"{self.kind}:{self.text}@{self.line}:{self.col}"


def lex(src):
    out, pos, line, lstart = [], 0, 1, 0
    while pos < len(src):
        m = TOKEN_RE.match(src, pos)
        if not m:
            raise CompileError(f"unexpected character {src[pos]!r}", line, pos - lstart + 1)
        kind, text = m.lastgroup, m.group()
        col = pos - lstart + 1
        if kind not in ("ws", "comment"):
            if kind == "ident" and text in KEYWORDS:
                kind = "kw"
            out.append(Tok(kind, text, line, col))
        nl = text.count("\n")
        if nl:
            line += nl
            lstart = pos + text.rindex("\n") + 1
        pos = m.end()
    out.append(Tok("eof", "", line, pos - lstart + 1))
    return out
