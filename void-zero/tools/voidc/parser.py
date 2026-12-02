"""VOID LANG parser: tokens -> AST (plain tuples/dataclasses).

Grammar (v0):
  program  := decl*
  decl     := 'model' STRING ';'
            | 'const' IDENT '=' expr ';'
            | 'weight' IDENT ('[' IDENT ']')* ':' type 'from' STRING ';'
            | 'experts' IDENT '[' IDENT ']' ':' 'expert_set' '<' IDENT (',' IDENT)* '>' ('@' IDENT)? 'from' STRING ';'
            | ('fn' | 'entry') IDENT '(' params? ')' '->' rtype attr* block
  params   := param (',' param)* ;  param := IDENT ':' (type | 'int')
  rtype    := type | '(' ')'
  type     := 'tensor' '<' IDENT ',' '[' dim (',' dim)* ']' (',' '@' IDENT)? '>'
  attr     := 'exact' | 'approx'
  block    := '{' stmt* '}'
  stmt     := 'let' (IDENT | '(' IDENT ',' IDENT ')') '=' expr ';'
            | IDENT '=' expr ';'
            | 'for' IDENT 'in' expr '..' expr block
            | 'return' expr ';'
            | expr ';'
  expr     := term (('+' | '-') term)* ; term := unary (('*' | '/') unary)* ; unary := '-' unary | postfix
  postfix  := primary ('[' expr ']' | '(' args ')' | '.' IDENT)*
  primary  := INT | FLOAT | IDENT | '(' expr ')' | dispatch
  dispatch := 'dispatch' IDENT '[' expr ']' '(' expr ',' expr ')' 'on' expr 'as' IDENT block
"""
from dataclasses import dataclass, field

from .lexer import CompileError, lex


@dataclass
class Type:
    dtype: str
    dims: list
    place: str = "host"
    line: int = 0


@dataclass
class Node:
    kind: str                      # num, name, bin, neg, call, index, member, dispatch
    a: object = None
    b: object = None
    c: object = None
    d: object = None
    e: object = None
    line: int = 0
    col: int = 0


@dataclass
class Fn:
    name: str
    params: list                   # [(name, Type | 'int')]
    ret: object
    attrs: list
    body: list
    entry: bool
    line: int = 0


@dataclass
class Program:
    model: str = None
    consts: list = field(default_factory=list)     # [(name, Node)]
    weights: list = field(default_factory=list)    # [(name, index_vars, Type, pattern, line)]
    experts: list = field(default_factory=list)    # [(name, index_var, suffixes, place, pattern, line)]
    fns: list = field(default_factory=list)


class Parser:
    def __init__(self, src):
        self.t, self.i = lex(src), 0

    def peek(self, k=0):
        return self.t[self.i + k]

    def err(self, msg, tok=None):
        tok = tok or self.peek()
        raise CompileError(msg, tok.line, tok.col)

    def accept(self, text):
        if self.peek().text == text and self.peek().kind in ("op", "kw"):
            self.i += 1
            return True
        return False

    def expect(self, text):
        if not self.accept(text):
            self.err(f"expected '{text}', found '{self.peek().text}'")
        return self.t[self.i - 1]

    def ident(self):
        tok = self.peek()
        if tok.kind != "ident":
            self.err(f"expected a name, found '{tok.text}'")
        self.i += 1
        return tok.text

    def string(self):
        tok = self.peek()
        if tok.kind != "string":
            self.err("expected a string")
        self.i += 1
        return tok.text[1:-1]

    # ------------------------------------------------------------------ declarations
    def program(self):
        p = Program()
        while self.peek().kind != "eof":
            tok = self.peek()
            if self.accept("model"):
                p.model = self.string()
                self.expect(";")
            elif self.accept("const"):
                name = self.ident()
                self.expect("=")
                p.consts.append((name, self.expr()))
                self.expect(";")
            elif self.accept("weight"):
                name, idx = self.ident(), []
                while self.accept("["):
                    idx.append(self.ident())
                    self.expect("]")
                self.expect(":")
                ty = self.type_()
                self.expect("from")
                p.weights.append((name, idx, ty, self.string(), tok.line))
                self.expect(";")
            elif self.accept("experts"):
                name = self.ident()
                self.expect("[")
                var = self.ident()
                self.expect("]")
                self.expect(":")
                self.expect("expert_set")
                self.expect("<")
                suff = [self.ident()]
                while self.accept(","):
                    suff.append(self.ident())
                self.expect(">")
                place = "host"
                if self.accept("@"):
                    place = self.ident()
                self.expect("from")
                p.experts.append((name, var, suff, place, self.string(), tok.line))
                self.expect(";")
            elif self.peek().text in ("fn", "entry"):
                p.fns.append(self.fn())
            else:
                self.err(f"unexpected '{tok.text}' at top level")
        return p

    def type_(self):
        line = self.peek().line
        self.expect("tensor")
        self.expect("<")
        dt = self.ident()
        self.expect(",")
        self.expect("[")
        dims = [self.dim()]
        while self.accept(","):
            dims.append(self.dim())
        self.expect("]")
        place = "host"
        if self.accept(","):
            self.expect("@")
            place = self.ident()
        self.expect(">")
        return Type(dt, dims, place, line)

    def dim(self):
        tok = self.peek()
        if tok.kind == "int":
            self.i += 1
            return int(tok.text)
        return self.ident()

    def fn(self):
        tok = self.peek()
        entry = self.peek().text == "entry"
        self.i += 1
        name = self.ident()
        self.expect("(")
        params = []
        if not self.accept(")"):
            while True:
                pn = self.ident()
                self.expect(":")
                params.append((pn, "int" if self.accept("int") else self.type_()))
                if self.accept(")"):
                    break
                self.expect(",")
        self.expect("->")
        if self.accept("("):
            self.expect(")")
            ret = None
        else:
            ret = self.type_()
        attrs = []
        while self.peek().text in ("exact", "approx"):
            attrs.append(self.peek().text)
            self.i += 1
        return Fn(name, params, ret, attrs, self.block(), entry, tok.line)

    # ------------------------------------------------------------------ statements
    def block(self):
        self.expect("{")
        out = []
        while not self.accept("}"):
            out.append(self.stmt())
        return out

    def stmt(self):
        tok = self.peek()
        if self.accept("let"):
            if self.accept("("):
                a = self.ident()
                self.expect(",")
                b = self.ident()
                self.expect(")")
                names = (a, b)
            else:
                names = (self.ident(),)
            self.expect("=")
            e = self.expr()
            self.expect(";")
            return ("let", names, e, tok.line)
        if self.accept("for"):
            var = self.ident()
            self.expect("in")
            lo = self.expr()
            self.expect("..")
            hi = self.expr()
            return ("for", var, lo, hi, self.block(), tok.line)
        if self.accept("return"):
            e = self.expr()
            self.expect(";")
            return ("return", e, tok.line)
        if tok.kind == "ident" and self.peek(1).text == "=" and self.peek(1).kind == "op":
            name = self.ident()
            self.expect("=")
            e = self.expr()
            self.expect(";")
            return ("assign", name, e, tok.line)
        e = self.expr()
        self.expect(";")
        return ("expr", e, tok.line)

    # ------------------------------------------------------------------ expressions
    def expr(self):
        left = self.term()
        while self.peek().text in ("+", "-") and self.peek().kind == "op":
            tok = self.peek()
            self.i += 1
            left = Node("bin", tok.text, left, self.term(), line=tok.line, col=tok.col)
        return left

    def term(self):
        left = self.unary()
        while self.peek().text in ("*", "/") and self.peek().kind == "op":
            tok = self.peek()
            self.i += 1
            left = Node("bin", tok.text, left, self.unary(), line=tok.line, col=tok.col)
        return left

    def unary(self):
        tok = self.peek()
        if self.accept("-"):
            return Node("neg", self.unary(), line=tok.line, col=tok.col)
        return self.postfix()

    def postfix(self):
        e = self.primary()
        while True:
            tok = self.peek()
            if self.accept("["):
                e = Node("index", e, self.expr(), line=tok.line, col=tok.col)
                self.expect("]")
            elif self.accept("("):
                args = []
                if not self.accept(")"):
                    while True:
                        args.append(self.expr())
                        if self.accept(")"):
                            break
                        self.expect(",")
                e = Node("call", e, args, line=tok.line, col=tok.col)
            elif self.peek().text == "." and self.peek(1).kind == "ident":
                self.i += 1
                e = Node("member", e, self.ident(), line=tok.line, col=tok.col)
            else:
                return e

    def primary(self):
        tok = self.peek()
        if tok.kind == "int":
            self.i += 1
            return Node("num", int(tok.text), line=tok.line, col=tok.col)
        if tok.kind == "float":
            self.i += 1
            return Node("num", float(tok.text), line=tok.line, col=tok.col)
        if tok.kind == "ident" or (tok.kind == "kw" and tok.text == "model"):
            self.i += 1
            return Node("name", tok.text, line=tok.line, col=tok.col)
        if self.accept("("):
            e = self.expr()
            self.expect(")")
            return e
        if self.accept("dispatch"):
            name = self.ident()
            self.expect("[")
            idx = self.expr()
            self.expect("]")
            self.expect("(")
            ids = self.expr()
            self.expect(",")
            w = self.expr()
            self.expect(")")
            self.expect("on")
            x = self.expr()
            self.expect("as")
            var = self.ident()
            return Node("dispatch", (name, idx), ids, w, x, (var, self.block()), line=tok.line, col=tok.col)
        self.err(f"unexpected '{tok.text}' in expression")


def parse(src):
    return Parser(src).program()
