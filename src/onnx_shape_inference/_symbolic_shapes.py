# Copyright (c) ONNX Project Contributors
# SPDX-License-Identifier: Apache-2.0
"""Safe expression parser for symbolic dimension expressions.

This module provides a safe recursive descent parser for parsing symbolic
dimension expressions without using eval().
"""

from __future__ import annotations

from collections.abc import Callable, Mapping

import onnx_ir as ir
import sympy
from onnx_ir import _symbolic_shapes as _ir_symbolic_shapes

__all__ = [
    "parse_symbolic_expression",
    "simplify_expression",
    "dim_to_expr",
    "expr_to_dim",
    "expression_bounds",
    "ALLOWED_FUNCTIONS",
]

# Allowed functions for parsing symbolic dimension expressions
ALLOWED_FUNCTIONS: dict[str, Callable[..., sympy.Expr]] = {
    "max": sympy.Max,
    "Max": sympy.Max,
    "min": sympy.Min,
    "Min": sympy.Min,
    "floor": sympy.floor,
    "ceil": sympy.ceiling,
    "ceiling": sympy.ceiling,
    "abs": sympy.Abs,
    "Abs": sympy.Abs,
    "sign": sympy.sign,
    "sqrt": sympy.sqrt,
    "mod": sympy.Mod,
    "Mod": sympy.Mod,
}

# SymbolicDim arithmetic reparses dimension strings using onnx-ir's own parser.
# Released onnx-ir versions (including 1.1.0) lack some functions that SymPy
# itself emits: ceiling from ceil/floor, Abs from sqrt, and sign from trunc.
# Keep both safe allowlists compatible, including after model deserialization.
# onnx-ir has no public function-registration API; preserve any existing entries
# so an upstream implementation takes precedence when it adds these functions.
for _name, _function in ALLOWED_FUNCTIONS.items():
    _ir_symbolic_shapes._ALLOWED_FUNCTIONS.setdefault(_name, _function)


class _ExpressionTokenizer:
    """Tokenizer for symbolic dimension expressions.

    This is a safe tokenizer that does not use eval().
    """

    def __init__(self, text: str) -> None:
        self.text = text
        self.pos = 0
        self.length = len(text)

    def peek(self) -> str | None:
        """Peek at the current character without consuming it."""
        self._skip_whitespace()
        if self.pos >= self.length:
            return None
        return self.text[self.pos]

    def _skip_whitespace(self) -> None:
        """Skip whitespace characters."""
        while self.pos < self.length and self.text[self.pos].isspace():
            self.pos += 1

    def get_token(self) -> tuple[str, str | int] | None:
        """Get the next token.

        Returns:
            A tuple of (token_type, token_value) or None if end of input.
            Token types: 'NUMBER', 'IDENT', 'OP', 'LPAREN', 'RPAREN', 'COMMA'
        """
        self._skip_whitespace()
        if self.pos >= self.length:
            return None

        char = self.text[self.pos]

        # Number
        if char.isdigit():
            start = self.pos
            while self.pos < self.length and self.text[self.pos].isdigit():
                self.pos += 1
            return ("NUMBER", int(self.text[start : self.pos]))

        # Identifier (dots allowed for names like 'decoder_input_ids.45_dim_1')
        if char.isalpha() or char == "_":
            start = self.pos
            while self.pos < self.length and (
                self.text[self.pos].isalnum() or self.text[self.pos] in "_."
            ):
                self.pos += 1
            return ("IDENT", self.text[start : self.pos])

        # Two-character operators
        if self.pos + 1 < self.length:
            two_char = self.text[self.pos : self.pos + 2]
            if two_char in ("//", "**"):
                self.pos += 2
                return ("OP", two_char)

        # Single-character tokens
        if char in "+-*/%":
            self.pos += 1
            return ("OP", char)
        if char == "(":
            self.pos += 1
            return ("LPAREN", "(")
        if char == ")":
            self.pos += 1
            return ("RPAREN", ")")
        if char == ",":
            self.pos += 1
            return ("COMMA", ",")

        raise ValueError(
            f"Unexpected character '{char}' at position {self.pos} in expression '{self.text}'"
        )


class _ExpressionParser:
    """Safe recursive descent parser for symbolic dimension expressions.

    Supports:
        - Basic arithmetic: +, -, *, /, //, %, **
        - Functions: max()/Max(), min()/Min(), floor(), ceil()/ceiling(),
          abs()/Abs(), sign(), sqrt(), mod()/Mod()
        - Symbolic variables (identifiers)
        - Integer literals
        - Parentheses for grouping

    Grammar:
        expr       -> term (('+' | '-') term)*
        term       -> power (('*' | '/' | '//' | '%') power)*
        power      -> unary ('**' power)?
        unary      -> '-' unary | primary
        primary    -> NUMBER | IDENT | IDENT '(' args ')' | '(' expr ')'
        args       -> expr (',' expr)*
    """

    def __init__(self, text: str) -> None:
        self.tokenizer = _ExpressionTokenizer(text)
        self.text = text
        self.current_token: tuple[str, str | int] | None = None
        self._advance()

    def _advance(self) -> None:
        """Advance to the next token."""
        self.current_token = self.tokenizer.get_token()

    def _expect(self, token_type: str) -> str | int:
        """Expect a specific token type and consume it."""
        if self.current_token is None or self.current_token[0] != token_type:
            raise ValueError(
                f"Expected {token_type} but got {self.current_token} in expression '{self.text}'"
            )
        value = self.current_token[1]
        self._advance()
        return value

    def parse(self) -> sympy.Expr:
        """Parse the expression and return a SymPy expression."""
        result = self._parse_expr()
        if self.current_token is not None:
            raise ValueError(
                f"Unexpected token {self.current_token} at end of expression '{self.text}'"
            )
        return result

    def _parse_expr(self) -> sympy.Expr:
        """Parse an expression (handles + and -)."""
        left = self._parse_term()

        while (
            self.current_token is not None
            and self.current_token[0] == "OP"
            and self.current_token[1] in ("+", "-")
        ):
            op = self.current_token[1]
            self._advance()
            right = self._parse_term()
            if op == "+":
                left = left + right
            else:
                left = left - right

        return left

    def _parse_term(self) -> sympy.Expr:
        """Parse a term (handles *, /, //, %)."""
        left = self._parse_power()

        while (
            self.current_token is not None
            and self.current_token[0] == "OP"
            and self.current_token[1] in {"*", "/", "//", "%"}
        ):
            op = self.current_token[1]
            self._advance()
            right = self._parse_power()
            if op == "*":
                left = left * right
            elif op == "/":
                left = left / right
            elif op == "//":
                left = sympy.floor(left / right)
            else:  # %
                left = sympy.Mod(left, right)

        return left

    def _parse_power(self) -> sympy.Expr:
        """Parse a power expression (handles **)."""
        base = self._parse_unary()

        if (
            self.current_token is not None
            and self.current_token[0] == "OP"
            and self.current_token[1] == "**"
        ):
            self._advance()
            # Right-associative
            exponent = self._parse_power()
            return base**exponent

        return base

    def _parse_unary(self) -> sympy.Expr:
        """Parse a unary expression (handles unary -)."""
        if (
            self.current_token is not None
            and self.current_token[0] == "OP"
            and self.current_token[1] == "-"
        ):
            self._advance()
            return -self._parse_unary()

        return self._parse_primary()

    def _parse_primary(self) -> sympy.Expr:
        """Parse a primary expression (number, identifier, function call, or parenthesized expression)."""
        if self.current_token is None:
            raise ValueError(f"Unexpected end of expression '{self.text}'")

        token_type, token_value = self.current_token

        # Number
        if token_type == "NUMBER":
            self._advance()
            return sympy.Integer(token_value)

        # Identifier or function call
        if token_type == "IDENT":
            name = token_value
            assert isinstance(name, str)
            self._advance()

            # Check for function call
            if self.current_token is not None and self.current_token[0] == "LPAREN":
                return self._parse_function_call(name)

            # Simple identifier - create a symbol
            return sympy.Symbol(name, integer=True, positive=True)

        # Parenthesized expression
        if token_type == "LPAREN":
            self._advance()
            expr = self._parse_expr()
            self._expect("RPAREN")
            return expr

        raise ValueError(f"Unexpected token {self.current_token} in expression '{self.text}'")

    def _parse_function_call(self, name: str) -> sympy.Expr:
        """Parse a function call."""
        if name not in ALLOWED_FUNCTIONS:
            raise ValueError(
                f"Unknown function '{name}' in expression '{self.text}'. "
                f"Allowed functions: {', '.join(ALLOWED_FUNCTIONS.keys())}"
            )

        self._expect("LPAREN")
        args: list[sympy.Expr] = []

        # Parse arguments
        if self.current_token is not None and self.current_token[0] != "RPAREN":
            args.append(self._parse_expr())
            while self.current_token is not None and self.current_token[0] == "COMMA":
                self._advance()
                args.append(self._parse_expr())

        self._expect("RPAREN")

        func = ALLOWED_FUNCTIONS[name]
        return func(*args)


def parse_symbolic_expression(value: str) -> sympy.Expr:
    """Parse a string into a SymPy expression for symbolic dimensions.

    This parser is safe and does not use eval().

    Supports:
        - Basic arithmetic: +, -, *, /, //, %, **
        - Functions: max()/Max(), min()/Min(), floor(), ceil()/ceiling(),
          abs()/Abs(), sign(), sqrt(), mod()/Mod()
        - Symbolic variables (identifiers)
        - Integer literals
        - Parentheses for grouping

    Args:
        value: The string to parse.

    Returns:
        A SymPy expression representing the parsed string.

    Raises:
        ValueError: If the expression contains unsupported constructs.
    """
    # Check if it's a simple identifier (no operators or function calls)
    # This is the common case and avoids the overhead of parsing
    if value.isidentifier():
        return sympy.Symbol(value, integer=True, positive=True)

    parser = _ExpressionParser(value)
    return parser.parse()


def _is_integer_polynomial(expr: sympy.Expr) -> bool:
    """Return whether *expr* is a polynomial with integer coefficients.

    A bare integer constant qualifies.  Rational coefficients (e.g. ``c/2``)
    and non-polynomial constructs (``Mod``, ``Max``, ``floor`` …) do not.
    """
    expr = sympy.expand(expr)
    free = sorted(expr.free_symbols, key=lambda s: s.name)
    if not free:
        return bool(expr.is_integer)
    try:
        poly = sympy.Poly(expr, *free)
    except sympy.PolynomialError:
        return False
    return all(coeff.is_Integer for coeff in poly.coeffs())


def _cancel_exact_divisions(term: sympy.Expr) -> sympy.Expr:
    """Cancel ``floor``/``ceiling`` in *term* assuming exact divisibility.

    Replaces every ``floor(x)``/``ceiling(x)`` with ``x`` and keeps the result
    **only** when it collapses to a clean integer polynomial — i.e. when an
    outer factor cancels the divisor (``2*floor(c/2) -> c``, ``3*floor(c/3) ->
    c``).  A standalone ``floor(c/2)`` is left untouched because stripping it
    would silently drop the rounding.
    """
    if not term.has(sympy.floor, sympy.ceiling):
        return term
    exact = term.replace(sympy.floor, lambda arg: arg).replace(sympy.ceiling, lambda arg: arg)
    exact = sympy.expand(exact)
    if _is_integer_polynomial(exact):
        return exact
    return term


def simplify_expression(
    expr: sympy.Expr | str,
    *,
    assume_divisible: bool = False,
) -> sympy.Expr:
    """Canonicalize a symbolic dimension expression.

    Args:
        expr: A SymPy expression or a string parsed via
            :func:`parse_symbolic_expression`.
        assume_divisible: When ``True``, cancel ``floor``/``ceiling`` whose
            divisor is removed by an outer factor, assuming exact divisibility
            (``2*(c//2) -> c``).  This is only sound for operators that
            guarantee divisibility (e.g. ``Reshape`` inferring a ``-1``
            dimension); it must **not** be applied to operators whose rounding
            is genuine (``Resize``/``Tile``/pooling ``H//2``), which is why it
            is opt-in.

    Returns:
        The simplified SymPy expression.
    """
    if isinstance(expr, str):
        expr = parse_symbolic_expression(expr)
    expr = sympy.sympify(expr)
    if assume_divisible:
        expr = sympy.expand(expr)
        terms = sympy.Add.make_args(expr)
        expr = sympy.Add(*(_cancel_exact_divisions(term) for term in terms))
    return expr


def dim_to_expr(dim: int | ir.SymbolicDim) -> sympy.Expr | None:
    """Return the SymPy expression for a dimension, or ``None`` if unknown.

    This is the canonical bridge from an :class:`ir` dimension to SymPy used
    across the engine.  Concrete ints become :class:`sympy.Integer`; a named
    symbolic dim is parsed via :func:`parse_symbolic_expression`; an unknown
    ``ir.SymbolicDim(None)`` carries no expression and returns ``None``.

    Args:
        dim: A concrete ``int`` dimension or an :class:`ir.SymbolicDim`.

    Returns:
        The SymPy expression, or ``None`` when the dim is an unknown symbolic
        placeholder with no value.
    """
    if isinstance(dim, int):
        return sympy.Integer(dim)
    if isinstance(dim, ir.SymbolicDim) and dim.value is not None:
        return parse_symbolic_expression(dim.value)
    return None


def expr_to_dim(expr: sympy.Expr) -> int | ir.SymbolicDim:
    """Convert a SymPy expression back to a dimension.

    The inverse of :func:`dim_to_expr`.  An integral expression collapses to a
    plain ``int``; anything else becomes an :class:`ir.SymbolicDim` carrying the
    expression's canonical string form.

    Args:
        expr: A SymPy expression (or anything :func:`sympy.sympify` accepts).

    Returns:
        An ``int`` when *expr* is integral, otherwise an :class:`ir.SymbolicDim`.
    """
    expr = sympy.sympify(expr)
    if expr.is_Integer:
        return int(expr)
    return ir.SymbolicDim(str(expr))


def expression_bounds(
    expr: sympy.Expr, bounds: Mapping[str, tuple[int, int]]
) -> tuple[sympy.Expr, sympy.Expr] | None:
    """Conservatively bound arithmetic using caller-supplied symbol intervals.

    Unsupported expressions and division by an interval containing zero return
    ``None``. Bounds are inclusive and do not assume symbols are strictly positive.
    """
    if expr.is_Rational:
        return expr, expr
    if expr.is_Symbol:
        interval = bounds.get(str(expr))
        return tuple(map(sympy.Integer, interval)) if interval is not None else None
    intervals = [expression_bounds(arg, bounds) for arg in expr.args]
    if not intervals or any(interval is None for interval in intervals):
        return None
    known = [interval for interval in intervals if interval is not None]
    if expr.is_Add:
        return sum(lo for lo, _ in known), sum(hi for _, hi in known)
    if expr.is_Mul:
        lo = hi = sympy.Integer(1)
        for arg_lo, arg_hi in known:
            products = (lo * arg_lo, lo * arg_hi, hi * arg_lo, hi * arg_hi)
            lo, hi = min(products), max(products)
        return lo, hi
    if expr.is_Pow and expr.exp.is_Integer:
        lo, hi = known[0]
        exponent = int(expr.exp)
        if exponent > 64:
            return None
        if exponent < 0:
            if lo <= 0 <= hi:
                return None
            if exponent != -1:
                return None
        values = [lo**exponent, hi**exponent]
        if exponent > 0 and exponent % 2 == 0 and lo <= 0 <= hi:
            values.append(sympy.Integer(0))
        return min(values), max(values)
    if expr.func in (sympy.floor, sympy.ceiling, sympy.Min, sympy.Max):
        return (
            expr.func(*(lo for lo, _ in known)),
            expr.func(*(hi for _, hi in known)),
        )
    return None
