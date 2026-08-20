"""Shunting-yard conversion from infix tokens to RPN."""
from __future__ import annotations

from calcx.tokenizer import OPERATORS, is_number, tokenize

PRECEDENCE = {"+": 1, "-": 1, "*": 2, "/": 2, "%": 2}


def to_rpn(tokens: list[str]) -> list[str]:
    output: list[str] = []
    stack: list[str] = []
    for token in tokens:
        if is_number(token):
            output.append(token)
        elif token in OPERATORS:
            while stack and stack[-1] in OPERATORS and PRECEDENCE[stack[-1]] >= PRECEDENCE[token]:
                output.append(stack.pop())
            stack.append(token)
        elif token == "(":
            stack.append(token)
        elif token == ")":
            while stack and stack[-1] != "(":
                output.append(stack.pop())
            if not stack:
                raise ValueError("unbalanced parentheses")
            stack.pop()
    while stack:
        op = stack.pop()
        if op == "(":
            raise ValueError("unbalanced parentheses")
        output.append(op)
    return output


def parse(expression: str) -> list[str]:
    return to_rpn(tokenize(expression))
