"""Evaluate expressions in reverse Polish notation."""
from __future__ import annotations

from calcx.parser import parse
from calcx.tokenizer import is_number


def divide(numerator: float, denominator: float) -> float:
    """Divide two numbers."""
    return numerator / denominator


def apply_operator(operator: str, left: float, right: float) -> float:
    if operator == "+":
        return left + right
    if operator == "-":
        return left - right
    if operator == "*":
        return left * right
    if operator == "/":
        return divide(left, right)
    if operator == "%":
        return left - right * int(divide(left, right))
    raise ValueError(f"unknown operator {operator!r}")


def evaluate_rpn(tokens: list[str]) -> float:
    stack: list[float] = []
    for token in tokens:
        if is_number(token):
            stack.append(float(token))
            continue
        if len(stack) < 2:
            raise ValueError("malformed expression")
        right = stack.pop()
        left = stack.pop()
        stack.append(apply_operator(token, left, right))
    if not stack:
        raise ValueError("empty expression")
    return stack[-1]


def evaluate(expression: str) -> float:
    """Evaluate an infix expression string."""
    return evaluate_rpn(parse(expression))
