"""Repair templates mined from the historical-fix corpus.

Every row in `historical_fixes` carries a `template` label describing the SHAPE
of the change that resolved it ("this bug was fixed by adding a guard for the
empty-input case"). Templates are what makes retrieval actionable: the retrieved
fix is not copied verbatim, it is generalised and re-applied to the new file.

They serve two purposes:
  1. They are the arms of the contextual bandit (Layer 5) and the scope keys of
     the Beta priors — "how often does a null-guard suggestion get accepted?"
  2. They let the offline provider synthesise a real, applicable patch when no
     LLM is configured, so the demo never depends on a network connection.
"""
from __future__ import annotations

import ast
import difflib
from dataclasses import dataclass


@dataclass(frozen=True)
class RepairTemplate:
    key: str
    label: str
    condition: str          # {arg} is substituted with the target function's parameter
    action: str
    rationale: str
    triggers: tuple[str, ...]   # exception types / phrases that suggest this template
    arg_index: int = 0          # which parameter the guard is about (-1 = last)


TEMPLATES: dict[str, RepairTemplate] = {
    "empty_input_guard": RepairTemplate(
        key="empty_input_guard",
        label="Guard against empty input",
        condition="if not {arg}:",
        action="return 0.0",
        rationale=(
            "The function divides by or indexes into its input without first checking "
            "that the input is non-empty. Returning the neutral value for the empty "
            "case removes the crash without changing behaviour for valid input."
        ),
        triggers=("ZeroDivisionError", "IndexError", "empty", "no elements", "StatisticsError"),
    ),
    "zero_division_guard": RepairTemplate(
        key="zero_division_guard",
        label="Guard against division by zero",
        condition="if {arg} == 0:",
        action="return 0.0",
        rationale=(
            "The divisor is used without validation. A zero divisor raises "
            "ZeroDivisionError and aborts the whole evaluation; returning the defined "
            "identity keeps the calculation total."
        ),
        triggers=("ZeroDivisionError", "division by zero", "divide"),
        arg_index=-1,           # the divisor is the last parameter, not the first
    ),
    "none_guard": RepairTemplate(
        key="none_guard",
        label="Guard against a null argument",
        condition="if {arg} is None:",
        action='return ""',
        rationale=(
            "The argument is dereferenced without a null check, so a None value "
            "propagates into a TypeError far from where it originated. An explicit "
            "guard fails safe and keeps the error local."
        ),
        triggers=("TypeError", "NoneType", "None", "null"),
    ),
    "missing_key_guard": RepairTemplate(
        key="missing_key_guard",
        label="Guard against a missing key",
        condition="if {arg} not in self._store:",
        action="return default",
        rationale=(
            "The lookup assumes the key is present. A cache miss is a normal "
            "condition, not an exceptional one, so it should return the caller's "
            "default rather than raising KeyError."
        ),
        triggers=("KeyError", "missing", "cache", "not found"),
    ),
    "bounds_guard": RepairTemplate(
        key="bounds_guard",
        label="Guard against an out-of-range index",
        condition="if {arg} < 0 or {arg} >= len(items):",
        action="return None",
        rationale=(
            "The index is used without a range check. Validating it up front turns "
            "an IndexError crash into a defined None result."
        ),
        triggers=("IndexError", "out of range", "index"),
        arg_index=-1,           # the index is the last parameter
    ),
}


def pick_template(exception: str | None, text: str) -> RepairTemplate:
    """Choose a template from the exception type and the report wording."""
    blob = f"{exception or ''} {text}".lower()
    best, best_score = TEMPLATES["none_guard"], 0
    for tpl in TEMPLATES.values():
        score = sum(2 if t.lower() in (exception or "").lower() else 0 for t in tpl.triggers)
        score += sum(1 for t in tpl.triggers if t.lower() in blob)
        if score > best_score:
            best, best_score = tpl, score
    return best


# ------------------------------------------------------------------ synthesis
def find_function(source: str, name: str) -> tuple[int, int, list[str]] | None:
    """Return (body_start_lineno_1based, indent, arg_names) for `name`."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            if not node.body:
                return None
            first = node.body[0]
            # Skip over a docstring so the guard lands after it.
            if (
                isinstance(first, ast.Expr)
                and isinstance(first.value, ast.Constant)
                and isinstance(first.value.value, str)
                and len(node.body) > 1
            ):
                first = node.body[1]
            args = [a.arg for a in node.args.args if a.arg != "self"]
            return first.lineno, first.col_offset, args
    return None


def apply_template(source: str, function_name: str, tpl: RepairTemplate) -> tuple[str, str] | None:
    """Insert the guard at the top of `function_name`. Returns (new_source, arg)."""
    found = find_function(source, function_name)
    if not found:
        return None
    lineno, indent, args = found
    if not args:
        arg = "value"
    else:
        idx = tpl.arg_index if -len(args) <= tpl.arg_index < len(args) else 0
        arg = args[idx]
    pad = " " * indent
    condition = tpl.condition.format(arg=arg)
    guard = [f"{pad}{condition}", f"{pad}    {tpl.action}"]

    lines = source.splitlines()
    # Only look at the target function's own opening lines. An identical guard
    # elsewhere in the file belongs to a different function and is irrelevant.
    already = any(
        condition.strip() == line.strip() for line in lines[lineno - 1 : lineno + 1]
    )
    if already:
        return None  # already guarded — do not emit a no-op patch
    new_lines = lines[: lineno - 1] + guard + lines[lineno - 1 :]
    return "\n".join(new_lines) + ("\n" if source.endswith("\n") else ""), arg


def make_diff(path: str, before: str, after: str) -> str:
    return "".join(
        difflib.unified_diff(
            before.splitlines(keepends=True),
            after.splitlines(keepends=True),
            fromfile=f"a/{path}",
            tofile=f"b/{path}",
            n=3,
        )
    )
