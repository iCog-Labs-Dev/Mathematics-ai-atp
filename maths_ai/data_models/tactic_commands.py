"""Lean command rendering shared by policy identities and execution."""

import re
from typing import Protocol, Sequence

from maths_ai.lean_replay.lexer import LexError, Token, check_balanced, tokenize


class TacticInput(Protocol):
    tactic_name: str
    arguments: Sequence[str]


def _is_lean_identifier(value: str) -> bool:
    # A whole escaped name component may contain dots, spaces and punctuation.
    # Substitute only for this check, keeping the original text for dispatch.
    parts = re.sub(r"(^|\.)«[^»]*»(?=\.|$)", r"\1_", value).split(".")
    return bool(parts) and all(
        bool(core := part.rstrip("'!?")) and core.isidentifier()
        for part in parts
    )


_REWRITE_TACTICS = frozenset({"rw", "rwa", "rewrite", "simp_rw", "erw"})
_BRACKET_REQUIRED_TACTICS = _REWRITE_TACTICS | {"simp only"}
_BRACKET_OPTIONAL_TACTICS = frozenset({
    "simp", "simpa", "field_simp", "norm_num", "linarith", "nlinarith", "aesop",
})


_REQUIRED_ARGUMENT = {name: "missing-rule" for name in _BRACKET_REQUIRED_TACTICS}
_REQUIRED_ARGUMENT.update({"rintro": "missing-pattern", "exact": "missing-term"})


class InvalidTacticCommand(ValueError):
    def __init__(self, tactic: str, reason: str):
        super().__init__(f"{tactic}: {reason}")
        self.tactic = tactic
        self.reason = reason


def _has_rewrite_rule_list(arguments: list[Token]) -> bool:
    """Lean accepts parenthesized configuration before the bracketed rules."""
    depth = 0
    for token in arguments:
        if depth == 0 and token.text != "(":
            return token.text == "["
        if token.kind == "open":
            depth += 1
        elif token.kind == "close":
            depth -= 1
    return False


def checked_tactic_command(tactic: TacticInput) -> str:
    """Render once, checking mandatory arguments on the resulting Lean text."""
    name = tactic.tactic_name.strip()
    if not name:
        raise InvalidTacticCommand("", "missing-tactic")
    arguments = [arg.strip().rstrip(":").strip() for arg in tactic.arguments]
    arguments = [arg for arg in arguments if arg]
    if name in _BRACKET_REQUIRED_TACTICS or name in _BRACKET_OPTIONAL_TACTICS:
        # Every selected argument is part of the action: one that is not a rule
        # name rejects the whole action rather than leaving a different one.
        if any(not _is_lean_identifier(arg) for arg in arguments):
            raise InvalidTacticCommand(name, "invalid-rule-reference")
        if arguments:
            arguments = [f"[{', '.join(arguments)}]"]

    command = " ".join([name, *arguments])
    try:
        tokens = [token for token in tokenize(command) if token.kind != "newline"]
    except LexError as exc:
        head = re.match(r"[\w'.!?]+", command)
        if head and head[0] in _REQUIRED_ARGUMENT:
            raise InvalidTacticCommand(head[0], "incomplete-argument") from exc
        return command
    if not tokens:
        raise InvalidTacticCommand("", "missing-tactic")
    family = tokens[0].text
    operands = tokens[1:]
    if family == "simp" and operands and operands[0].text == "only":
        family, operands = "simp only", operands[1:]
    if family not in _REQUIRED_ARGUMENT:
        return command
    if not operands:
        raise InvalidTacticCommand(family, _REQUIRED_ARGUMENT[family])
    try:
        check_balanced(operands)
    except LexError as exc:
        raise InvalidTacticCommand(family, "unbalanced-delimiters") from exc
    if family in _REWRITE_TACTICS and not _has_rewrite_rule_list(operands):
        raise InvalidTacticCommand(family, "missing-rule-list")
    return command


def render_tactic_command(tactic: TacticInput) -> str | None:
    """Return the execution command, or None when it cannot be rendered."""
    try:
        return checked_tactic_command(tactic)
    except InvalidTacticCommand:
        return None
