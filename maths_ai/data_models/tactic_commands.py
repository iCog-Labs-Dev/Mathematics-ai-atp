"""Lean command rendering shared by policy identities and execution."""

from typing import Protocol, Sequence

from maths_ai.lean_replay.lexer import LexError, tokenize


class TacticInput(Protocol):
    tactic_name: str
    arguments: Sequence[str]


def _is_lean_identifier(value: str) -> bool:
    parts = value.split(".")
    return bool(parts) and all(
        bool(core := part.rstrip("'!?")) and core.isidentifier()
        for part in parts
    )


_BRACKET_REQUIRED_TACTICS = frozenset({
    "rw", "rwa", "rewrite", "simp_rw", "simp only", "erw",
})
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
            return f"{name} [{', '.join(arguments)}]"

    command = " ".join([name, *arguments])
    # Providers may supply an already rendered command in tactic_name. Ignore
    # trivia for the arity check, but send the original binder or term text.
    shape = " ".join(command.split())
    if "--" in command or "/-" in command:
        try:
            shape = " ".join(t.text for t in tokenize(command) if t.kind != "newline")
        except LexError:
            pass  # Lean owns syntax and elaboration errors beyond argument presence.
    if shape in _REQUIRED_ARGUMENT:
        raise InvalidTacticCommand(shape, _REQUIRED_ARGUMENT[shape])
    # Structured rules above already have brackets. A pre-rendered rewrite
    # may also contain options, a location or a reverse rule inside its list.
    family = shape.partition(" ")[0]
    if family in _BRACKET_REQUIRED_TACTICS and "[" not in shape:
        raise InvalidTacticCommand(family, "missing-rule-list")
    return command


def render_tactic_command(tactic: TacticInput) -> str | None:
    """Return the execution command, or None when it cannot be rendered."""
    try:
        return checked_tactic_command(tactic)
    except InvalidTacticCommand:
        return None
