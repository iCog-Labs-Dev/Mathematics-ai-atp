import pytest

from maths_ai.accepted_gnn.flat_actions import (
    RenderError,
    render_flat_action,
    validate_flat_tactic_command,
)


def test_required_argument_validation_distinguishes_bare_and_valid_commands() -> None:
    validate_flat_tactic_command("intro")
    validate_flat_tactic_command("rintro ⟨x, h⟩")
    validate_flat_tactic_command("exact h")

    assert render_flat_action("intro", [], []) == "intro"

    for command in ("rintro", "exact"):
        with pytest.raises(RenderError, match="missing_required_arguments"):
            validate_flat_tactic_command(command)
        with pytest.raises(RenderError, match="missing_required_arguments"):
            render_flat_action(command, [], [])
