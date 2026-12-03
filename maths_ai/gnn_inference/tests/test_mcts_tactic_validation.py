"""Argument checks in PUCT, with the same acceptance checks on a real Lean session."""
import asyncio

import pytest

from maths_ai.formal.backends import mcts_outcome
from maths_ai.gnn_inference.atp_lean_gnn.search_harvest import compute_backups
from maths_ai.gnn_inference.tests.snapshot_fake import Spec, Step
from maths_ai.gnn_inference.tests.test_retained_search import _Client
from maths_ai.hybrid_reasoner.hypergraph import BackupValue, NodeStatus
from maths_ai.hybrid_reasoner.joint_inference import HybridReasoner
from maths_ai.hybrid_reasoner.mcts_diagnostics import ScriptedSearchReasoner, scripted_action
from maths_ai.hybrid_reasoner.pantograph_model_sexpr import create_model_sexpr_client
from maths_ai.hybrid_reasoner.search_results import graph_view
from maths_ai.lean_replay import seed_from_text


GOAL = "∀ n : Nat, n = 0 → n = 0"


class RootProposals(ScriptedSearchReasoner):
    def predict_next_tactics_for_nodes(self, nodes, draws=None):
        return [[scripted_action(command, 1 / len(self.script)) for command in self.script]
                if node.depth == 0 else [] for node in nodes]


async def search(client, goal, commands, steps):
    reasoner = RootProposals(client, commands, selection_policy="puct", num_simulations=8,
                             sim_batch_size=1, top_k_tactics=len(commands))
    graph = await reasoner.prove(seed_from_text(goal=goal), max_tactic_steps=steps)
    view = graph_view(graph)
    report = mcts_outcome({**view, "outcome": "solved" if graph.is_solved() else "unsolved"})
    block = report.details["trial_observations"]
    assert block["coverage"]["issued_total"] == report.steps_used
    assert block["examples"][0]["phase"] == "initialization"
    trials = [(row["command"], row["outcome"]) for row in block["examples"] if row["phase"] == "search"]
    return graph, trials, block["coverage"]["validation_rejections"]


async def check_search(client):
    # Initialization issues 'skip', leaving a single step for the two proposals.
    graph, trials, validation = await search(client, GOAL, ["rintro", "rintro n h"], 2)
    assert trials == [("rintro n h", "accepted")]
    assert validation["total"] == 1 and validation["examples"] == [{"tactic": "rintro", "reason": "missing-pattern"}]
    child, = [node.goal for node in graph.nodes.values() if node.depth == 1]
    assert child.expression == "n = 0"
    assert [(local.user_name, local.type_pp) for local in child.locals] in (
        [("n", "ℕ"), ("h", "n = 0")], [("n", "Nat"), ("h", "n = 0")])

    graph, trials, validation = await search(client, GOAL, ["rintro", "exact", "rw", "rintro"], 2)
    assert not trials and graph.execution["tactic_steps_issued"] == 1
    assert graph.root.status == NodeStatus.OPEN and not graph.root.exhausted
    assert graph.frontier() == [graph.root] and not graph.edges
    assert graph.end_reason.value == "no_valid_proposals"
    assert HybridReasoner._failure_backup(graph.root) == BackupValue.unknown()
    assert compute_backups(graph).node_targets[graph.root_id] == BackupValue.unknown()
    assert not graph.root.command_outcomes and graph.root.proposal_rounds == 1
    assert validation["total"] == 4 and validation["omitted"] == 0
    assert [row["tactic"] for row in validation["examples"]] == ["rintro", "exact", "rw", "rintro"]
    assert validation["by_tactic"] == [
        {"tactic": "exact", "reason": "missing-term", "count": 1},
        {"tactic": "rintro", "reason": "missing-pattern", "count": 2},
        {"tactic": "rw", "reason": "missing-rule", "count": 1},
    ]

    graph, trials, validation = await search(client, "(0 : Nat) = 0", ["exact", "exact Nat.succ", "rfl"], 8)
    assert trials == [("exact Nat.succ", "rejected"), ("rfl", "accepted")]
    assert validation["examples"] == [{"tactic": "exact", "reason": "missing-term"}]
    assert validation["total"] == 1 and graph.is_solved()


def test_puct_argument_validation():
    def rules(goal, command):
        if command == "rintro n h":
            return Step(children=(Spec("n = 0", (("n", "Nat"), ("h", "n = 0"))),))
        if command == "rfl":
            return Step()
        assert command == "exact Nat.succ", f"unexpected dispatch: {command}"

    asyncio.run(check_search(_Client(rules, Spec(GOAL))))


@pytest.mark.pantograph_live
def test_puct_argument_validation_live(live_env):
    async def run():
        client = await create_model_sexpr_client(live_env)
        try:
            await check_search(client)
        finally:
            await client.aclose()

    asyncio.run(run())
