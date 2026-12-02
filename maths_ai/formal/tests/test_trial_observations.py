"""Bounded executor evidence and interruption transport over real IPC."""

import asyncio
import hashlib
import os
from types import SimpleNamespace

import pytest
from pantograph_async import PantographTacticRejected

from maths_ai.hybrid_reasoner.trial_observations import (
    TrialObservations, canonical_bytes, current, observed_apply, unavailable,
)
from maths_ai.formal.backends import mcts_outcome
from maths_ai.api.runtime_supervisor import OperationInterrupted, OperationTimeout
from maths_ai.api.tests.test_runtime_supervisor import _started, _payload


def test_observer_matches_issued_commands_without_extra_lean_work():
    async def scenario():
        log = []
        class Scope:
            async def apply_tactic(self, state, command, **kwargs):
                log.append(command)
                if command == "bad":
                    raise PantographTacticRejected("fixture rejection")
                return SimpleNamespace(transition=SimpleNamespace(direct=("child",), extra=()))
        observer = TrialObservations(); token = current.set(observer)
        try:
            with pytest.raises(PantographTacticRejected):
                await observed_apply(Scope(), None, "bad", phase="search", source_ref="occurrence:1")
            await observed_apply(Scope(), None, "constructor", phase="search", source_ref="occurrence:1")
        finally:
            current.reset(token)
        snapshot = observer.snapshot()
        assert log == [record["command"] for record in snapshot["examples"]]
        assert [r["outcome"] for r in snapshot["examples"]] == ["rejected", "accepted"]
        assert snapshot["examples"][1]["produced_goal_count"] == 1
        assert snapshot["examples"][1]["child_refs"] is None
        details = mcts_outcome({"outcome": "unsolved", "trial_observations": snapshot}).details
        assert details["trial_observations"] == snapshot and "report" not in details
    asyncio.run(scenario())


def test_sampling_is_deterministic_bounded_and_preserves_outcome_representatives():
    def observe():
        observer = TrialObservations()
        original = '漢字\\\"\n' * 5000
        for ordinal in range(1, 101):
            record = observer.begin(original, phase="search")
            observer.finish(record, {30: "rejected", 50: "resource-failure", 70: "interrupted", 90: "unknown"}.get(ordinal, "accepted"), diagnostic=original)
            assert len(observer.examples) <= 16
            assert len(canonical_bytes(observer.snapshot())) <= 32768
        result = observer.snapshot()
        assert result["coverage"]["issued_total"] == 100
        assert result["coverage"]["omitted"] == 100 - len(result["examples"])
        assert {1, 30, 50, 70, 90} <= {r["ordinal"] for r in result["examples"]}
        assert [r["ordinal"] for r in result["examples"]] == [*range(1, 13), 30, 50, 70, 90]
        for record in result["examples"]:
            assert record["command_sha256"] == "sha256:" + hashlib.sha256(original.encode()).hexdigest()
            assert record["command_clipped"] and record["diagnostic_clipped"]
        return result
    assert observe() == observe()


def test_repeated_validation_rejections_keep_exact_counts_and_bounded_examples():
    from maths_ai.data_models.proof_components import TacticCandidate
    from maths_ai.hybrid_reasoner.trial_observations import MAX_BYTES, MAX_EXAMPLES, render_proposal

    observer = TrialObservations()
    token = current.set(observer)
    candidate = TacticCandidate(tactic_name="rintro", arguments=[], probability=1.0)
    try:
        for _ in range(2 * MAX_EXAMPLES):
            assert render_proposal(candidate) is None
    finally:
        current.reset(token)
    snapshot = observer.snapshot(capture="partial", interrupted=True)
    reasons = snapshot["coverage"]["validation_rejections"]
    assert reasons["by_tactic"] == [{"tactic": "rintro", "reason": "missing-pattern", "count": 2 * MAX_EXAMPLES}]
    assert reasons["total"] == 2 * MAX_EXAMPLES and reasons["omitted"] == MAX_EXAMPLES
    assert len(reasons["examples"]) == MAX_EXAMPLES
    assert snapshot["coverage"]["issued_total"] == 0 and not snapshot["examples"]
    assert len(canonical_bytes(snapshot)) <= MAX_BYTES
    assert unavailable()["coverage"]["validation_rejections"] is None


def test_timeout_during_scope_cleanup_cannot_claim_complete_capture():
    from maths_ai.hybrid_reasoner.search_results import record_view

    observer = TrialObservations()
    record = observer.begin("skip", phase="initialization")
    observer.finish(record, "accepted")
    complete = observer.snapshot()
    view = record_view(SimpleNamespace(outcome="hard_timeout", worker_id=0, queue_wait_s=0,
                       search_s=1, exception_category="TimeoutError", resource=None, result=None,
                       trial_observations=complete))
    assert view["trial_observations"]["coverage"]["capture"] == "partial"
    assert view["trial_observations"]["coverage"]["interrupted"] is True
    assert complete["coverage"]["capture"] == "complete"


def test_cooperative_snapshot_arrives_before_cleanup_acknowledgement(tmp_path):
    async def scenario():
        supervisor = await _started(tmp_path)
        sink = {}
        try:
            with pytest.raises(OperationTimeout):
                await supervisor.run("prove", _payload("observe:sleep"), timeout=.4, diagnostics=sink)
            await supervisor.settled()
            assert supervisor.ready
            snapshot = sink["trial_observations"]
            assert snapshot["coverage"]["capture"] == "partial"
            assert snapshot["coverage"]["interrupted"]
            assert snapshot["examples"][0]["outcome"] == "interrupted"
            assert not supervisor._diagnostics
        finally:
            await supervisor.stop()
    asyncio.run(scenario())


def test_formal_cancellation_exports_the_operation_snapshot_after_cleanup(tmp_path):
    from maths_ai.formal.tests.test_formal_api import _app, _ready, _request, _wait
    import time

    with _app(tmp_path) as client:
        body = _request(_ready(client), goal="observe:sleep")
        assert client.post("/formal-search/start", json=body).status_code == 202
        time.sleep(.5)
        assert client.post("/formal-search/example/fr-1/cancel").status_code == 202
        settled = _wait(client, "example/fr-1")
        assert settled["termination"] == "cancelled"
        ref, = [a["sha256"] for a in settled["result"]["artifacts"] if a["role"] == "search-summary"]
        snapshot = client.get("/formal-artifacts/" + ref).json()["trial_observations"]
        assert snapshot["coverage"]["capture"] == "partial"
        assert snapshot["coverage"]["issued_total"] == 1
        assert snapshot["examples"][0]["outcome"] == "interrupted"


@pytest.mark.parametrize("delivered", [False, True])
def test_worker_death_preserves_only_operation_bound_delivered_snapshot(tmp_path, delivered):
    async def scenario():
        supervisor = await _started(tmp_path)
        sink = {}
        try:
            # A partial progress message uses the same operation and generation
            # correlation as cleanup. A stale operation must not populate it.
            task = asyncio.create_task(supervisor.run("prove", _payload("sleep:30"), timeout=30, diagnostics=sink))
            async with asyncio.timeout(5):
                while not supervisor._pending:
                    await asyncio.sleep(.001)
            if delivered:
                from maths_ai.hybrid_reasoner.trial_observations import TrialObservations
                observer = TrialObservations(); observer.begin("skip", phase="initialization")
                snapshot = observer.snapshot(capture="partial", interrupted=True)
                # Feed the actual reader a framed message for this operation.
                import json, struct
                reader = asyncio.StreamReader()
                message = {"type": "progress", "generation": supervisor.generation,
                           "op_id": next(iter(supervisor._pending)), "trial_observations": snapshot}
                raw = json.dumps(message).encode()
                reader.feed_data(struct.pack(">I", len(raw)) + raw); reader.feed_eof()
                await supervisor._read(reader, supervisor.generation)
            os.kill(supervisor.process.pid, 9)
            with pytest.raises(OperationInterrupted):
                await task
            result = sink.get("trial_observations") or unavailable()
            assert result["coverage"]["capture"] == ("partial" if delivered else "unavailable")
            if not delivered:
                assert result["coverage"]["issued_total"] is None and result["examples"] == []
        finally:
            await supervisor.stop()
    asyncio.run(scenario())
