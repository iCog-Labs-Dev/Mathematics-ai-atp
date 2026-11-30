"""Opt-in fresh-provider qualification through the actual receiver HTTP client.

Set MATHS_AI_MANAGED_ENDPOINT to an isolated provider, put persistent-atp/src
on PYTHONPATH, and optionally set MATHS_AI_MANAGED_EVIDENCE to retain evidence.
"""

import json
import os
from pathlib import Path
import time
import uuid

import pytest

from maths_ai.formal.artifacts import ArtifactStore
from maths_ai.hybrid_reasoner.trial_observations import canonical_bytes


def test_native_source_exhaustion_proof_and_durable_replay(tmp_path):
    endpoint = os.environ.get("MATHS_AI_MANAGED_ENDPOINT")
    if not endpoint:
        pytest.skip("Set MATHS_AI_MANAGED_ENDPOINT to qualify an isolated provider")
    receiver = pytest.importorskip("mathproof.maths_ai_http")
    from mathproof.search_observations import _mcts_observations

    output = Path(os.environ.get("MATHS_AI_MANAGED_EVIDENCE", str(tmp_path)))
    output.mkdir(parents=True, exist_ok=True)
    artifacts = ArtifactStore(output / "artifacts")
    client = receiver.MathsAIHTTPFormalATP(endpoint, artifacts=artifacts, timeout=90)
    capabilities = client.formal_capabilities()
    deployment = capabilities["deployments"]["mcts-source-aware"]
    assert deployment["available"]
    client.verify_mcts_checkpoint(deployment["model"])
    (output / "capabilities.json").write_text(json.dumps(capabilities, indent=2))
    stem = "managed-mcts-" + uuid.uuid4().hex[:12]
    for number, (declaration, body, steps) in enumerate([
        ("exhaust", b"theorem exhaust (n : Nat) : n + 1 = n := by exact deliberately_missing\n", 2),
        ("witness", b"theorem witness : True := by exact deliberately_missing\n", 64),
    ], 1):
        source = client.put_artifact(body)
        request = {
            "protocol_version": 2, "proof_id": stem, "claim_id": stem + "/c-1",
            "formal_declaration_id": stem + f"/fd-{number}", "run_id": stem + f"/fr-{number}",
            "base_revision": 0, "lease_id": "managed-qualification", "fencing_token": 1,
            "input": {"kind": "source", "artifact_hash": source, "declaration": declaration,
                      "starting_state": "binders-introduced"},
            "environment_id": deployment["environment_id"], "environment_hash": deployment["environment_hash"],
            "deployment_id": "mcts-source-aware",
            "backend": {"name": "mcts-actor-critic", "profile": "puct", "proposal_mode": "sample", "seed": 42},
            "search_policy": {"deny_sorry": True}, "budget": {"max_steps": steps, "wall_clock_ms": 60000},
        }
        client.formal_search_start(request)
        deadline = time.monotonic() + 90
        while True:
            result = client.result(request["run_id"])
            if result is not None:
                break
            assert time.monotonic() < deadline, "Native search did not settle"
            time.sleep(.1)
        snapshot, _ = client.run_evidence(request["run_id"])
        (output / f"{declaration}-binding.json").write_text(json.dumps(client.binding(request["run_id"]), indent=2))
        raw_result = snapshot["result"]
        summary_ref, = [a["sha256"] for a in raw_result["artifacts"] if a["role"] == "search-summary"]
        summary = json.loads(artifacts.get(summary_ref))
        trials = summary["trial_observations"]
        assert trials["coverage"]["capture"] == "complete"
        assert trials["coverage"]["issued_total"] == summary["execution"]["tactic_steps_issued"]
        assert 0 < len(trials["examples"]) <= 16 and len(canonical_bytes(trials)) <= 32768
        # The actual pinned receiver keeps accepting the aggregates unchanged.
        observed = _mcts_observations(summary, {}, raw_result, snapshot["budget"])
        assert observed["coverage"]["total"] is None
        evidence = json.loads(client._fetch_artifact(summary["environment_evidence_hash"]))
        assert evidence["environment_hash"] == deployment["environment_hash"]
        assert evidence["components"] and evidence["manifest"]["imports"]
        for name, item in evidence["inputs"].items():
            import hashlib
            assert item["sha256"] == "sha256:" + hashlib.sha256(item["text"].encode()).hexdigest()
        assert evidence["serving_release"]["mathlib_expected_pin"] == "29dcec074de168ac2bf835a77ef68bbe069194c5"
        if number == 1:
            assert result["disposition"] == "budget-exhausted"
            assert raw_result["termination"]["reason"] == "step-budget"
            assert trials["coverage"]["issued_total"] == 2
            continue
        assert result["disposition"] == "proved-pending-replay", result
        payload = client.prepare_replay(result["certificate"], deployment["environment_hash"],
                                        max_steps=64, wall_clock_ms=60000)
        assert client.replay_operation(payload)["status"] == "not-started"
        receipt = client.replay_operation(payload, start=True)
        assert receipt["status"] == "completed" and receipt["receipt"]["status"] == "verified"
        assert receipt["receipt"]["verification_cost"]["sorry_detected"] is False
        assert client.replay_operation(payload, start=True) == receipt
        (output / "replay-operation.json").write_text(json.dumps(receipt, indent=2))
