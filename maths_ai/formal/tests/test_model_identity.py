"""Measured model pins, runtime replacement barriers and historical evidence."""

import asyncio
import copy
from types import SimpleNamespace

import pytest

from maths_ai.api.runtime_backend import BackendError, LiveBackend
from maths_ai.api.service import ServiceError
from maths_ai.formal.backends import MctsFormalBackend
from maths_ai.formal.contract import FormalReplayRequest, FormalSearchRequest
from maths_ai.formal.deployments import DeploymentRegistry
from maths_ai.formal.service import FormalError, FormalService
from maths_ai.formal.tests.test_formal_api import REGISTRY, DEPLOYMENT, _request, _replay


def fixture(tmp_path, *, configured=None, loaded="a" * 64):
    registry = copy.deepcopy(REGISTRY)
    entry = registry["deployments"][DEPLOYMENT]
    entry["model"] = {} if configured is None else {"tactic_model_artifact": configured}
    runtime = SimpleNamespace(policy=SimpleNamespace(checkpoint_sha256=loaded))
    live = object.__new__(LiveBackend)
    live.runtime = runtime
    entered, release = asyncio.Event(), asyncio.Event()
    issued = []

    async def run_formal(operation, payload, *, timeout_s, diagnostics=None):
        entered.set()
        await release.wait()
        try:
            live.validate_model(payload)
        except BackendError as exc:
            raise ServiceError(exc.detail, category=exc.category) from exc
        issued.append(operation)
        return {"outcome": "unsolved", "end_reason": "frontier_empty",
                "execution": {"tactic_steps_issued": 0}}

    service = SimpleNamespace(
        supervisor=SimpleNamespace(provenance={"checkpoint_sha256": loaded,
            "formal_environment": {"imports": ["Init"], "fixture": "stable"}},
            settled=lambda: asyncio.sleep(0)),
        readiness=lambda: {"ready": True}, run_formal=run_formal,
        resolve_formal_prove=lambda **payload: payload,
    )
    formal = FormalService(registry=DeploymentRegistry.from_dict(registry), state_dir=tmp_path,
                           backends={"mcts-actor-critic": MctsFormalBackend(service)})
    return formal, service, runtime, entered, release, issued


@pytest.mark.parametrize("configured", [None, "sha256:" + "a" * 64])
def test_capabilities_and_admission_pin_measured_model(tmp_path, configured):
    async def scenario():
        formal, _, _, _, release, _ = fixture(tmp_path, configured=configured)
        try:
            cap = formal.capabilities()["deployments"][DEPLOYMENT]
            assert cap["available"] and cap["model"]["tactic_model_artifact"] == "sha256:" + "a" * 64
            ack, _ = await formal.start(FormalSearchRequest.model_validate(_request(cap["environment_hash"], goal="True")))
            assert ack["resolved"]["model"] == cap["model"]
            assert ack["resolved"]["profile_config_hash"] == cap["profile_config_hashes"]["puct"]
        finally:
            release.set()
            await formal.close()
    asyncio.run(scenario())


@pytest.mark.parametrize("loaded,configured", [(None, None), ("INVALID", None), ("b" * 64, "sha256:" + "a" * 64)])
def test_unmeasured_or_mismatched_model_cannot_admit(tmp_path, loaded, configured):
    async def scenario():
        formal, _, _, _, _, issued = fixture(tmp_path, loaded=loaded, configured=configured)
        try:
            cap = formal.capabilities()["deployments"][DEPLOYMENT]
            assert cap["available"] is False
            with pytest.raises(FormalError, match="model-mismatch"):
                await formal.start(FormalSearchRequest.model_validate(_request(cap["environment_hash"], goal="True")))
            assert issued == []
        finally:
            await formal.close()
    asyncio.run(scenario())


def test_queued_operation_checks_actual_executing_policy(tmp_path):
    async def scenario():
        formal, parent, runtime, entered, release, issued = fixture(tmp_path)
        cap = formal.capabilities()["deployments"][DEPLOYMENT]
        try:
            await formal.start(FormalSearchRequest.model_validate(_request(cap["environment_hash"], goal="True")))
            await asyncio.wait_for(entered.wait(), 2)
            runtime.policy.checkpoint_sha256 = "b" * 64
            parent.supervisor.provenance["checkpoint_sha256"] = "b" * 64
            release.set()
            async with asyncio.timeout(2):
                while formal._tasks:
                    await asyncio.sleep(.001)
            result = formal.get("example/fr-1")
            assert result["disposition"] == "environment-error"
            assert result["resolved"]["model"] == cap["model"]
            assert issued == []
            assert formal.capabilities()["deployments"][DEPLOYMENT]["model"] != cap["model"]
        finally:
            release.set()
            await formal.close()
    asyncio.run(scenario())


def test_runtime_model_check_does_not_guard_independent_verification():
    live = object.__new__(LiveBackend)
    live.runtime = SimpleNamespace(policy=SimpleNamespace(checkpoint_sha256="b" * 64))
    with pytest.raises(BackendError, match="model-mismatch"):
        live.validate_model({"expected_checkpoint_sha256": "sha256:" + "a" * 64})
    live.validate_model({"artifact": {"producer_checkpoint": "a" * 64}})


def test_ready_model_without_environment_manifest_is_unavailable(tmp_path):
    async def scenario():
        formal, parent, _, _, _, _ = fixture(tmp_path)
        try:
            parent.supervisor.provenance.pop("formal_environment")
            cap = formal.capabilities()["deployments"][DEPLOYMENT]
            assert cap["available"] is False and cap["environment_hash"] is None
        finally:
            await formal.close()
    asyncio.run(scenario())


def test_retained_checkpoint_a_certificate_replays_under_b_without_relabelling(tmp_path):
    async def scenario():
        from maths_ai.api.tests.fake_backend import FakeBackend

        formal, parent, runtime, _, release, issued = fixture(tmp_path)
        original = parent.run_formal
        cap = formal.capabilities()["deployments"][DEPLOYMENT]
        fake = FakeBackend(None)
        verified = []
        async def run(operation, payload, **kwargs):
            if operation == "verify":
                assert "expected_checkpoint_sha256" not in payload
                verified.append(runtime.policy.checkpoint_sha256)
                return {"status": "verified", "steps_used": 1,
                        "formal_environment": parent.supervisor.provenance["formal_environment"]}
            await original(operation, payload, **kwargs)
            return await fake._formal_prove(payload)
        parent.run_formal = run
        release.set()
        try:
            await formal.start(FormalSearchRequest.model_validate(_request(cap["environment_hash"], goal="True")))
            await asyncio.gather(*list(formal._tasks.values()))
            old = formal.get("example/fr-1")
            assert old["disposition"] == "proved-pending-replay"
            runtime.policy.checkpoint_sha256 = "b" * 64
            parent.supervisor.provenance["checkpoint_sha256"] = "b" * 64
            receipt = await formal.replay(FormalReplayRequest.model_validate(_replay(old)))
            assert receipt["status"] == "verified" and verified == ["b" * 64]
            assert formal.get("example/fr-1")["resolved"]["model"] == cap["model"]
        finally:
            await formal.close()
    asyncio.run(scenario())


def test_queued_source_elaboration_checks_the_executing_model(tmp_path):
    async def scenario():
        formal, parent, runtime, entered, release, issued = fixture(tmp_path)
        cap = formal.capabilities()["deployments"][DEPLOYMENT]
        source = formal.put_artifact(b"theorem example : True := by trivial")
        body = _request(cap["environment_hash"], input={"kind": "source", "artifact_hash": source,
                        "declaration": "example", "starting_state": "binders-introduced"})
        try:
            await formal.start(FormalSearchRequest.model_validate(body))
            await entered.wait()
            runtime.policy.checkpoint_sha256 = "b" * 64
            parent.supervisor.provenance["checkpoint_sha256"] = "b" * 64
            release.set()
            await asyncio.gather(*list(formal._tasks.values()))
            result = formal.get("example/fr-1")
            assert result["disposition"] == "environment-error"
            assert result["budget"]["consumed_steps"] == 0
            assert issued == []
        finally:
            release.set()
            await formal.close()
    asyncio.run(scenario())


def test_same_model_replacement_runs_but_drift_blocks_retry_and_allows_fresh_admission(tmp_path):
    async def scenario():
        formal, parent, runtime, entered, release, issued = fixture(tmp_path)
        cap = formal.capabilities()["deployments"][DEPLOYMENT]
        try:
            await formal.start(FormalSearchRequest.model_validate(_request(cap["environment_hash"], goal="True")))
            await entered.wait()
            parent.supervisor.generation = 2  # New lifetime, same loaded checkpoint.
            release.set()
            await asyncio.gather(*list(formal._tasks.values()))
            assert issued == ["prove"]
            runtime.policy.checkpoint_sha256 = "b" * 64
            parent.supervisor.provenance["checkpoint_sha256"] = "b" * 64
            with pytest.raises(FormalError):
                await formal.retry("example/fr-1")
            assert issued == ["prove"]
            ack, _ = await formal.start(FormalSearchRequest.model_validate(_request(cap["environment_hash"], goal="True", run=2)))
            assert ack["resolved"]["model"]["tactic_model_artifact"] == "sha256:" + "b" * 64
            await asyncio.gather(*list(formal._tasks.values()))
            assert issued == ["prove", "prove"]
            assert formal.get("example/fr-1")["resolved"]["model"] == cap["model"]
        finally:
            release.set()
            await formal.close()
    asyncio.run(scenario())
