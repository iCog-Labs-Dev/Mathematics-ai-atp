"""Durable replay identity, effective reservations and conservative recovery."""

import asyncio
import copy
import json
import os
from pathlib import Path
import subprocess
import sqlite3
import sys

import pytest

from maths_ai.formal.backends import AttemptOutcome, VerifyOutcome
from maths_ai.formal.canonical import object_ref
from maths_ai.formal.contract import FormalSearchRequest, FormalReplayRequest
from maths_ai.formal.deployments import DeploymentRegistry
from maths_ai.formal.service import FormalError, FormalService, environment_hash
from maths_ai.formal.store import FormalRunStore
from maths_ai.formal.tests.test_formal_api import REGISTRY, DEPLOYMENT, _request, _replay


class Backend:
    supports_universes = True

    def __init__(self):
        self.calls = 0
        self.entered = asyncio.Event()
        self.release = asyncio.Event()
        self.release.set()
        self.failure = False
        self.status = "verified"
        self.steps = 1

    def ready(self): return True
    def imports(self): return ["Init"]
    def environment_manifest(self): return {"fixture": "replay", "imports": ["Init"]}
    async def quiesce(self): pass

    async def run(self, task, **kwargs):
        return AttemptOutcome("certified", True, 1,
            {"goal": "True", "command": "trivial", "subgoals": []}, {"fixture": True})

    async def verify(self, certificate, *, statement, max_steps, timeout_s):
        self.calls += 1
        self.entered.set()
        await self.release.wait()
        if self.failure:
            raise RuntimeError("lost native result")
        return VerifyOutcome(self.status, None, self.steps, self.environment_manifest(), {"sorry_detected": False})


def service_at(path, backend, *, ceiling=10):
    registry = copy.deepcopy(REGISTRY)
    registry["deployments"][DEPLOYMENT]["verification"] = {"max_steps": ceiling, "wall_clock_ms": 20000}
    return FormalService(registry=DeploymentRegistry.from_dict(registry), state_dir=path,
                         backends={"mcts-actor-critic": backend})


async def proved(service, backend):
    body = _request(environment_hash("mathlib-4.10-rc1", backend.environment_manifest()), goal="True")
    await service.start(FormalSearchRequest.model_validate(body))
    await asyncio.gather(*list(service._tasks.values()))
    return FormalReplayRequest.model_validate(_replay(service.get(body["run_id"]), budget={"max_steps": 50}))


@pytest.mark.parametrize("verdict", ["verified", "rejected", "inconclusive"])
def test_concurrent_puts_and_restart_recover_one_receipt(tmp_path, verdict):
    async def scenario():
        backend = Backend(); backend.status = verdict
        service = service_at(tmp_path, backend)
        request = await proved(service, backend)
        payload = request.model_dump(mode="json", exclude_none=True)
        identity = object_ref(payload)
        assert service.replay_status(identity)["status"] == "not-started"
        assert service.runs.replay_reservation(identity) is None
        backend.release.clear()
        first = asyncio.create_task(service.replay_operation(identity, request))
        await backend.entered.wait()
        second = await service.replay_operation(identity, request)
        assert second["status"] == "running" and backend.calls == 1
        backend.release.set()
        completed = await first
        assert completed["receipt"]["status"] == verdict
        assert completed["receipt"]["verification_cost"]["allowance_max_steps"] == 10
        assert len(service.runs.replays(request.run_id)) == 1
        assert service.runs.replay_reservation(identity)["charged_steps"] == 1
        await service.close()
        # Simulate losing the HTTP reply: only the persisted database survives.
        reopened = service_at(tmp_path, backend)
        try:
            assert reopened.replay_status(identity) == completed
            assert await reopened.replay_operation(identity, request) == completed
            assert backend.calls == 1
        finally:
            await reopened.close()
    asyncio.run(scenario())


def test_pre_dispatch_restart_preserves_capped_allowance(tmp_path):
    async def scenario():
        backend = Backend(); service = service_at(tmp_path, backend, ceiling=5)
        request = await proved(service, backend)
        payload = request.model_dump(mode="json", exclude_none=True); identity = object_ref(payload)
        resolution = {"max_steps": 5, "wall_clock_ms": 20000, "backend": "mcts-actor-critic",
                      "environment_hash": request.environment_hash}
        service.runs.reserve_replay_operation(identity, payload, resolution)
        await service.close()
        reopened = service_at(tmp_path, backend, ceiling=30)
        try:
            result = await reopened.replay_operation(identity, request)
            assert result["receipt"]["verification_cost"]["allowance_max_steps"] == 5
        finally:
            await reopened.close()
    asyncio.run(scenario())


def test_reduced_policy_refuses_saved_reservation(tmp_path):
    async def scenario():
        backend = Backend(); service = service_at(tmp_path, backend)
        request = await proved(service, backend)
        payload = request.model_dump(mode="json", exclude_none=True); identity = object_ref(payload)
        service.runs.reserve_replay_operation(identity, payload,
            {"max_steps": 10, "wall_clock_ms": 20000, "backend": "mcts-actor-critic", "environment_hash": request.environment_hash})
        await service.close()
        reopened = service_at(tmp_path, backend, ceiling=3)
        try:
            with pytest.raises(FormalError, match="replay-policy-changed"):
                await reopened.replay_operation(identity, request)
            assert backend.calls == 0 and reopened.replay_status(identity)["status"] == "not-started"
        finally:
            await reopened.close()
    asyncio.run(scenario())


def test_post_dispatch_failure_is_unknown_and_cannot_run_again(tmp_path):
    async def scenario():
        backend = Backend(); service = service_at(tmp_path, backend)
        request = await proved(service, backend); identity = object_ref(request.model_dump(mode="json", exclude_none=True))
        backend.failure = True
        with pytest.raises(RuntimeError, match="lost native"):
            await service.replay_operation(identity, request)
        row = service.runs.replay_reservation(identity)
        assert row["status"] == "unknown" and row["charged_steps"] == 10 and row["charge_exact"] == 0
        await service.close()
        reopened = service_at(tmp_path, backend)
        try:
            assert (await reopened.replay_operation(identity, request))["status"] == "unknown"
            assert backend.calls == 1 and reopened.runs.replays(request.run_id) == []
        finally:
            await reopened.close()
    asyncio.run(scenario())


def test_actual_process_death_keeps_dispatch_charge(tmp_path):
    path = tmp_path / "formal.sqlite3"
    code = """
import os,sys
from pathlib import Path
from maths_ai.formal.store import FormalRunStore
s=FormalRunStore(Path(sys.argv[1]))
s.reserve_replay_operation('id', {'fixture': True}, {'max_steps':7,'wall_clock_ms':900})
s.start_replay_operation('id')
os._exit(17)
"""
    result = subprocess.run([sys.executable, "-c", code, str(path)], timeout=10)
    assert result.returncode == 17
    store = FormalRunStore(path)
    try:
        store.recover_replay_operations()
        row = store.replay_reservation("id")
        assert row["status"] == "unknown" and row["charged_steps"] == 7
        assert row["charged_wall_ms"] == 900 and row["charge_exact"] == 0
    finally:
        store.close()


def test_identity_conflict_has_no_reservation(tmp_path):
    async def scenario():
        backend = Backend(); service = service_at(tmp_path, backend)
        try:
            request = await proved(service, backend)
            wrong = "sha256:" + "0" * 64
            with pytest.raises(FormalError, match="replay-conflict"):
                await service.replay_operation(wrong, request)
            assert backend.calls == 0 and service.runs.replay_reservation(wrong) is None
        finally:
            await service.close()
    asyncio.run(scenario())


def test_terminal_transaction_rollback_preserves_one_uncertain_charge(tmp_path):
    async def scenario():
        backend = Backend(); service = service_at(tmp_path, backend)
        try:
            request = await proved(service, backend)
            identity = object_ref(request.model_dump(mode="json", exclude_none=True))
            service.runs._db.execute("CREATE TRIGGER fail_receipt BEFORE UPDATE OF receipt_json ON replay_operations "
                                     "BEGIN SELECT RAISE(ABORT, 'injected settlement failure'); END")
            with pytest.raises(sqlite3.IntegrityError, match="injected"):
                await service.replay_operation(identity, request)
            assert service.runs.replays(request.run_id) == []
            row = service.runs.replay_reservation(identity)
            assert row["status"] == "unknown" and row["charged_steps"] == 10
            assert row["receipt"] is None and row["charge_exact"] == 0
            service.runs._db.execute("DROP TRIGGER fail_receipt")
            assert (await service.replay_operation(identity, request))["status"] == "unknown"
            assert backend.calls == 1
        finally:
            await service.close()
    asyncio.run(scenario())


def test_environment_drift_settles_without_native_dispatch(tmp_path):
    async def scenario():
        backend = Backend(); service = service_at(tmp_path, backend)
        request = await proved(service, backend)
        identity = object_ref(request.model_dump(mode="json", exclude_none=True))
        backend.environment_manifest = lambda: {"fixture": "changed", "imports": ["Init"]}
        try:
            result = await service.replay_operation(identity, request)
            assert result["receipt"]["status"] == "inconclusive" and backend.calls == 0
            row = service.runs.replay_reservation(identity)
            assert row["charged_steps"] == 0 and row["charge_exact"] == 1
        finally:
            await service.close()
    asyncio.run(scenario())


def test_legacy_receipt_database_migrates_additively(tmp_path):
    path = tmp_path / "old.sqlite3"
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE replay_operations (replay_id TEXT PRIMARY KEY, request_json TEXT NOT NULL, "
                   "status TEXT NOT NULL, receipt_json TEXT)")
        db.execute("INSERT INTO replay_operations VALUES ('old', '{}', 'completed', '{\"status\":\"verified\"}')")
    store = FormalRunStore(path)
    try:
        assert store.replay_operation("old")["receipt"] == {"status": "verified"}
        assert store.replay_reservation("old")["resolution"] is None
        assert store.replay_reservation("old")["charge_exact"] == 0
    finally:
        store.close()


def test_unknown_terminal_native_cost_retains_the_effective_step_charge(tmp_path):
    async def scenario():
        backend = Backend(); service = service_at(tmp_path, backend)
        try:
            request = await proved(service, backend)
            identity = object_ref(request.model_dump(mode="json", exclude_none=True))
            backend.steps = None; backend.status = "inconclusive"
            result = await service.replay_operation(identity, request)
            assert result["receipt"]["verification_cost"]["tactic_steps"] is None
            row = service.runs.replay_reservation(identity)
            assert row["status"] == "completed" and row["charged_steps"] == 10 and row["charge_exact"] == 0
            assert (await service.replay_operation(identity, request)) == result and backend.calls == 1
        finally:
            await service.close()
    asyncio.run(scenario())


@pytest.mark.parametrize("point", ["dispatch", "response"])
def test_process_death_restarts_full_service_without_duplicate_execution(tmp_path, point):
    async def prepare():
        service = service_at(tmp_path, Backend())
        request = await proved(service, Backend())
        await service.close()
        return request
    request = asyncio.run(prepare())
    payload = request.model_dump(mode="json", exclude_none=True)
    identity = object_ref(payload)
    body = tmp_path / "replay.json"; body.write_text(json.dumps(payload))
    calls = tmp_path / "native-calls.txt"
    code = """
import asyncio,json,os,sys
from pathlib import Path
from maths_ai.formal.tests.test_replay_operations import Backend, service_at
from maths_ai.formal.contract import FormalReplayRequest
from maths_ai.formal.canonical import object_ref
class FaultBackend(Backend):
 async def verify(self,*args,**kwargs):
  with Path(sys.argv[3]).open('a') as stream: stream.write('native-call\\n')
  if sys.argv[4]=='dispatch': os._exit(17)
  return await super().verify(*args,**kwargs)
async def main():
 service=service_at(Path(sys.argv[1]),FaultBackend())
 request=FormalReplayRequest.model_validate(json.loads(Path(sys.argv[2]).read_text()))
 await service.replay_operation(object_ref(request.model_dump(mode='json',exclude_none=True)),request)
 os._exit(18)
asyncio.run(main())
"""
    result = subprocess.run([sys.executable, "-c", code, str(tmp_path), str(body), str(calls), point], timeout=30)
    assert result.returncode == (17 if point == "dispatch" else 18)
    async def recover():
        backend = Backend(); service = service_at(tmp_path, backend)
        try:
            before = service.replay_status(identity)
            assert before["status"] == ("unknown" if point == "dispatch" else "completed")
            assert await service.replay_operation(identity, request) == before
            assert backend.calls == 0
            assert calls.read_text().splitlines() == ["native-call"]
            assert len(service.runs.replays(request.run_id)) == (0 if point == "dispatch" else 1)
            assert service.runs.replay_reservation(identity)["charged_steps"] == (10 if point == "dispatch" else 1)
        finally:
            await service.close()
    asyncio.run(recover())


def test_http_get_put_receipt_and_restart_are_compatible(tmp_path):
    from maths_ai.formal.tests.test_formal_api import _app, _ready, _wait

    with _app(tmp_path) as client:
        env_hash = _ready(client)
        response = client.post("/formal-search/start", json=_request(env_hash))
        assert response.status_code == 202
        snapshot = _wait(client, "example/fr-1")
        body = _replay(snapshot)
        identity = object_ref(FormalReplayRequest.model_validate(body).model_dump(mode="json", exclude_none=True))
        route = f"/formal-replays/{identity}"
        assert client.get(route).json()["status"] == "not-started"
        assert client.get("/formal-replays/bad").status_code == 422
        assert client.put("/formal-replays/sha256:" + "0" * 64, json=body).status_code == 409
        response = client.put(route, json=body)
        assert response.status_code == 200
        completed = response.json()
        assert set(completed) == {"format", "replay_id", "status", "request", "receipt"}
        assert completed["status"] == "completed" and completed["receipt"]["status"] == "verified"
    with _app(tmp_path) as client:
        assert client.get(route).json() == completed
        assert client.put(route, json=body).json() == completed
