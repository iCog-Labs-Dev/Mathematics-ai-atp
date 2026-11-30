"""Readiness qualification and immutable release file checks."""

import hashlib
import json
from types import SimpleNamespace

import pytest

from maths_ai.formal import release_check
from maths_ai.formal.canonical import object_ref
from maths_ai.formal.contract import json_schemas
from maths_ai.healthcheck import formal_qualified


def test_formal_health_requires_available_pinned_capabilities():
    body = {"schema_hashes": {f"{n}.schema.json": object_ref(s) for n, s in json_schemas().items()},
            "deployments": {"mcts": {"available": True, "environment_hash": "sha256:" + "a" * 64,
                "model": {"tactic_model_artifact": "sha256:" + "b" * 64},
                "profile_config_hashes": {"puct": "sha256:" + "c" * 64}}}}
    assert formal_qualified(body, "mcts", "puct")
    assert not formal_qualified(body, "missing", "puct")
    assert not formal_qualified(body, "mcts", "missing")
    body["deployments"]["mcts"]["available"] = False
    assert not formal_qualified(body, "mcts", "puct")
    body["deployments"]["mcts"]["available"] = True
    body["schema_hashes"].pop(next(iter(body["schema_hashes"])))
    assert not formal_qualified(body, "mcts", "puct")


def test_release_files_are_verified_before_startup(tmp_path, monkeypatch):
    artifact = tmp_path / "checkpoint"; artifact.write_bytes(b"model")
    manifest = {"version": "v1.0.3", "files": {"checkpoint": {"size": 5,
                "sha256": hashlib.sha256(b"model").hexdigest()}}}
    raw = json.dumps(manifest).encode(); (tmp_path / "release.json").write_bytes(raw)
    monkeypatch.setattr(release_check, "MANIFEST_SHA256", hashlib.sha256(raw).hexdigest())
    assert release_check.verify_release(tmp_path) == manifest
    artifact.write_bytes(b"other")
    with pytest.raises(ValueError, match="checkpoint"):
        release_check.verify_release(tmp_path)
    artifact.unlink()
    with pytest.raises(FileNotFoundError):
        release_check.verify_release(tmp_path)


def test_environment_evidence_preserves_exact_toolchain_and_lake_input_bytes(tmp_path, monkeypatch):
    from maths_ai.api.runtime_backend import formal_environment, formal_environment_evidence

    monkeypatch.delenv("MATHS_AI_MCTS_RELEASE_ROOT", raising=False)
    for name, raw in (("lean-toolchain", b"leanprover/lean4:v4.10.0-rc1\n"),
                      ("lake-manifest.json", b'{"packages": []}\n'),
                      ("repl", b"fixture-repl")):
        (tmp_path / name).write_bytes(raw)
    library = tmp_path / ".lake/build/lib"; library.mkdir(parents=True)
    (library / "Init.olean").write_bytes(b"fixture-library")
    env = SimpleNamespace(source_root=tmp_path, pantograph_repl=tmp_path / "repl", imports=["Init"])
    evidence = formal_environment_evidence(env)
    manifest = formal_environment(env)
    assert manifest["format"] == "maths-ai-formal-environment-v1"
    assert manifest["imports"] == ["Init"]
    assert manifest["library_olean_sha256"]["Init"] == hashlib.sha256(b"fixture-library").hexdigest()
    for name, key in (("lean-toolchain", "lean_toolchain_sha256"), ("lake-manifest.json", "lake_manifest_sha256")):
        assert "sha256:" + manifest[key] == evidence["inputs"][name]["sha256"]
    assert evidence["serving_release"] is None
    for name, item in evidence["inputs"].items():
        assert item["text"].encode() == (tmp_path / name).read_bytes()
        assert item["sha256"] == "sha256:" + hashlib.sha256(item["text"].encode()).hexdigest()
    assert len(evidence["components"][0]["compiled"]) == 1
