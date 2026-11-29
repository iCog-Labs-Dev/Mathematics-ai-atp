"""Portable goals through the production admission, worker, and export paths."""
from __future__ import annotations

import asyncio
from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace

import pytest

from maths_ai.gnn_inference.atp_lean_gnn import theorem_sources
from maths_ai.hybrid_reasoner.pantograph_model_sexpr import create_model_sexpr_client, materialize_seed
from maths_ai.lean_replay.raw import constants

FIXTURES = Path(__file__).parent / "fixtures/pantograph/portable_source_export"


def _git(cwd, *args):
    return subprocess.check_output(["git", "-C", str(cwd), *args], text=True, timeout=15).strip()


@pytest.fixture
def portable_env(request):
    """The release-candidate gate is opt-in while the old Docker pin is live."""
    if not request.config.getoption("--run-portable-source-live"):
        pytest.skip("Enable the portable REPL release gate explicitly.")
    return request.getfixturevalue("live_env")


def _configuration(root, manifest, revision, count):
    return theorem_sources.TheoremSourceConfig(
        data_source="lean_source",
        lean_source_root=root,
        lean_source_manifest=manifest,
        lean_source_revision=revision,
        max_pool_size=count,
        max_scan_rows=count,
        admission_time_budget_s=720,
    )


async def _admit_with_evidence(source, env, report_dir, **settings):
    try:
        return await theorem_sources.admit_source(source, env, report_dir=report_dir, **settings)
    except RuntimeError as exc:
        reports = sorted(report_dir.glob("admission-*.json"))
        if reports:
            report = json.loads(reports[-1].read_text(encoding="utf-8"))
            exc.add_note(json.dumps({
                "quarantined": report["quarantined"],
                "examples": report["examples"],
                "skipped": report["skipped"],
            }, ensure_ascii=False))
        raise


@pytest.mark.pantograph_live
def test_native_portable_goal_search_and_export(portable_env, tmp_path):
    import torch
    from pantograph_async import PantographClient

    from maths_ai.gnn_inference.atp_lean_gnn.evaluation_archive import EvaluationArchive
    from maths_ai.gnn_inference.atp_lean_gnn.evaluation_runtime import EvaluationSettings, evaluate_proof_rate
    from maths_ai.hybrid_reasoner.mcts_diagnostics import ScriptedSearchReasoner
    from maths_ai.hybrid_reasoner.proof_recipes import ReplayArtifact
    from maths_ai.hybrid_reasoner.proof_replay import reverify

    # The pinned client and real search run without Mathlib or model weights
    # in this fixture. The separate benchmark gate uses the Mathlib factory.
    init = tmp_path / "lake"
    init.mkdir()
    (init / "lakefile.toml").write_text('name = "portable_source_test"\n', encoding="utf-8")
    (init / "lean-toolchain").write_bytes((portable_env.source_root / "lean-toolchain").read_bytes())
    env = replace(portable_env, source_root=init, imports=("Init",))
    root = tmp_path / "source"
    root.mkdir()
    original = (FIXTURES / "Portable.lean").read_text(encoding="utf-8")
    (root / "Portable.lean").write_text(original, encoding="utf-8")
    _git(root, "init", "-q")
    _git(root, "add", "Portable.lean")
    _git(root, "-c", "user.name=Tests", "-c", "user.email=tests@example.invalid",
         "-c", "commit.gpgsign=false", "commit", "-qm", "Pinned source fixture")
    manifest = tmp_path / "selection.json"
    manifest.write_text(json.dumps([{
        "file_path": "Portable.lean", "theorem": "PortableFixture.certify_twice",
    }]), encoding="utf-8")
    source = _configuration(root, manifest, _git(root, "rev-parse", "HEAD"), 1)

    async def make_client():
        return await PantographClient.create(env)

    async def run():
        # admit_source closes its source elaborator and admission worker.
        admitted = await _admit_with_evidence(
            source, env, tmp_path / "admission", client_factory=make_client,
        )
        (item,) = admitted.items
        (local,) = item.seed.locals
        assert local.name == "n"
        assert "PortableFixture.carrier" not in constants(local.type)
        assert "PortableFixture.twice" not in constants(item.seed.target)

        async with await make_client() as worker:
            worker_id = worker.session_id
            async with worker.state_scope() as scope:
                _, observation, _ = await materialize_seed(scope, item.seed)
            search = ScriptedSearchReasoner(
                worker, {observation.expression: (("rfl", 1.0),)},
                selection_policy="legacy", top_k_tactics=1, max_nodes=8, max_depth=2,
            )

            class Reasoner:
                model = torch.nn.Linear(1, 1)

                async def prove(self, seed, **kwargs):
                    graph = await search.prove(seed)
                    return SimpleNamespace(graph=graph, observations=[], draws=lambda: 0)

            archive = EvaluationArchive(tmp_path / "evaluation", admitted.provenance)
            result = await evaluate_proof_rate(
                Reasoner(), admitted.items, settings=EvaluationSettings(), archive=archive,
            )
            assert result["solved"] == result["exported_proofs"] == 1, result
            assert (await worker.stat()).n_goals == 0

        (output,) = (archive.path / "proofs").glob("*.json")
        proof = json.loads(output.read_text(encoding="utf-8"))
        assert proof["proof_trace"]["command"] == "rfl"
        artifact = ReplayArtifact.from_dict(proof["artifact"])
        (step,) = artifact.steps
        assert step.tactic == "rfl" and not step.arguments

        async with await make_client() as verifier:
            assert verifier.session_id != worker_id
            async with verifier.state_scope() as scope:
                receipt = await reverify(scope, artifact, retire_session=verifier.aclose)
                assert receipt.is_certified
            assert (await verifier.stat()).n_goals == 0
        return artifact

    artifact = asyncio.run(run())
    # Re-run the exported proof step at the exact exported statement, then
    # apply that proof at the original statement under its real prefix.
    statement = artifact.statement
    assert not statement["universe_levels"]
    (name,) = statement["local_names"]
    prefix, theorem = original.split("theorem certify_twice", 1)
    original_signature = theorem.split(":= by", 1)[0].rstrip()
    independent = init / "CheckOriginal.lean"
    independent.write_text(
        prefix + "set_option autoImplicit false\n"
        f"theorem checked{original_signature} := by\n"
        f"  have exported : {statement['expression']} := by\n"
        f"    intro {name}\n"
        f"    {artifact.steps[0].tactic}\n"
        "  exact exported n\n"
        "end PortableFixture\n",
        encoding="utf-8",
    )
    checked = subprocess.run(["lake", "env", "lean", str(independent)], cwd=init,
                             capture_output=True, text=True, timeout=45)
    assert checked.returncode == 0, checked.stdout + checked.stderr
    assert "declaration uses 'sorry'" not in checked.stdout + checked.stderr


@pytest.mark.pantograph_live
def test_pinned_putnam_admission_and_fresh_worker_replay(portable_env, tmp_path):
    putnam = os.environ.get("PANTOGRAPH_TEST_PUTNAMBENCH_ROOT")
    if not putnam:
        pytest.fail("Set PANTOGRAPH_TEST_PUTNAMBENCH_ROOT for the separate Mathlib gate.")
    env = replace(portable_env, imports=("Mathlib",))
    evidence = json.loads((FIXTURES / "putnam-evidence.json").read_text(encoding="utf-8"))
    manifest = FIXTURES / "putnam-selection.json"
    source = _configuration(Path(putnam), manifest, evidence["revision"], len(evidence["source_sha256"]))

    async def run():
        admitted = await _admit_with_evidence(source, env, tmp_path)
        report = json.loads(Path(admitted.provenance["report_file"]).read_text(encoding="utf-8"))
        expected = evidence["accepted"]
        assert report["scanned"] == len(evidence["source_sha256"])
        assert report["admitted"] == len(expected), report
        assert report["skipped"] == {}, report
        assert report["quarantined"] == {"input:unsupported-context": 1}, report
        rejected = report["examples"]["input:unsupported-context"]
        assert {
            entry["source"]["theorem"]: "input:unsupported-context" for entry in rejected
        } == evidence["rejected"]
        for entry in rejected:
            data = entry["source"]
            assert data["source_sha256"] == evidence["source_sha256"][data["theorem"]]
        assert {item.seed.source_dict["theorem"] for item in admitted.items} == set(expected), report

        async with await create_model_sexpr_client(env) as worker:
            for item in admitted.items:
                data = item.seed.source_dict
                theorem = data["theorem"]
                assert data["source_sha256"] == evidence["source_sha256"][theorem]
                helper = expected[theorem].get("absent_source_helper")
                if helper:
                    assert helper not in constants(item.seed.target)
                async with worker.state_scope() as scope:
                    _, _, _ = await materialize_seed(scope, item.seed)
            assert (await worker.stat()).n_goals == 0

    asyncio.run(run())
