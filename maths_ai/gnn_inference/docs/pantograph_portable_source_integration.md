# Portable source goals in MCTS

The application uses the REPL's existing source export contract. No application
substitution, text fallback, protocol change, or new runtime setting is needed.
Source admission reads a pinned file, captures its target and ordered locals,
checks the rendered statement, and admits the structured seed only if Lean
replays it. Workers and artifact reverification use the same seed with no
source-local declarations loaded.

## Release order and pin

Merge [Pantograph PR #5](https://github.com/123nol/Pantograph/pull/5) first.
The app's Docker default remains the current REPL until the exact upstream
merge revision is built and passes the native gates below. Do not use the PR
head or GitHub's provisional test-merge SHA as the production pin.

Once verified, update only `PANTOGRAPH_COMMIT` in `docker/Dockerfile`. Record
the full upstream merge SHA as `released_repl_commit` and the tested executable's
SHA-256 as `released_repl_sha256` in the
[portable-source lineage fixture](../tests/fixtures/pantograph/portable_source_export/source_manifest.json).
Refresh the Dockerfile hash in that fixture. The accepted-GNN REPL and both
client pins stay unchanged.

The async client's `companion_base()` and `verify_companion_sources()` refer to its
packaged reference build. Leave the existing `setup_sexpr_environment` reference
provisioning command in place. Use the deployed executable's commit and binary
digest for provenance, and its handshake with the installed client as the
compatibility check.

## Build the released REPL on JupyterHub

Use a separate clean checkout and the same Lean toolchain, compiled Mathlib
and imports already used by the deployment. Replace `REPL_SHA` with the
tested full merge SHA, and use a new checkout and publication path.

```bash
REPL_SHA='full-tested-upstream-merge-sha'
REPL_ROOT="$HOME/Pantograph-portable-source-$REPL_SHA"

git clone --no-checkout https://github.com/123nol/Pantograph.git "$REPL_ROOT"
git -C "$REPL_ROOT" checkout --detach "$REPL_SHA"
test "$(git -C "$REPL_ROOT" rev-parse HEAD)" = "$REPL_SHA"
(cd "$REPL_ROOT" && lake build repl)
REPL="$REPL_ROOT/.lake/build/bin/repl"
sha256sum "$REPL"
```

The test host must have the existing pinned client installed and the compiled
Mathlib Lake project available. Check out PutnamBench at
`8aaccf8c40e0db1e69a3c808166d9d09b0109703` in a clean checkout. Then run:

```bash
export PANTOGRAPH_TEST_REPL="$REPL"
export PANTOGRAPH_TEST_SOURCE_ROOT=/path/to/compiled/mathlib4
export PANTOGRAPH_TEST_PUTNAMBENCH_ROOT=/path/to/PutnamBench

python -m pytest -q --run-pantograph-live --run-portable-source-live \
  maths_ai/gnn_inference/tests/test_portable_source_export_live.py
python -m pytest -q --run-pantograph-live \
  maths_ai/gnn_inference/tests/test_pantograph_client_live.py \
  maths_ai/gnn_inference/tests/test_lean_source_evaluation.py
```

The Putnam gate compares exact source bytes, checks that the two previously
portable cases still pass, and requires admission and fresh-worker replay for
`putnam_1997_b5` and `putnam_2008_b6`. It requires the answer placeholder in
`putnam_1963_a3` to remain rejected. The independent Init fixture requires a
kernel-certified search, a proof trace, replay in a new REPL, and a separate
Lean check against the original source statement. Report a rendering or
replay failure with its diagnostic and exported expression to the REPL PR;
do not relax application validation to let it pass.

Build the MCTS Docker image using the normal [Docker instructions](../../../docker/DOCKER.md)
and rerun the native smoke test against that image's executable.

## Rebind a copy of the active deployment

Use the config and inventory that actually ran the previous benchmark.
Do not overwrite that deployment. If its inventory lacks environment
component evidence, pass the previous matching executable as
`--old-repl /path/to/previous/repl`.

```bash
python -m maths_ai.gnn_inference.scripts.rebind_source_aware_environment \
  --config /path/to/previous/rl.json \
  --repl "$REPL" \
  --output /persistent/path/portable-source-deployment
```

The existing migration command verifies library and import identity, checks
that checkpoint tensors are preserved, and publishes a new config and bundle.
Check the new config's `pantograph_repl`, run evaluation startup against the
new inventory, and retain both the previous deployment and the new backing
directory for rollback. Record the actual REPL commit and SHA-256 with the
admission and evaluation outputs.

For the ordinary proof-only comparison, use the same corrected 315-entry
selection on both executables. The earlier 402-entry set included 87 answer
placeholders. Hold weights, proposals, and budgets fixed. Report selected,
admitted, searched, and kernel-certified counts separately.
