# Managed MCTS formal provider

Build from this checkout with `compose.formal-mcts.yaml`. This deployment uses
the pinned client/companion REPL and Mathlib in `docker/Dockerfile`; it does not
depend on a local persistent-atp image. It publishes only on host loopback and
stores runs, replay reservations and immutable artifacts in its project-scoped
`formal-state` volume. Retain this volume across container recreation.

## Download and start

From an installed checkout (Python environment from `uv sync --frozen --extra cpu`):

```sh
python -m maths_ai.gnn_inference.scripts.fetch_mcts_deployment \
  --repo iCogLabs-Dev/Lean-Proof-Search-Checkpoints \
  --revision 1a48c749c9b2ec4b0f20d087998569243198db92 \
  --version v1.0.3 \
  --manifest-sha256 bafeb8c930ac1d6837e12afc5dc3f06ccfc589bc3efaa9c7605028cdc04e1223 \
  --output ./artifacts/mcts-v1.0.3
export MATHS_AI_MCTS_RELEASE="$PWD/artifacts/mcts-v1.0.3"
docker network create mathematics-ai-formal
docker compose -p managed-mcts -f compose.formal-mcts.yaml up -d --build --wait
```

Create the external network once; reuse it if it already exists. Override its
name with `MATHS_AI_FORMAL_NETWORK` on both provider and receiver when isolating
acceptance tests. Choose an unused `MATHS_AI_API_PORT` (for example `18000`) when
another provider already runs on port 8000. Use a separate project and network
to avoid multiple providers sharing the `mathematics-ai-atp` alias.

Keep the downloader's hidden sibling backing directory: its output is a relative
symlink. The downloader verifies every serving file and the paired model/retrieval
bindings. Startup rechecks the pinned manifest and all file hashes. Native startup
also checks the complete compiled library inventory and companion REPL identity;
an environment mismatch prevents readiness. Missing bind directories do not get
silently created. The image moves the cache command's three CLI oleans outside
the library tree to match the release inventory; other differences still fail.

The explicit registry is `docker/formal-mcts/formal_deployments.json`. Its expected
checkpoint is `sha256:9f7909d7e4c6c023c970dd88d4b6c4d1a3e3bed00ad8d5a362d0ae0f1a6c337f`.
Capabilities and run/profile identities use the executing runtime's measured
checkpoint. A queued operation rechecks that digest immediately before native
source admission or search. Historical certificate verification remains tied to
its Lean/source bindings and does not require the producing checkpoint.

Health requires `/ready` plus the nine formal schema hashes and an available
`mcts-source-aware/puct` deployment with a measured model/environment binding.
Inspect `/formal-capabilities` at `http://127.0.0.1:8000` from the host.

## Receiver attachment

Attach **both** `binding-init` and `receiver` to the same external network and
select `http://mathematics-ai-atp:8000`, deployment `mcts-source-aware`, profile
`puct`, backend `mcts-actor-critic`. The receiver configuration change belongs in
its own repository; keep its default GNN configuration. For example, merge these
network additions with the receiver's existing Compose services:

```yaml
services:
  binding-init:
    networks: [default, formal]
  receiver:
    networks: [default, formal]
networks:
  formal:
    external: true
    name: ${MATHS_AI_FORMAL_NETWORK:-mathematics-ai-formal}
```

The receiver should pin the advertised profile, model and environment identities
for each managed run. A host gateway URL is unnecessary on this shared network.

## Replay and diagnostics

Replay operations use `PUT /formal-replays/{sha256-of-canonical-request}` and
read-only `GET` on that URL. The unchanged replay request includes its original
budget. An unseen ID returns `not-started` without allocating work. Once dispatched,
an uncertain operation becomes `unknown` and retains its full effective charge;
repeating PUT never runs it again. Completed operations return the saved receipt
after restart. Legacy `POST /formal-replay` remains available.

MCTS summaries add `trial_observations` with format
`maths-ai-mcts-trial-observations-v1`. It contains at most 16 sampled issued commands
and 32768 canonical UTF-8 JSON bytes, including metadata. Clipped text is an excerpt;
its command hash covers the original bytes. `coverage.clipped` counts examples with
clipped text, while unknown counts/references remain null. Cooperative cancellation
transfers partial evidence before cleanup acknowledgement. Forced process loss
retains only an already delivered operation-bound snapshot, otherwise unavailable
capture. Observations never establish a proof or replay tactics to fill gaps.

MCTS verified lemma reuse remains disabled until the receiver's independent child
replay and parent actual-use audit pass. A search exhaustion result alone does not
qualify proof or lemma reuse. See the implementation plan for separate release gates.

Each native summary also references `environment_evidence_hash`: an additive
content-addressed description of the original formal environment manifest,
complete compiled inventories, exact toolchain/Lake input text and pinned release
reference. Consumers can reconstruct the input hashes without container-local
paths. This description preserves the existing environment hash recipe.
