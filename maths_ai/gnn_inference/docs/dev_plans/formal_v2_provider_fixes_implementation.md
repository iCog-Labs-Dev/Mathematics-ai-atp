# Managed MCTS formal-v2 provider implementation plan

Status: provider implementation delivered on `fix/managed-mcts-provider`.
M1–M4 have focused regressions and native qualification; the provider environment
evidence in M6 is additive. Production receiver handoff and the joint lemma-use
gate remain separate. MCTS verified lemma reuse remains disabled.

Provider baseline: `Mathematics-ai-atp` main `dc98ed2`. Receiver interoperability
baseline: `persistent-atp` `2e6d5b2`. The normative specification is
`persistent-atp/docs/mathematics-ai-atp-formal-v2-provider-fixes-spec.md`, including
the dispatch, replay reservation and diagnostic clarifications from its review.

## Scope and invariants

- Deliver provider model identity, reproducible deployment, durable replay and
  bounded search diagnostics in separate changes with independently recorded gates.
- Preserve all nine pinned public formal-v2 schemas and their canonical hashes.
  Add fields only to internal IPC/storage or explicitly versioned artifacts.
- Preserve accepted-GNN behavior, existing replay POST callers, historical run
  identities and the separate search and verification allowances.
- The receiver keeps its default GNN selection. MCTS remains explicitly selected
  as `mcts-source-aware/puct`; MCTS verified lemma reuse remains disabled.
- Update source-lineage manifests by appending an adaptation stage. Do not rewrite
  historical manifest snapshots or bypass their verification.
- Use isolated test state and Compose projects. Deploying an implementation or
  modifying the running research service is a separate action from this plan.

## Delivery sequence

| Milestone | Depends on | Deliverable | Completion gate |
|---|---|---|---|
| M0: contracts and baselines | None | Regression fixtures and immutable acceptance inputs | Existing schema hashes and baseline test results recorded |
| M1: measured model identity | M0 | One measured descriptor and an executing-worker check | Model drift before dispatch issues zero search tactics |
| M2: reproducible network deployment | M0; M1 before qualification | Tracked configuration, pinned assets and shared-network instructions | Separate receiver container discovers and searches the fresh provider |
| M3: durable replay operations | M0; M1 before historical-model regression | Additive storage migration and GET/PUT operations | Lost receipt recovered after restart; one reservation and native execution |
| M4: bounded diagnostics | M0; M1 for attempt identity | Executor observations transported into the search-summary artifact | Native exhaustion and both interruption cases satisfy coverage limits |
| M5: integrated release qualification | M1–M4 | Evidence bundle and receiver handoff | Every selected gate reported separately against the built image |
| M6: lemma reuse qualification | M2, M3, M5 and receiver support | Reconstructible environment evidence and parent-use audit | Child replay, parent replay and actual-use positive/negative controls pass |

M1–M4 may be developed independently after their prerequisites. Qualify the
combined deployment only after they have been integrated. Standalone MCTS policy
predictions remain a separate optional proposal and are not a release gate here.

## M0: establish executable contracts

1. Record provider/receiver revisions, current nine schema hashes, package pins
   and clean baseline test results. Distinguish existing failures from new ones.
2. Add deterministic backend fixtures with checkpoint A/B, controlled queue and
   dispatch barriers, counted native verification calls and an executor event log.
3. Identify fault-injection points: before reservation commit, before dispatch,
   after dispatch, during terminal transaction and after receipt commit before
   HTTP response delivery. Process-death tests must actually restart the service
   against the same SQLite database, rather than only calling a recovery helper.
4. Define internal resolution records and the v1 `trial_observations` artifact
   structure from the spec. Keep them outside the pinned public request schemas.

## M1: bind identity at admission and execution

Code: `maths_ai/formal/{backends,service,deployments}.py` and
`maths_ai/api/{runtime_backend,runtime_supervisor,runtime_worker,service}.py`.

1. Resolve MCTS identity from the current generation's loaded checkpoint digest.
   Validate syntax and any configured expectation; missing provenance fails closed.
2. Reuse that resolution for capability advertisement, admission, persisted run
   model data and effective profile hashes. Keep the configured registry hash
   separate, and leave historical model records immutable.
3. Carry the admitted digest in formal internal operations. Validate generation
   at IPC dispatch and digest against the loaded policy inside the executing
   runtime immediately before model-dependent work. Check source-admission and
   prove paths; a check made only before queue insertion is insufficient.
4. Classify mismatch as a typed deployment/model error before tactics. A new
   generation with the same digest may execute; a different digest may not execute
   the old run. Fresh admissions can select a newly valid model.
5. Keep certificate replay independent of the producing checkpoint. Verify a
   retained A certificate under a valid B runtime with unchanged Lean/source
   bindings, while the old run continues reporting A.

Validation: formal API and lifecycle fixtures; queue/retry replacement barriers;
malformed provenance; configured A/B mismatch without caller assertion; independent
model/environment changes; historical evidence and accepted-GNN controls.

## M2: ship a clean-checkout deployment

Code: tracked Compose configuration, `docker/Dockerfile`, `docker/config/`,
`docker/entrypoint.sh` as needed, and deployment documentation.

1. Pin the release revision, manifest checksum and matched artifacts. Initial
   qualification can use v1.0.3 at Hugging Face commit
   `1a48c749c9b2ec4b0f20d087998569243198db92`, manifest SHA-256
   `bafeb8c930ac1d6837e12afc5dc3f06ccfc589bc3efaa9c7605028cdc04e1223`.
   Verify all files and serving bindings through the existing downloader.
2. Build from tracked source and pinned dependencies. Do not require the local
   `persistent-atp/provider:local` image or generated untracked configuration.
   Compare the complete compiled library against the release inventory; resolve
   build-layout differences without weakening environment verification.
3. Explicitly mount/select the formal deployment registry, artifact/configuration
   inputs and persistent state. A formal qualification probe requires readiness
   plus the expected available capabilities, not just process liveness.
4. Propose external network `mathematics-ai-formal` with provider alias
   `mathematics-ai-atp`. Container URL: `http://mathematics-ai-atp:8000`; host URL:
   `http://127.0.0.1:8000`. Document network creation and optional network-name
   override. Keep host publication on loopback. Agree these names with the
   receiver change before release.
5. In a separate receiver change, attach both `binding-init` and `receiver` to
   the network and select the same URL, deployment and profile. Preserve GNN as
   the receiver default.

Validation: clean build, empty-volume startup, receiver-container handshake and
bounded aligned source search, absent registry/checkpoint negative controls, and
container recreation with settled run/artifact retrieval. Retain the exact image,
configuration, assets, request, terminal result and receiver export identities.

## M3: implement durable replay reservation and recovery

Code: `maths_ai/formal/{routes,service,store}.py` and formal API/storage tests.
Use the receiver's `replay-receipts-v1.patch` as a reference to adapt and extend.

1. Add a migration for operation identity, canonical request, effective allowance,
   backend/environment resolution, lifecycle, charge certainty and saved receipt.
   Keep the existing public envelope exactly compatible with the receiver.
2. Validate the request-derived ID before work. Resolve and durably reserve the
   effective verification ceilings once. GET is read-only; valid unseen IDs
   return `not-started` without allocating a reservation.
3. Permit only one owner to transition the operation from `preparing` to the
   durable `running` dispatch marker. Duplicate PUTs observe existing work.
4. Recover undispatched preparation with its original reservation. Never enlarge
   its allowance when registry limits increase. Refuse dispatch when current
   policy cannot honor that reservation or when environment bindings differ.
5. For interrupted dispatched operations, retain `unknown` and the full effective
   conservative verification charge. Do not refund or launch replacement work.
6. Atomically settle one reservation, replay history and receipt. Preserve
   verified, rejected and inconclusive verdicts and legacy POST behavior.

Validation: concurrent identical PUTs; ID/body conflict; pre-dispatch restart with
increased/decreased ceilings; changed environment; process death after dispatch;
unknown costs; settlement rollback; response loss after commit; repeat GET/PUT;
old-database migration; accepted-GNN and existing receiver receipt validators.
Assert native-call counts, reservation counts, saved allowances and charge certainty.

## M4: export bounded, non-authoritative trial observations

Code: search tactic issuance/retained executor, `joint_inference.py`,
`rl_live_collection.py`, `search_results.py`, `api/runtime_backend.py`,
`formal/backends.py::mcts_outcome`, and the search-summary artifact writer.

1. Observe existing command issuance/results without additional Lean trials.
   Scope ordinals and any references to the physical attempt and runtime operation.
2. Implement the specified `trial_observations` v1 object and deterministic
   outcome-representative selection. Retain at most 16 examples and cap the entire
   canonical UTF-8 object at 32 KiB, including metadata and JSON escaping.
3. Preserve command hashes and explicit text/diagnostic clipping. Separate issued
   commands from policy proposal counters; nullable counts/references stay unknown.
4. Carry the bounded section through worker results and `mcts_outcome` into the
   immutable search-summary. Preserve existing aggregates and avoid `report`.
5. Transfer a partial, operation-bound snapshot before cooperative cleanup
   acknowledgement. After process death, retain only snapshots already delivered;
   otherwise report unavailable capture. Do not reconstruct observations by replay.
6. Add a separate receiver parser/rendering change to consume the new section.
   Until then, the pinned receiver must continue accepting the aggregate fields.

Validation: deterministic accepted/rejected executor log; all outcome classes;
both caps and multibyte/escaped text; stable selection and coverage arithmetic;
cooperative cancellation; hard death before/after snapshot delivery; native source
step exhaustion; actual pinned receiver aggregate-parser compatibility.

## M5–M6: qualify and hand off

- Run focused provider and receiver regressions, then the relevant broader suites.
  Reproduce unexpected failures on the baseline before classifying them.
- Retain separate gate results for identity drift, fresh-network deployment,
  managed exhaustion/export, successful source proof plus independent replay,
  replay fault recovery and bounded diagnostics. A resource obstruction does not
  qualify proof success; a reference-receiver test does not qualify production
  receiver operation. Record skipped/unavailable gates explicitly.
- For lemma reuse, inventory existing evidence first. Publish additive versioned
  environment artifacts when possible. An actual identity-recipe/input change
  requires a distinct binding and explicit migration, preserving historical runs.
- Qualify a replayed child and a parent that uses it through the receiver's own
  independent actual-use audit. Include unused-child, source-drift and
  environment-drift negatives. Enable MCTS reuse only in a separate coordinated
  change after those gates pass.

Release evidence includes commits and image IDs, all configuration/asset digests,
readiness/capabilities, network connectivity, source requests/results, immutable
summaries, receiver exports and replay fault receipts with execution/charge counts.

## Implementation record — 2026-11-30

- M1: capabilities, admission and saved profile hashes resolve the loaded
  checkpoint. Per-attempt adapters pin it through queued source elaboration and
  search; the executing worker checks it before dispatch. Tests cover missing and
  malformed identity, drift, same-model replacement, retry, fresh admission and
  historical certificate replay under another checkpoint.
- M2: `compose.formal-mcts.yaml` selects a pinned registry and verified v1.0.3
  release, persists state and joins an explicit external network. Its image builds
  the native stack from tracked sources. Formal health requires compatible schemas
  and an available measured deployment. See `docker/FORMAL_MCTS.md`.
- M3: additive replay-operation storage pins effective allowances and persists
  the dispatch marker/charge before native work. Receipt, history and charge settle
  atomically. GET/PUT survive restart; dispatched uncertainty cannot run again.
  Fault tests cover process death, response loss, transaction rollback, changed
  limits/environment, old databases, duplicates and unknown costs. POST remains.
- M4: executor observations include initialization, exploration and combination
  replay, with bounded streaming selection and full-object byte accounting.
  Cooperative cancellation transports an attempt-bound partial snapshot before
  cleanup acknowledgement. Forced loss preserves only delivered evidence; cleanup
  timeouts cannot claim complete coverage. The pinned receiver still reads the
  unchanged aggregates.
- M6 provider evidence: summaries reference a content-addressed environment
  description containing the original formal manifest, complete compiled
  component inventories, exact toolchain/Lake input text and pinned release
  reference. The native inventory contains 4,765 modules and matches the release.
  The public environment hash recipe and nine schemas are unchanged.

Validation includes 136 passing formal/backend/configuration tests (14 opt-in
native tests skipped), 89 passing search/collection/lineage tests and seven passing
diagnostics tests. Earlier short-deadline failures passed targeted reruns and the
final broader suite. Native acceptance separately exercised a two-step source
exhaustion and a source proof with verified durable independent replay using the
actual receiver client. A separate receiver container used the shared alias;
provider recreation retained identical receipts/results/artifacts and one replay
history entry per operation. Missing checkpoint/registry and unavailable formal
deployment controls fail closed.

Local acceptance artifacts and SQLite exports are retained under
`runs/managed-mcts-provider/`. They qualify provider behavior and HTTP-client
interoperability. They do not qualify a production managed search-to-research
handoff, a graph research-packet export, or the joint child/parent actual-use audit.
Those receiver gates remain outstanding; verified MCTS lemma reuse stays disabled.
