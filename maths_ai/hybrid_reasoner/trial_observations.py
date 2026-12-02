"""Bounded diagnostics for proposal validation and issued Lean trials."""

from __future__ import annotations

import asyncio
import hashlib
import json
from collections import Counter
from contextvars import ContextVar

from pantograph_async import PantographResourceError, PantographTacticRejected

from maths_ai.data_models.tactic_commands import InvalidTacticCommand, TacticInput, checked_tactic_command

FORMAT = "maths-ai-mcts-trial-observations-v1"
MAX_EXAMPLES = 16
MAX_BYTES = 32768
current: ContextVar["TrialObservations | None"] = ContextVar("trial_observations", default=None)


def canonical_bytes(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def _excerpt(value, limit=1024):
    if value is None:
        return None, False
    raw = value.encode("utf-8")
    if len(raw) <= limit:
        return value, False
    return raw[:limit].decode("utf-8", errors="ignore"), True


def unavailable():
    return TrialObservations().snapshot(capture="unavailable", interrupted=True)


def render_proposal(tactic: TacticInput) -> str | None:
    """Check this proposal at its dispatch or decoder boundary, counting each rejected draw."""
    try:
        return checked_tactic_command(tactic)
    except InvalidTacticCommand as exc:
        observer = current.get()
        if observer is not None:
            observer.reject_proposal(exc)
        return None


class TrialObservations:
    """Keep outcome representatives, then earliest commands, without a full log.

    Text is clipped on arrival; the retained sample and every exported object
    satisfy both limits. Only issuance advances the trial ordinal.
    """

    def __init__(self):
        self.issued = 0
        self.examples = []
        self.interrupted = False
        self.proposed_total = None
        self.validation_rejections: Counter[tuple[str, str]] = Counter()
        self.rejection_examples = []

    def reject_proposal(self, error: InvalidTacticCommand):
        self.validation_rejections[error.tactic, error.reason] += 1
        if len(self.rejection_examples) < MAX_EXAMPLES:
            self.rejection_examples.append({"tactic": error.tactic, "reason": error.reason})

    @staticmethod
    def _select(records):
        ordered = sorted(records, key=lambda r: r["ordinal"])
        representatives = {}
        for record in ordered:
            representatives.setdefault(record["outcome"], record["ordinal"])
        chosen = set(representatives.values())
        for record in ordered:
            if len(chosen) == MAX_EXAMPLES:
                break
            chosen.add(record["ordinal"])
        return [record for record in ordered if record["ordinal"] in chosen]

    def begin(self, command, *, phase, source_ref=None):
        self.issued += 1
        text, clipped = _excerpt(command)
        record = {
            "ordinal": self.issued, "phase": phase, "source_ref": source_ref,
            "command": text,
            "command_sha256": "sha256:" + hashlib.sha256(command.encode("utf-8")).hexdigest(),
            "command_clipped": clipped, "outcome": "unknown",
            "produced_goal_count": None, "child_refs": None,
            "diagnostic": None, "diagnostic_clipped": False,
        }
        # The caller holds this bounded in-flight observation until its result
        # (including cancellation/unknown failure) is finalized. A temporary
        # unknown outcome must not evict an earlier finalized representative.
        return record

    def _retain(self, record):
        self.examples = self._select([r for r in self.examples if r["ordinal"] != record["ordinal"]] + [record])
        # Cap the complete object, including escaped text and coverage metadata.
        self.examples = self.snapshot()["examples"]

    def finish(self, record, outcome, *, count=None, child_refs=None, diagnostic=None):
        text, clipped = _excerpt(diagnostic)
        record = {**record, "outcome": outcome, "produced_goal_count": count,
                  "child_refs": child_refs, "diagnostic": text, "diagnostic_clipped": clipped}
        self.interrupted |= outcome == "interrupted"
        self._retain(record)

    def snapshot(self, *, capture="complete", interrupted=False):
        examples = [dict(record) for record in self.examples] if capture != "unavailable" else []
        issued = self.issued if capture != "unavailable" else None
        # Keys come from the renderer's finite set of tactic argument rules.
        # Repeated draws are accounted for even when the Lean sample is full.
        validation = None if issued is None else {
            "total": self.validation_rejections.total(),
            "by_tactic": [{"tactic": tactic, "reason": reason, "count": count}
                          for (tactic, reason), count in sorted(self.validation_rejections.items())],
            "examples": [dict(row) for row in self.rejection_examples],
            "omitted": self.validation_rejections.total() - len(self.rejection_examples),
        }
        while True:
            result = {
                "format": FORMAT, "selection": "first-per-outcome-then-earliest-v1",
                "limits": {"max_examples": MAX_EXAMPLES, "max_serialized_bytes": MAX_BYTES},
                "coverage": {"capture": capture, "issued_total": issued,
                    "included": len(examples), "omitted": None if issued is None else issued - len(examples),
                    "interrupted": interrupted or self.interrupted,
                    "clipped": sum(r["command_clipped"] or r["diagnostic_clipped"] for r in examples),
                    "proposed_total": self.proposed_total, "validation_rejections": validation},
                "examples": examples,
            }
            if len(canonical_bytes(result)) <= MAX_BYTES:
                return result
            # Clip all selected text deterministically before dropping records.
            changed = False
            for record in examples:
                for name in ("command", "diagnostic"):
                    text = record[name]
                    if text is not None and len(text.encode("utf-8")) > 64:
                        record[name], _ = _excerpt(text, max(64, len(text.encode("utf-8")) // 2))
                        record[name + "_clipped"] = True
                        changed = True
            if not changed:
                # Drop latest non-representatives first.
                first = {}
                for record in examples:
                    first.setdefault(record["outcome"], record["ordinal"])
                removable = [r for r in examples if r["ordinal"] not in first.values()]
                examples.remove((removable or examples)[-1])


async def observed_apply(scope, state, command, *, phase, source_ref=None, **kwargs):
    """Observe one existing call; issue no additional commands or inspections."""
    observer = current.get()
    record = None if observer is None else observer.begin(command, phase=phase, source_ref=source_ref)
    try:
        result = await scope.apply_tactic(state, command, **kwargs)
    except BaseException as exc:
        if observer is not None:
            outcome = ("interrupted" if isinstance(exc, asyncio.CancelledError) else
                       "rejected" if isinstance(exc, PantographTacticRejected) else
                       "resource-failure" if isinstance(exc, PantographResourceError) else "unknown")
            observer.finish(record, outcome, diagnostic=str(exc) or None)
        raise
    if observer is not None:
        transition = getattr(result, "transition", None)
        names = None if transition is None else [*transition.direct, *transition.extra]
        observer.finish(record, "accepted", count=None if names is None else len(names))
    return result
