"""Deterministic, fail-closed gate for job-application screening questions."""

from .consistency import ConsistencyFinding, check_profile_consistency, probe_url_status
from .gate import (
    CandidateProfile,
    GateDecision,
    assert_invariants,
    evaluate_question,
    tokenize_with_offsets,
)
from .ingest import QuestionNode, canonical_json, fetch_public_listing, normalize

__all__ = [
    "CandidateProfile",
    "ConsistencyFinding",
    "GateDecision",
    "QuestionNode",
    "assert_invariants",
    "canonical_json",
    "check_profile_consistency",
    "evaluate_question",
    "fetch_public_listing",
    "normalize",
    "probe_url_status",
    "tokenize_with_offsets",
]
