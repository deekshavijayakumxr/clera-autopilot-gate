"""Cross-field profile checks. Pure unless a URL status function is injected."""

from __future__ import annotations

import http.client
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from .gate import CandidateProfile


@dataclass(frozen=True)
class ConsistencyFinding:
    rule_id: str
    severity: Literal["WARN", "BLOCK"]
    reason: str


def probe_url_status(url: str, timeout: float = 3.0) -> int | None:
    """HEAD request. Returns the HTTP status, or None if there was no response."""
    if not url.lower().startswith(("http://", "https://")):
        return None
    try:
        request = urllib.request.Request(
            url, method="HEAD", headers={"User-Agent": "clera-autopilot-gate/1.0"})
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status
    except urllib.error.HTTPError as exc:
        return exc.code
    except (OSError, ValueError, http.client.HTTPException):
        return None


def check_profile_consistency(
    profile: CandidateProfile,
    current_year: int,
    url_status_fn: Callable[[str], int | None] | None = None,
) -> list[ConsistencyFinding]:
    findings: list[ConsistencyFinding] = []

    def add(rule_id: str, severity: Literal["WARN", "BLOCK"], reason: str) -> None:
        findings.append(ConsistencyFinding(rule_id, severity, reason))

    yoe, grad = profile.claimed_full_time_yoe, profile.graduation_year
    if yoe is not None and grad is not None and yoe > max(0, current_year - grad) + 0.5:
        add("CONSIST_YOE_EXCEEDS_GRAD", "BLOCK",
            f"{yoe} years claimed; graduated {grad}, current year {current_year}")

    overlap = profile.authorized_countries & profile.needs_sponsorship_in
    if overlap:
        add("CONSIST_TEMP_WORK_AUTH_SPONSORSHIP", "WARN",
            f"authorized and needs sponsorship in {sorted(overlap)}; expected for OPT/CPT")

    country = profile.declared_country
    if country and country not in profile.authorized_countries | profile.citizenships:
        add("CONSIST_DECLARED_COUNTRY_MISMATCH", "WARN",
            f"declared country {country} is in neither authorizations nor citizenships")

    if url_status_fn is not None and profile.github_url:
        try:
            status = url_status_fn(profile.github_url)
        except TimeoutError:
            status = None
        if status == 404:
            add("CONSIST_GITHUB_404", "BLOCK", "GitHub URL returns 404")
        elif status is None or status >= 500:
            add("CONSIST_GITHUB_UNREACHABLE", "WARN", f"GitHub URL not verified: {status}")
    return findings
