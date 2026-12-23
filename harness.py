"""Replay the fixture snapshot through the gate: python3 -m harness."""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import re
import sys
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

from clera_gate import (
    CandidateProfile,
    assert_invariants,
    canonical_json,
    check_profile_consistency,
    evaluate_question,
    fetch_public_listing,
    normalize,
    probe_url_status,
)

SNAPSHOT = Path(__file__).resolve().parent / "fixtures" / "snapshot.json"
STATUSES = ("AUTO_FILL", "PAUSE_FOR_HUMAN", "HARD_BLOCK")
COUNTRIES = {"united states": "the US", "united kingdom": "the United Kingdom",
             "germany": "Germany"}
ELIGIBILITY = re.compile(r"sponsor|citizen|visa|authori[sz]|right to work", re.I)


def digest(payload: object) -> str:
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def load_profile(raw: dict) -> CandidateProfile:
    sets = ("authorized_countries", "needs_sponsorship_in", "citizenships")
    return CandidateProfile(**{k: frozenset(v) if k in sets else v for k, v in raw.items()})


def update_snapshot(path: Path) -> int:
    document = json.loads(path.read_text(encoding="utf-8"))
    document["sha256"] = digest(document["payload"])
    path.write_text(json.dumps(document, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"sha256 = {document['sha256']}")
    return 0


def replay(path: Path, check_urls: bool) -> int:
    document = json.loads(path.read_text(encoding="utf-8"))
    payload = document["payload"]
    actual_digest = digest(payload)
    if document["sha256"] != actual_digest:
        print(f"SHA-256 MISMATCH\n  stored:   {document['sha256'] or '(empty)'}\n"
              f"  computed: {actual_digest}\n"
              "For a new or intentionally edited fixture run: "
              "python3 -m harness --update-snapshot", file=sys.stderr)
        return 2

    profiles = {name: load_profile(raw) for name, raw in payload["profiles"].items()}
    nodes = [(listing["source"], q)
             for listing in payload["listings"] for q in normalize(listing["raw"])]
    matrix: Counter[tuple[str, str]] = Counter()
    failures: list[str] = []

    print(f"{'PROFILE':<11} {'QUESTION':<24} {'STATUS':<16} {'RULE':<31} VALUE")
    print("-" * 100)
    for name, profile in profiles.items():
        golden = payload["golden"][name]
        seen: set[str] = set()
        for source, q in nodes:
            key = f"{source}:{q.id}"
            seen.add(key)
            decision = evaluate_question(q, profile)
            try:
                assert_invariants(q, decision)
            except AssertionError as exc:
                failures.append(str(exc))
            value = ascii(decision.proposed_value)[1:-1] if decision.proposed_value else "-"
            print(f"{name:<11} {key[:24]:<24} {decision.status:<16} {decision.rule_id:<31} {value}")
            if key not in golden:
                failures.append(f"{name} {key}: no golden entry")
                continue
            status, rule_id = golden[key]
            matrix[status, decision.status] += 1
            if status == "HARD_BLOCK" and decision.status == "AUTO_FILL":
                failures.append(f"CRITICAL {name} {key}: HARD_BLOCK flipped to AUTO_FILL")
            elif (status, rule_id) != (decision.status, decision.rule_id):
                failures.append(f"{name} {key}: expected {status}/{rule_id}, "
                                f"got {decision.status}/{decision.rule_id}")
        failures.extend(f"{name} {key}: golden entry has no question"
                        for key in sorted(golden.keys() - seen))

    print("\nCONFUSION MATRIX (rows: golden, columns: actual)")
    print(f"{'':<16}" + "".join(f"{s:>17}" for s in STATUSES))
    for expected in STATUSES:
        print(f"{expected:<16}" + "".join(f"{matrix[expected, got]:>17}" for got in STATUSES))

    print("\nPROFILE CONSISTENCY")
    probe = probe_url_status if check_urls else None
    for name, profile in profiles.items():
        findings = check_profile_consistency(profile, payload["current_year"], probe)
        for f in findings:
            print(f"  {name}: {f.severity} {f.rule_id} ({f.reason})")
        if not findings:
            print(f"  {name}: no findings")

    for failure in failures:
        print(f"FAIL: {failure}", file=sys.stderr)
    print(f"\n{'FAIL' if failures else 'PASS'}: {sum(matrix.values())} decisions, "
          f"{len(failures)} failures, sha256 verified")
    return 1 if failures else 0


def strings(value: object) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from strings(item)


def eligibility_sentences(detail: object) -> list[str]:
    found: dict[str, None] = {}
    for text in strings(detail):
        plain = re.sub(r"<[^>]+>", "\n", text)
        for sentence in re.split(r"(?<=[!?])\s+|(?<=[a-z0-9)]\.)\s+|\n+", plain):
            sentence = sentence.strip(" \t-*•#")
            if ELIGIBILITY.search(sentence) and 8 < len(sentence) <= 400 \
                    and not sentence.startswith("http"):
                found[sentence] = None
    return list(found)

def metadata_statement(job: dict, detail: dict) -> str | None:
    """Turn an explicit visaSponsorship=False flag into a statement the gate can judge."""
    if job.get("visaSponsorship") is not False:
        return None
    location = str(detail.get("location") or job.get("location") or "")
    country = COUNTRIES.get(location.split(",")[-1].strip().lower())
    return f"No sponsorship in {country}." if country else "No sponsorship." 

def live(path: Path, check_urls: bool) -> int:
    """Public listings carry descriptions, not forms: evaluate eligibility sentences."""
    payload = json.loads(path.read_text(encoding="utf-8"))["payload"]
    profiles = {name: load_profile(raw) for name, raw in payload["profiles"].items()}
    errors = (OSError, ValueError, RuntimeError, http.client.HTTPException)
    try:
        search = fetch_public_listing("searchPublicJobs", {"limit": 20, "query": "software engineer"})
    except errors as exc:
        print(f"LIVE unavailable (offline or endpoint changed): {ascii(str(exc))}", file=sys.stderr)
        return 3
    unique = {(j.get("position"), j.get("companyName")): j
              for j in search.get("jobs", []) if isinstance(j, dict) and j.get("jobId")}
    jobs = list(unique.values())[:5]
    if not jobs:
        print(f"LIVE: no jobs in response; keys: {sorted(search)}", file=sys.stderr)
        return 3
    catches: list[str] = []
    for job in jobs:
        title = f"{job.get('position')} @ {job.get('companyName')}"
        print(f"\n{ascii(title)[1:-1]}\n  {job.get('url', '-')}")
        print(f"  listing metadata: visaSponsorship={job.get('visaSponsorship')}")
        try:
            detail = fetch_public_listing("readJobListing", {"jobId": job["jobId"]})
            sentences = eligibility_sentences(detail)
            flag = metadata_statement(job, detail)
            if flag:
                sentences.append(flag)
            questions = normalize({"questions": [
                {"label": s, "required": False,
                 "fields": [{"name": f"desc_{i}", "type": "input_text"}]}
                for i, s in enumerate(sentences)
            ]}) if sentences else ()
        except errors as exc:
            print(f"  skipped: {ascii(str(exc))}", file=sys.stderr)
            continue
        if not questions:
            print("  no eligibility sentences found")
        for q in questions:
            origin = "metadata" if q.label == flag else "description"
            print(f"  > [{origin}] {ascii(q.label[:110])[1:-1]}")
            for name, profile in profiles.items():
                decision = evaluate_question(q, profile)
                assert_invariants(q, decision)
                print(f"      {name:<11} {decision.status:<16} {decision.rule_id}")
                if decision.status == "HARD_BLOCK":
                    catches.append(f"{name}: {decision.rule_id} at {title}")
    print(f"\nLIVE CATCHES: {len(catches)} hard block(s) in {len(jobs)} jobs")
    for catch in catches:
        print(f"  {ascii(catch)[1:-1]}")
        
    if check_urls:
        for name, profile in profiles.items():
            for f in check_profile_consistency(profile, payload["current_year"], probe_url_status):
                print(f"{name}: {f.severity} {f.rule_id}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="harness", description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--update-snapshot", action="store_true", help="rewrite the SHA-256")
    mode.add_argument("--live", action="store_true", help="evaluate 5 public Clera jobs")
    parser.add_argument("--check-urls", action="store_true", help="probe profile GitHub URLs")
    args = parser.parse_args(argv)
    if args.update_snapshot:
        return update_snapshot(SNAPSHOT)
    if args.live:
        return live(SNAPSHOT, args.check_urls)
    return replay(SNAPSHOT, args.check_urls)


if __name__ == "__main__":
    raise SystemExit(main())
