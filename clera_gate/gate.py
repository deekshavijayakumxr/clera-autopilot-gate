"""Two-pass, fail-closed decision gate. Pure functions, no I/O.

Pass 2 rules use closed vocabularies: a question is answered only when every
token outside the jurisdiction phrase is known to the rule. An extra "not",
"unable", "and" or unfamiliar noun therefore pauses instead of being ignored.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from .ingest import QuestionNode

Status = Literal["AUTO_FILL", "PAUSE_FOR_HUMAN", "HARD_BLOCK"]
ConfidenceTier = Literal["EXACT_SCHEMA", "DETERMINISTIC_RULE", "FAIL_CLOSED"]
Token = tuple[str, int, int]


@dataclass(frozen=True)
class CandidateProfile:
    email: str | None
    github_url: str | None
    authorized_countries: frozenset[str]
    needs_sponsorship_in: frozenset[str]
    citizenships: frozenset[str]
    graduation_year: int | None
    claimed_full_time_yoe: float | None
    declared_country: str | None


@dataclass(frozen=True)
class GateDecision:
    status: Status
    rule_id: str
    matched_span: tuple[int, int]
    confidence_tier: ConfidenceTier
    reason: str
    proposed_value: str | None = None


_TOKEN_RE = re.compile(r"(?:[A-Za-z]\.){2,}|[^\W_]+(?:['’][^\W\d_]+)*")
_CONTRACTIONS = {
    "won't": ("will", "not"), "can't": ("can", "not"), "don't": ("do", "not"),
    "doesn't": ("does", "not"), "didn't": ("did", "not"), "isn't": ("is", "not"),
    "aren't": ("are", "not"), "i'm": ("i", "am"), "you're": ("you", "are"),
}


def tokenize_with_offsets(text: str) -> list[tuple[str, int, int]]:
    """Lowercase tokens with offsets into the original, unexpanded text."""
    tokens: list[Token] = []
    for match in _TOKEN_RE.finditer(text):
        word = match.group().lower().replace("’", "'")
        if word.count(".") >= 2:
            word = word.replace(".", "")
        for part in _CONTRACTIONS.get(word, (word,)):
            tokens.append((part, match.start(), match.end()))
    return tokens


_SPONSOR = {"sponsor", "sponsors", "sponsored", "sponsoring", "sponsorship"}
_AUTH = {"authorized", "authorised", "authorization", "authorisation", "eligible"}
_CITIZEN = {"citizen", "citizens", "citizenship"}
_NEED = {"require", "need"}
_DEMONYMS = {"american": "US", "british": "UK", "german": "DE"}

_UNAVAILABLE = (
    ("unable", "to", "sponsor"), ("can", "not", "sponsor"), ("cannot", "sponsor"),
    ("will", "not", "sponsor"), ("no", "sponsorship"), ("no", "visa", "sponsorship"),
)

_WITHOUT_VOCAB = _SPONSOR | _AUTH | _NEED | frozenset(
    "are you currently legally to work in the without visa a an any for of "
    "employment requiring needing now or future".split()
)
_NEED_VOCAB = _SPONSOR | _NEED | frozenset(
    "will do would you now currently legally or in the future at any time point a an to "
    "for of us company employment work visa status immigration authorization "
    "eg h 1b".split()
)
_CITIZEN_VOCAB = _CITIZEN | frozenset("are you currently a an of the do hold have".split())

# A bracketed list of example visa types adds no polarity, so it can be ignored.
# Any other bracket content is still read by the rules.
_VISA_EXAMPLES = re.compile(
    r"\(\s*(?:e\.?g\.?|incl(?:\.|uding)|such as|for example)[,:]?"
    r"(?:\s*but not limited to[,:]?)?\s*"
    r"(?:(?:H-?1-?B|[FJLO]-?1|E-?3|TN|STEM|OPT|CPT|visas?|status|etc\.?|or|and)\b[\s,./]*)+\)",
    re.IGNORECASE,
)
def _jurisdictions(label: str, tokens: list[Token], demonyms: bool) -> tuple[set[str], set[int]]:
    """Return country codes found and the token indexes that named them."""
    words = [t[0] for t in tokens]
    all_caps = label.isupper()
    codes: set[str] = set()
    used: set[int] = set()

    def take(code: str, start: int, length: int) -> None:
        codes.add(code)
        used.update(range(start, start + length))

    for i, (word, start, end) in enumerate(tokens):
        raw = label[start:end]
        if words[i:i + 4] == ["united", "states", "of", "america"]:
            take("US", i, 4)
        elif words[i:i + 2] == ["united", "states"]:
            take("US", i, 2)
        elif words[i:i + 2] == ["united", "kingdom"]:
            take("UK", i, 2)
        elif word == "usa" or (word == "us" and "." in raw):
            take("US", i, 1)
        elif word == "us" and raw == "US" and (not all_caps or words[i - 1:i] == ["the"]):
            take("US", i, 1)  # lowercase "us" is the pronoun and never matches
        elif word == "uk":
            take("UK", i, 1)
        elif word == "germany":
            take("DE", i, 1)
        elif demonyms and word in _DEMONYMS:
            take(_DEMONYMS[word], i, 1)
    return codes, used

# Requirement statements are matched with jurisdiction phrases replaced by "C".
# Anything hedged, negated or offering an alternative stays unmatched.
_HEDGES = frozenset(
    "not no or preferred prefer preferably desired optional unless if either may "
    "might some certain except but equivalent waived".split()
)
_REQUIREMENT = re.compile(
    r"(?:(?:a|an) )?C citizenship(?: and [a-z0-9 ]+?)?(?: is| are)?(?: strictly)? required"
    r"(?: for this (?:role|position|job))?"
    r"|(?:(?:all )?(?:applicants |candidates )|you )?must be (?:(?:a|an) )?C citizens?"
    r"(?: [a-z0-9 ]+)?"
)


def _citizenship_requirement(q: QuestionNode, profile: CandidateProfile,
                             tokens: list[Token]) -> GateDecision | None:
    codes, used = _jurisdictions(q.label, tokens, demonyms=True)
    words = [t[0] for t in tokens]
    if "?" in q.label or len(codes) != 1 or set(words) & _HEDGES:
        return None
    shape: list[str] = []
    for i, word in enumerate(words):
        if i not in used:
            shape.append(word)
        elif i - 1 not in used:
            shape.append("C")
    if not _REQUIREMENT.fullmatch(" ".join(shape)):
        return None
    (country,) = codes
    whole = (0, len(q.label))
    if not profile.citizenships:
        return _pause("CITIZENSHIP_UNKNOWN", whole, "profile lists no citizenships")
    if country not in profile.citizenships:
        return GateDecision("HARD_BLOCK", "CITIZENSHIP_MISMATCH", whole, "DETERMINISTIC_RULE",
                            f"role requires {country} citizenship")
    return _pause("CITIZENSHIP_REQUIREMENT_REVIEW", whole,
                  "citizenship held; other conditions need a human")

def _find(words: list[str], pattern: tuple[str, ...]) -> int | None:
    n = len(pattern)
    for i in range(len(words) - n + 1):
        if tuple(words[i:i + n]) == pattern:
            return i
    return None


def _pause(rule_id: str, span: tuple[int, int], reason: str) -> GateDecision:
    return GateDecision("PAUSE_FOR_HUMAN", rule_id, span, "FAIL_CLOSED", reason)


def _answer(q: QuestionNode, status: Status, rule_id: str, span: tuple[int, int],
            reason: str, value: str) -> GateDecision:
    """Build a rule decision, mapping Yes/No onto the field's own options."""
    if q.options:
        option = next((o for o in q.options if o.strip().lower() == value.lower()), None)
        if option is not None:
            value = option
        elif status == "AUTO_FILL":
            return _pause("OPTION_MISMATCH", span, f"no option equals {value!r}")
    return GateDecision(status, rule_id, span, "DETERMINISTIC_RULE", reason, value)


def _structural(q: QuestionNode, profile: CandidateProfile) -> GateDecision | None:
    whole = (0, len(q.label))
    slots = {"email": profile.email, "github_url": profile.github_url}
    if q.canonical_slot in slots:
        value = slots[q.canonical_slot]
        if value:
            return GateDecision("AUTO_FILL", f"SCHEMA_{q.canonical_slot.upper()}", whole,
                                "EXACT_SCHEMA", "exact schema slot", value)
        return _pause("PROFILE_VALUE_MISSING", whole, f"profile has no {q.canonical_slot}")
    if q.required and q.field_type == "textarea" and not q.canonical_slot:
        return _pause("STRUCT_UNMAPPED_TEXTAREA", whole, "required free text needs a human")
    return None


def _citizenship(q: QuestionNode, profile: CandidateProfile, tokens: list[Token]) -> GateDecision:
    whole = (0, len(q.label))
    codes, used = _jurisdictions(q.label, tokens, demonyms=True)
    words = [t[0] for t in tokens]
    rest = [w for i, w in enumerate(words) if i not in used]
    if (rest[:2] not in (["are", "you"], ["do", "you"]) or rest.count("you") != 1
            or not set(rest) <= _CITIZEN_VOCAB):
        return _pause("FAIL_CLOSED_UNMAPPED", whole, "unrecognized citizenship phrasing")
    if len(codes) != 1:
        return _pause("CITIZENSHIP_UNKNOWN", whole, "country not resolved")
    if not profile.citizenships:
        return _pause("CITIZENSHIP_UNKNOWN", whole, "profile lists no citizenships")
    (country,) = codes
    if country in profile.citizenships:
        return _answer(q, "AUTO_FILL", "CITIZENSHIP_MATCH", whole,
                       f"holds {country} citizenship", "Yes")
    return _answer(q, "HARD_BLOCK", "CITIZENSHIP_MISMATCH", whole,
                   f"does not hold {country} citizenship", "No")


def _rules(q: QuestionNode, profile: CandidateProfile) -> GateDecision:
    whole = (0, len(q.label))
    # Blank with spaces so that character offsets do not move.
    text = _VISA_EXAMPLES.sub(lambda m: " " * len(m.group()), q.label)
    tokens = tokenize_with_offsets(text)
    words = [t[0] for t in tokens]
    present = set(words)
    codes, used = _jurisdictions(q.label, tokens, demonyms=False)
    country = next(iter(codes)) if len(codes) == 1 else None

    def span(first: int, last: int) -> tuple[int, int]:
        return tokens[first][1], tokens[last][2]

    for pattern in _UNAVAILABLE:
        at = _find(words, pattern)
        if at is None:
            continue
        matched = span(at, at + len(pattern) - 1)
        if country is None:
            return _pause("VISA_COUNTRY_AMBIGUOUS", matched, "sponsorship refusal, unclear country")
        if country in profile.needs_sponsorship_in:
            return GateDecision("HARD_BLOCK", "SPONSORSHIP_UNAVAILABLE", matched,
                                "DETERMINISTIC_RULE", f"no sponsorship offered in {country}")
        return _pause("SPONSORSHIP_UNAVAILABLE_REVIEW", matched, "statement needs acknowledgement")

    if present & _CITIZEN:
        return (_citizenship_requirement(q, profile, tokens)
                or _citizenship(q, profile, tokens))

    if not (present & (_SPONSOR | _AUTH) or "right to work" in " ".join(words)):
        return _pause("FAIL_CLOSED_UNMAPPED", whole, "no rule matches")
    if country is None:
        return _pause("VISA_COUNTRY_AMBIGUOUS", whole, "exactly one of US/UK/DE is required")

    rest = [w for i, w in enumerate(words) if i not in used]
    sponsor_at = [i for i, w in enumerate(words) if w in _SPONSOR]
    one_you = rest.count("you") == 1
    needs = country in profile.needs_sponsorship_in
    authorized = country in profile.authorized_countries

    if "without" in present:
        cut = words.index("without")
        shape_ok = (
            rest[:2] == ["are", "you"] and one_you and rest.count("without") == 1
            and present & _AUTH and "work" in present
            and sponsor_at and min(sponsor_at) > cut
            and not set(words[:cut]) & _NEED  # need verbs before "without" are affirmative
            and set(rest) <= _WITHOUT_VOCAB
        )
        if shape_ok:
            matched = span(cut, max(sponsor_at))
            if needs:
                return _answer(q, "HARD_BLOCK", "AUTH_WITHOUT_SPONSOR_NO", matched,
                               f"profile needs sponsorship in {country}", "No")
            if authorized:
                return _answer(q, "AUTO_FILL", "AUTH_WITHOUT_SPONSOR_YES", matched,
                               f"authorized in {country} without sponsorship", "Yes")
            return _pause("AUTH_STATUS_UNKNOWN", matched, f"no authorization data for {country}")

    elif (rest and rest[0] in ("will", "do", "would") and one_you and sponsor_at
          and present & _NEED and set(rest) <= _NEED_VOCAB):
        first = min(i for i, w in enumerate(words) if w in _NEED)
        matched = span(min(first, *sponsor_at), max(first, *sponsor_at))
        if needs:
            # Temporary permits (OPT/CPT): "do you need it now?" differs from "ever".
            if authorized and not present & {"future", "will", "would"}:
                return _pause("VISA_TIMING_AMBIGUOUS", matched, "authorized now, needs it later")
            return _answer(q, "AUTO_FILL", "VISA_SPONSORSHIP_REQUIRED_YES", matched,
                           f"profile needs sponsorship in {country}", "Yes")
        if authorized:
            return _answer(q, "AUTO_FILL", "VISA_SPONSORSHIP_REQUIRED_NO", matched,
                           f"authorized in {country} without sponsorship", "No")
        return _pause("AUTH_STATUS_UNKNOWN", matched, f"no authorization data for {country}")
    plain_auth_vocab = _AUTH | set(
        "are you currently legally to work in the for any employer now and or future".split()
    )
    if (rest[:2] == ["are", "you"] and one_you and present & _AUTH and "work" in present
            and set(rest) <= plain_auth_vocab):
        lasting = bool(present & {"future", "any"})
        if authorized and not (needs and lasting):
            return _answer(q, "AUTO_FILL", "WORK_AUTH_YES", whole,
                           f"authorized to work in {country}", "Yes")
        if needs and lasting and not authorized:
            return _answer(q, "HARD_BLOCK", "WORK_AUTH_NO", whole,
                           f"needs sponsorship in {country}", "No")
        return _pause("AUTH_STATUS_UNKNOWN", whole, f"cannot confirm authorization in {country}")
    return _pause("FAIL_CLOSED_UNMAPPED", whole, "no rule matches this phrasing")


def evaluate_question(q: QuestionNode, profile: CandidateProfile) -> GateDecision:
    """Pass 1: structure and exact schema. Pass 2: token and polarity rules."""
    return _structural(q, profile) or _rules(q, profile)


def assert_invariants(q: QuestionNode, decision: GateDecision) -> None:
    # Raised explicitly so that `python -O` cannot strip the check.
    if (q.required and q.canonical_slot is None
            and decision.confidence_tier == "FAIL_CLOSED"
            and decision.status == "AUTO_FILL"):
        raise AssertionError(f"fail-closed decision auto-filled required question {q.id!r}")
