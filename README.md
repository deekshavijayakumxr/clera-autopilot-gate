# clera-autopilot-gate

Decides, per application question: `AUTO_FILL`, `PAUSE_FOR_HUMAN` or `HARD_BLOCK`.
Python 3.11+, standard library only, no model calls.

## Why substring matching breaks on negation

`"sponsorship" in label -> answer(needs_sponsorship)` ignores polarity. The same
keyword appears in questions whose correct answers are opposites. The gate
tokenizes, expands contractions, separates `without` scope from affirmative
`require`/`need` scope, and answers only if every remaining token belongs to the
rule's closed vocabulary.

## Inversion example

Profile needs US sponsorship:

| Question | Keyword matcher | Gate |
|---|---|---|
| Will you now or in the future require sponsorship in the US? | Yes | `AUTO_FILL` Yes |
| Are you authorized to work in the US without sponsorship? | Yes (wrong) | `HARD_BLOCK` No |

## Why fail closed

A wrong legal answer is submitted under the candidate's name. A pause costs one
human reply. This matches a handoff model in which Autopilot fills what it can
verify and returns the rest to the person.

## Pipeline

1. **Ingest**: ATS payload to `QuestionNode`, with label spans in canonical JSON.
2. **Schema pass**: exact slots fill; required unmapped textareas pause.
3. **Rule pass**: jurisdiction, then polarity, citizenship, sponsorship. Default: pause.
4. **Verify**: invariant check, golden replay, SHA-256 check.

Profile consistency checks run alongside and report `WARN`/`BLOCK`; they do not
alter per-question decisions.

## CLI

```sh
python3 -m harness --update-snapshot
python3 -m harness
python3 -m unittest discover -s tests -v
```

Optional, uses the network:

```sh
python3 -m harness --live
python3 -m harness --check-urls
```

Exit codes: `0` pass, `1` golden or invariant failure, `2` digest mismatch,
`3` live endpoint unavailable.

`--update-snapshot` re-blesses whatever is in `payload`; review the diff first.
The digest detects accidental edits, not an attacker who can also rewrite it.

## Limits

- ATS fixtures are hand-written approximations of each shape, not captured vendor
  responses or vendor contracts. Profiles are fictitious.
- `--live` evaluates eligibility sentences from job descriptions, not the
  employer's application form.
- Jurisdictions: US, UK, DE. English only.
- Plain work-authorization questions are answered only in simple phrasings. Ones
  asking about "any employer" or "future" pause for temporary permit holders.
- `raw_span` uses `ensure_ascii=False`. Labels containing `"`, `\` or control
  characters slice to their JSON-escaped form; `json.loads` of the quoted slice
  recovers the label.
- `matched_span` indexes into `label`; `raw_span` indexes into canonical JSON.
--live also judges visaSponsorship=False metadata. Citizenship statements block only in a few unhedged phrasings; security clearance is not checked.
## Tested on real forms

Running `real_check.py` on a public Greenhouse application (Axon) showed that a
plain work-authorization question had no rule. Added the rule and a test using
that exact wording.

    py real_check.py axon 7766519003
