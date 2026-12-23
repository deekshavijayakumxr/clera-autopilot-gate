import json
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from unittest import mock

import harness
from clera_gate import (
    CandidateProfile, GateDecision, QuestionNode, assert_invariants, canonical_json,
    check_profile_consistency, evaluate_question, fetch_public_listing, normalize,
    tokenize_with_offsets,
)

US = CandidateProfile("a@example.com", "https://github.com/a", frozenset({"US"}),
                      frozenset(), frozenset({"US"}), 2019, 6.0, "US")
IN = CandidateProfile("b@example.com", "https://github.com/b", frozenset({"IN"}),
                      frozenset({"US"}), frozenset({"IN"}), 2026, 0.0, "IN")
OPT = replace(IN, authorized_countries=frozenset({"US", "IN"}))


def q(label, field_type="radio", required=True, options=("Yes", "No"), slot=None):
    return QuestionNode("q", label, field_type, required, options, (0, 0), slot)


class GateTests(unittest.TestCase):
    def check(self, label, profile, status, rule, value=None):
        d = evaluate_question(q(label), profile)
        self.assertEqual((d.status, d.rule_id, d.proposed_value), (status, rule, value), label)

    def test_negation_versus_future_need(self):
        without = "Are you authorized to work in the US without sponsorship?"
        need = "Will you now or in the future require sponsorship in the US?"
        self.check(without, US, "AUTO_FILL", "AUTH_WITHOUT_SPONSOR_YES", "Yes")
        self.check(without, IN, "HARD_BLOCK", "AUTH_WITHOUT_SPONSOR_NO", "No")
        self.check(need, IN, "AUTO_FILL", "VISA_SPONSORSHIP_REQUIRED_YES", "Yes")
        self.check(need, US, "AUTO_FILL", "VISA_SPONSORSHIP_REQUIRED_NO", "No")

    def test_extra_negation_or_compound_never_fills(self):
        for label in (
            "Are you not authorized to work in the US without sponsorship?",
            "Will you not require sponsorship in the US?",
            "Are you unable to work in the US without sponsorship?",
            "Are you authorized to work in the US or will you require sponsorship?",
            "Do you require sponsorship in the US or Canada?",
        ):
            for profile in (US, IN):
                self.assertEqual(evaluate_question(q(label), profile).status,
                                 "PAUSE_FOR_HUMAN", label)

    def test_current_need_under_temporary_permit_pauses(self):
        self.check("Do you currently require sponsorship in the US?", OPT,
                   "PAUSE_FOR_HUMAN", "VISA_TIMING_AMBIGUOUS")

    def test_sponsorship_unavailable(self):
        for label in ("We are unable to sponsor visas in the US.",
                      "We cannot sponsor in the U.S.", "We can't sponsor in the USA.",
                      "No sponsorship for this United States role."):
            self.check(label, IN, "HARD_BLOCK", "SPONSORSHIP_UNAVAILABLE")

    def test_ambiguous_jurisdiction(self):
        for label in ("Do you require visa sponsorship?",
                      "Are you authorized to work in the country of this role?",
                      "Do you require sponsorship in the US or UK?",
                      "Will you require us to sponsor you?"):
            self.check(label, IN, "PAUSE_FOR_HUMAN", "VISA_COUNTRY_AMBIGUOUS")

    def test_contraction_span_integrity(self):
        for label in ("won't, can't and don't", "We won’t ask; you can’t say I don’t."):
            node = q(label)
            tokens = tokenize_with_offsets(node.label)
            self.assertIn("not", [t[0] for t in tokens])
            for _, start, end in tokens:
                self.assertTrue(0 <= start < end <= len(node.label))
                self.assertEqual(node.label[start:end], node.label[start:end].strip())
        label = "won't can't don't"
        got = [(w, label[s:e]) for w, s, e in tokenize_with_offsets(label)]
        self.assertEqual(got, [("will", "won't"), ("not", "won't"), ("can", "can't"),
                               ("not", "can't"), ("do", "don't"), ("not", "don't")])
        self.assertEqual(tokenize_with_offsets("won't")[:2], [("will", 0, 5), ("not", 0, 5)])

    def test_raw_span_slices_canonical_json(self):
        labels = ["Email", "Email", "What’s your Straße?", 'Say "hi"']
        payload = {"questions": [
            {"label": x, "fields": [{"name": str(i), "type": "input_text"}]}
            for i, x in enumerate(labels)]}
        text = canonical_json(payload)
        nodes = normalize(payload)
        for node in nodes[:3]:
            self.assertEqual(text[slice(*node.raw_span)], node.label)
        self.assertNotEqual(nodes[0].raw_span, nodes[1].raw_span)
        self.assertEqual(json.loads(f'"{text[slice(*nodes[3].raw_span)]}"'), nodes[3].label)

    def test_every_fixture_span(self):
        doc = json.loads(harness.SNAPSHOT.read_text(encoding="utf-8"))
        for listing in doc["payload"]["listings"]:
            text = canonical_json(listing["raw"])
            for node in normalize(listing["raw"]):
                self.assertEqual(text[slice(*node.raw_span)], node.label)

    def test_required_unmapped_textarea(self):
        node = q("Are you a US citizen?", field_type="textarea", options=())
        d = evaluate_question(node, US)
        self.assertEqual((d.status, d.rule_id, d.confidence_tier),
                         ("PAUSE_FOR_HUMAN", "STRUCT_UNMAPPED_TEXTAREA", "FAIL_CLOSED"))

    def test_quirky_prompt(self):
        self.check("Drop your favorite sci-fi book", US,
                   "PAUSE_FOR_HUMAN", "FAIL_CLOSED_UNMAPPED")

    def test_exact_schema_only(self):
        node = q("Email", field_type="email", options=(), slot="email")
        self.assertEqual(evaluate_question(node, US).confidence_tier, "EXACT_SCHEMA")
        self.assertEqual(evaluate_question(node, replace(US, email=None)).status,
                         "PAUSE_FOR_HUMAN")
        self.check("Your referrer's email", US, "PAUSE_FOR_HUMAN", "FAIL_CLOSED_UNMAPPED")

    def test_citizenship_tristate(self):
        label = "Are you a US citizen?"
        self.check(label, US, "AUTO_FILL", "CITIZENSHIP_MATCH", "Yes")
        self.check(label, IN, "HARD_BLOCK", "CITIZENSHIP_MISMATCH", "No")
        self.check(label, replace(US, citizenships=frozenset()),
                   "PAUSE_FOR_HUMAN", "CITIZENSHIP_UNKNOWN")
        self.check("Are you a US citizen or permanent resident?", US,
                   "PAUSE_FOR_HUMAN", "FAIL_CLOSED_UNMAPPED")
    
    def test_citizenship_requirement_statement(self):
        swift = ("A US citizenship and an active TS/SCI with Polygraph security "
                 "clearance are strictly required.")
        for label in (swift, "Must be a U.S. citizen.", "US citizenship is required."):
            self.check(label, IN, "HARD_BLOCK", "CITIZENSHIP_MISMATCH")
            self.check(label, US, "PAUSE_FOR_HUMAN", "CITIZENSHIP_REQUIREMENT_REVIEW")
        self.check(swift, replace(IN, citizenships=frozenset()),
                   "PAUSE_FOR_HUMAN", "CITIZENSHIP_UNKNOWN")

    def test_hedged_citizenship_statement_never_blocks(self):
        for label in ("US citizenship is not required.",
                      "US citizenship or permanent residency is required.",
                      "US citizenship is preferred.",
                      "Must be a US citizen or green card holder.",
                      "Knowledge of US citizenship law is required."):
            self.assertEqual(evaluate_question(q(label), IN).status, "PAUSE_FOR_HUMAN", label)
    def test_plain_work_authorization(self):
        axon = ("Are you legally authorized to work in the United States for any "
                "US employer now and in the future?")
        self.check(axon, US, "AUTO_FILL", "WORK_AUTH_YES", "Yes")
        self.check(axon, IN, "HARD_BLOCK", "WORK_AUTH_NO", "No")
        self.check(axon, OPT, "PAUSE_FOR_HUMAN", "AUTH_STATUS_UNKNOWN")
        self.check("Are you authorized to work in the U.S.?", OPT,
                   "AUTO_FILL", "WORK_AUTH_YES", "Yes")
    def test_visa_examples_in_brackets(self):
        privacy = ("Will you now or in the future require sponsorship to work in the US? "
                   "(incl. but not limited to, H1-B, OPT, O-1, etc)")
        for label in (privacy,
                      "Will you require sponsorship to legally work in the U.S.?"):
            self.check(label, IN, "AUTO_FILL", "VISA_SPONSORSHIP_REQUIRED_YES", "Yes")
            self.check(label, US, "AUTO_FILL", "VISA_SPONSORSHIP_REQUIRED_NO", "No")

    def test_other_brackets_still_count(self):
        for label in ("Will you require sponsorship in the US (other than OPT)?",
                      "Will you require sponsorship in the US (e.g. not H-1B)?"):
            self.assertEqual(evaluate_question(q(label), IN).status, "PAUSE_FOR_HUMAN", label)
    def test_invariant(self):
        bad = GateDecision("AUTO_FILL", "X", (0, 1), "FAIL_CLOSED", "bad", "Yes")
        with self.assertRaises(AssertionError):
            assert_invariants(q("x"), bad)
        assert_invariants(q("x", required=False), bad)


class ConsistencyTests(unittest.TestCase):
    def ids(self, profile, fn=None):
        return {(f.rule_id, f.severity) for f in check_profile_consistency(profile, 2026, fn)}

    def test_opt_overlap_warns(self):
        self.assertIn(("CONSIST_TEMP_WORK_AUTH_SPONSORSHIP", "WARN"), self.ids(OPT))
        self.assertNotIn("BLOCK", {s for _, s in self.ids(OPT)})

    def test_yoe_and_country(self):
        self.assertIn(("CONSIST_YOE_EXCEEDS_GRAD", "BLOCK"),
                      self.ids(replace(IN, claimed_full_time_yoe=0.6)))
        self.assertNotIn(("CONSIST_YOE_EXCEEDS_GRAD", "BLOCK"),
                         self.ids(replace(IN, claimed_full_time_yoe=0.5)))
        self.assertIn(("CONSIST_DECLARED_COUNTRY_MISMATCH", "WARN"),
                      self.ids(replace(US, declared_country="DE")))

    def test_url_statuses(self):
        self.assertEqual(self.ids(US, lambda _: 200), set())
        self.assertEqual(self.ids(US, lambda _: 404), {("CONSIST_GITHUB_404", "BLOCK")})
        for status in (503, None):
            self.assertEqual(self.ids(US, lambda _: status),
                             {("CONSIST_GITHUB_UNREACHABLE", "WARN")})


class SnapshotAndTransportTests(unittest.TestCase):
    def test_sha256_tamper_detection(self):
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            path = Path(tmp) / "snapshot.json"
            path.write_bytes(harness.SNAPSHOT.read_bytes())
            harness.update_snapshot(path)
            self.assertEqual(harness.replay(path, False), 0)
            doc = json.loads(path.read_text(encoding="utf-8"))
            doc["payload"]["current_year"] = 2027
            path.write_text(json.dumps(doc), encoding="utf-8")
            self.assertEqual(harness.replay(path, False), 2)

    def test_live_catches_without_network(self):
        job = {"jobId": "a", "position": "Engineer", "companyName": "Acme",
               "visaSponsorship": False, "location": "Ohio, United States"}
        detail = {"location": job["location"], "listing": {"description": "Build things."}}
        replies = [{"jobs": [job, dict(job, jobId="b")]}, detail]
        out = StringIO()
        with mock.patch.object(harness, "fetch_public_listing", side_effect=replies), \
                redirect_stdout(out):
            self.assertEqual(harness.live(harness.SNAPSHOT, False), 0)
        self.assertIn("[metadata] No sponsorship in the US.", out.getvalue())
        self.assertIn("LIVE CATCHES: 1 hard block(s) in 1 jobs", out.getvalue())
    
    def test_mcp_sse_decoding_without_network(self):
        reply = {"jsonrpc": "2.0", "id": 1, "result": {"structuredContent": {"jobs": []}}}
        response = mock.MagicMock()
        response.__enter__.return_value = response
        response.read.return_value = f"event: message\ndata: {json.dumps(reply)}\n\n".encode()
        response.headers = {"Content-Type": "text/event-stream"}
        with mock.patch("urllib.request.urlopen", return_value=response) as opened:
            self.assertEqual(fetch_public_listing("searchPublicJobs", {}), {"jobs": []})
        self.assertEqual(json.loads(opened.call_args.args[0].data)["method"], "tools/call")


if __name__ == "__main__":
    unittest.main()
