"""Unit tests: the gate, the evidence chain and duplicate detection."""

from __future__ import annotations

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from triagegate.agent import TriageAgent, score_labels
from triagegate.evidence import append, verify
from triagegate.models import Decision, Evidence, Issue
from triagegate.policy import DEFAULT_CARD, RuleCard
from triagegate.retriever import IssueIndex, cosine, tokenize
from triagegate.tracing import NullTracer


class GateTests(unittest.TestCase):
    def test_low_confidence_escalates(self) -> None:
        decision = Decision(
            issue_id="x",
            label="bug",
            confidence=0.2,
            evidence=(
                Evidence("term", "crash", "matched", 1.5),
                Evidence("term", "error", "matched", 1.2),
            ),
        )
        action, reason = DEFAULT_CARD.gate(decision)
        self.assertEqual(action, "escalate")
        self.assertIn("confidence", reason)

    def test_thin_evidence_escalates(self) -> None:
        decision = Decision(
            issue_id="x",
            label="bug",
            confidence=0.95,
            evidence=(Evidence("term", "crash", "matched", 1.5),),
        )
        action, reason = DEFAULT_CARD.gate(decision)
        self.assertEqual(action, "escalate")
        self.assertIn("supporting term", reason)

    def test_reserved_label_escalates(self) -> None:
        decision = Decision(issue_id="x", label="security", confidence=0.99)
        action, _ = DEFAULT_CARD.gate(decision)
        self.assertEqual(action, "escalate")

    def test_inside_card_applies(self) -> None:
        decision = Decision(
            issue_id="x",
            label="docs",
            confidence=0.8,
            evidence=(
                Evidence("term", "typo", "matched", 1.5),
                Evidence("term", "readme", "matched", 1.5),
            ),
        )
        action, reason = DEFAULT_CARD.gate(decision)
        self.assertEqual(action, "apply")
        self.assertEqual(reason, "inside the card")

    def test_ambiguous_duplicate_escalates(self) -> None:
        card = RuleCard(name="t", allowed_labels=("bug",))
        decision = Decision(
            issue_id="x",
            label="bug",
            confidence=0.9,
            evidence=(
                Evidence("term", "crash", "matched", 1.5),
                Evidence("term", "error", "matched", 1.2),
            ),
            duplicate_similarity=0.55,
        )
        action, reason = card.gate(decision)
        self.assertEqual(action, "escalate")
        self.assertIn("ambiguous", reason)


class EvidenceTests(unittest.TestCase):
    def test_chain_verifies_and_detects_tampering(self) -> None:
        chain: list = []
        append(chain, {"a": 1})
        append(chain, {"b": 2})
        self.assertTrue(verify(chain))
        chain[0]["payload"]["a"] = 99
        self.assertFalse(verify(chain))


class RetrieverTests(unittest.TestCase):
    def test_tokens_drop_stopwords(self) -> None:
        self.assertEqual(tokenize("The app is broken"), ["app", "broken"])

    def test_similar_ranks_the_duplicate_first(self) -> None:
        pool = [
            Issue("1", "Typo in README quickstart", "the readme quickstart has a typo"),
            Issue("2", "Add SAML support", "we would like SAML single sign on support"),
        ]
        index = IssueIndex(pool)
        best = index.similar("README quickstart typo", k=1)
        self.assertEqual(best[0][0], "1")

    def test_cosine_bounds(self) -> None:
        self.assertAlmostEqual(cosine({"a": 1.0}, {"a": 1.0}), 1.0)
        self.assertEqual(cosine({"a": 1.0}, {"b": 1.0}), 0.0)


class AgentTests(unittest.TestCase):
    def test_security_never_applies(self) -> None:
        agent = TriageAgent(tracer=NullTracer())
        decision = agent.triage(
            Issue("s", "Possible XSS in preview", "stored injection allows script")
        )
        self.assertEqual(decision.label, "security")
        self.assertEqual(decision.action, "escalate")

    def test_evidence_is_always_attached_to_applied_decisions(self) -> None:
        agent = TriageAgent(tracer=NullTracer())
        decision = agent.triage(
            Issue("b", "App crashes on export", "Traceback shows an exception each time")
        )
        self.assertEqual(decision.action, "apply")
        supporting = [e for e in decision.evidence if e.kind in ("term", "model_term")]
        self.assertGreaterEqual(len(supporting), 2)
        self.assertEqual(decision.unverified_evidence, 0)

    def test_duplicate_is_cited_after_remembering(self) -> None:
        agent = TriageAgent(tracer=NullTracer())
        first = Issue("d1", "Typo in README quickstart", "readme quickstart has a typo in step two")
        agent.triage(first)
        agent.remember(first)
        decision = agent.triage(
            Issue("d2", "README quickstart typo", "the readme quickstart typo is in step two")
        )
        self.assertEqual(decision.duplicate_of, "d1")

    def test_no_signal_escalates_without_a_label(self) -> None:
        agent = TriageAgent(tracer=NullTracer())
        decision = agent.triage(Issue("n", "Weekly sync notes", "agenda attached for review"))
        self.assertIsNone(decision.label)
        self.assertEqual(decision.action, "escalate")


if __name__ == "__main__":
    unittest.main(verbosity=2)


class DiagnosisTests(unittest.TestCase):
    """Track 4: point at the failing step, and decline when the signals are thin."""

    def setUp(self) -> None:
        from triagegate.diagnosis import Run, Step

        self.Run = Run
        self.Step = Step

    def test_explicit_error_is_located(self) -> None:
        from triagegate.diagnosis import diagnose

        run = self.Run(
            "r",
            (
                self.Step(0, "plan"),
                self.Step(1, "call", "http.get", "url=a", "HTTP 500", "error"),
                self.Step(2, "answer"),
            ),
        )
        diagnosis = diagnose(run)
        self.assertEqual(diagnosis.verdict, "located")
        self.assertEqual(diagnosis.step, 1)

    def test_silent_failure_is_declined(self) -> None:
        from triagegate.diagnosis import diagnose

        run = self.Run(
            "r",
            (
                self.Step(0, "plan"),
                self.Step(1, "call", "json.parse", "field=total", "total=1240.00"),
                self.Step(2, "answer", "", "", "total 14.20"),
            ),
        )
        diagnosis = diagnose(run)
        self.assertEqual(diagnosis.verdict, "insufficient_evidence")

    def test_successful_run_raises_no_alarm(self) -> None:
        from triagegate.diagnosis import diagnose

        reference = self.Run(
            "ref",
            (self.Step(0, "plan"), self.Step(1, "call", "http.get", "url=a", "ok")),
        )
        run = self.Run(
            "ok",
            (self.Step(0, "plan"), self.Step(1, "call", "http.get", "url=b", "ok")),
            outcome="success",
        )
        self.assertEqual(diagnose(run, reference).verdict, "no_failure")

    def test_loop_alone_is_not_enough(self) -> None:
        from triagegate.diagnosis import diagnose

        run = self.Run(
            "r",
            (
                self.Step(0, "call", "search", "q=x", "1 hit"),
                self.Step(1, "call", "search", "q=x", "1 hit"),
                self.Step(2, "call", "search", "q=x", "1 hit"),
            ),
        )
        diagnosis = diagnose(run)
        self.assertEqual(diagnosis.verdict, "insufficient_evidence")
        self.assertEqual(diagnosis.signals[0].kind, "repeat_loop")


class FakeModel:
    """A backend that returns whatever the test tells it to."""

    def __init__(self, label: str, phrases: list) -> None:
        self._verdict = (label, phrases)

    def label(self, issue):  # noqa: ANN001
        from triagegate.model import ModelVerdict

        label, phrases = self._verdict
        return ModelVerdict(label=label, evidence_phrases=phrases, rationale="test")


class ModelBackendTests(unittest.TestCase):
    def test_verified_quotes_let_the_agent_act(self) -> None:
        agent = TriageAgent(tracer=NullTracer(), model=FakeModel("bug", ["crash", "exception"]))
        decision = agent.triage(
            Issue("m1", "App crashes", "An exception is raised and the app crash repeats")
        )
        self.assertEqual(decision.action, "apply")
        self.assertEqual(decision.label, "bug")
        self.assertEqual(decision.unverified_evidence, 0)

    def test_invented_quote_forces_escalation(self) -> None:
        agent = TriageAgent(
            tracer=NullTracer(), model=FakeModel("bug", ["the customer was charged twice"])
        )
        decision = agent.triage(Issue("m2", "App crashes", "An exception is raised"))
        self.assertEqual(decision.action, "escalate")
        self.assertEqual(decision.unverified_evidence, 1)
        self.assertIn("not found in the issue text", decision.reason)


class AdapterTests(unittest.TestCase):
    def test_spans_become_steps_in_time_order(self) -> None:
        from triagegate.adapters import load_run

        run = load_run(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                    "data", "sample_otel_trace.json"))
        self.assertEqual(len(run.steps), 4)
        self.assertEqual(run.steps[2].status, "error")
        self.assertEqual(run.steps[2].tool, "json.parse")

    def test_diagnosis_works_on_a_converted_trace(self) -> None:
        from triagegate.adapters import load_run
        from triagegate.diagnosis import diagnose

        run = load_run(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                    "data", "sample_otel_trace.json"))
        diagnosis = diagnose(run)
        self.assertEqual(diagnosis.verdict, "located")
        self.assertEqual(diagnosis.step, 2)


class QueueTests(unittest.TestCase):
    def test_queue_finishes_after_a_stop(self) -> None:
        import json
        import tempfile

        from triagegate.queue import run_queue

        data = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "data", "synthetic_issues.json")
        with tempfile.TemporaryDirectory() as tmp:
            state = os.path.join(tmp, "queue.jsonl")
            first = run_queue(data, state, tracer=NullTracer(), limit=5)
            self.assertEqual(first["completed"], 5)
            self.assertTrue(first["chain_ok"])
            second = run_queue(data, state, tracer=NullTracer())
            self.assertEqual(second["resumed_from"], 5)
            self.assertEqual(second["completed"], second["total"])
            self.assertTrue(second["chain_ok"])
            with open(state, encoding="utf-8") as fh:
                rows = [json.loads(line) for line in fh if line.strip()]
            self.assertEqual([row["index"] for row in rows], list(range(second["total"])))
