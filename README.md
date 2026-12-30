# TriageGate

An issue-triage agent that has to show its work. Every label, duplicate match and
priority it proposes carries the evidence behind it, and a written rule card
decides whether the agent may act alone or has to hand the issue to a human.

Built for the Future AGI Hacks build phase. Problem statement entered:
customer support and experience. Track entered: **Best agent for a real job**.
The triage core runs offline with the Python standard library: no API key, no
paid model, no network call. Tracing is the one part that talks to a service:
it writes local JSONL by default, or exports the same spans to Future AGI
through its OpenTelemetry instrumentation when `TRACING_BACKEND=futureagi`.

## Why

An agent that labels issues confidently and silently is worse than no agent:
nobody can tell which of its decisions to trust. TriageGate inverts that. It may
only apply a label when the rule card says the evidence is strong enough, and
every other case is escalated with the reason recorded. The agent cannot edit
its own card, so it cannot widen its own authority.

## What it does

1. Tokenises the issue and matches declared label rules (`bug`, `feature`,
   `question`, `docs`, `security`).
2. Retrieves the nearest earlier issues lexically and cites the closest one when
   it looks like a duplicate.
3. Computes a confidence from the winning label's share of the matched signal
   and the number of supporting terms.
4. Asks the rule card whether it may act. Reserved decisions (`security`), thin
   evidence, low confidence and ambiguous duplicates all go to a human.
5. Appends the decision, its evidence and the gate's reason to a SHA-256
   hash-chained log, so the record can be checked later without trusting the
   writer.

## Quickstart

```bash
python3 -m triagegate.cli --title "Crash on save with unicode filename" \
    --body "Traceback shows an exception; the app crash repeats."
python3 -m unittest discover -s tests -v
python3 evals/run_evals.py
```

Output for the example above:

```
label      bug
confidence 0.88
action     apply  (inside the card)
evidence
  - term: crash (matched in issue text, weight 1.5)
  - term: exception (matched in issue text, weight 1.5)
  - term: traceback (matched in issue text, weight 1.5)
chain_ok   True
```

## Measured on the synthetic set

32 hand-written synthetic issues (no real user data, no third-party
issues), processed in arrival order so duplicate detection only sees issues that
really came earlier. Numbers come from `evals/run_evals.py` and are reproduced in
`evals/report.json`.

| Metric | Value |
| --- | --- |
| Proposal accuracy (label right, whether or not it acted) | 96.9% |
| Decisions applied without a human | 15 of 32 |
| Accuracy of applied decisions | 100.0% |
| Escalated | 17 (53.1%) |
| Confident errors, with the gate | 0 |
| Confident errors if every proposal were applied | 1 |
| Duplicate precision | 100.0% |
| Duplicate recall | 75.0% (3 of 4) |
| Evidence chain verifies | True |

The trade is explicit: the gate escalated 53% of a
deliberately mixed set, because this card is tuned to avoid confident errors
rather than to minimise reviewer load. A repository that wants fewer escalations
lowers `min_confidence` or `min_evidence` in its own card, and takes on the risk
that comes with it.

## Tracing

`TRACING_BACKEND=jsonl` (default) writes one JSON object per event to
`traces/triage.jsonl`.

`TRACING_BACKEND=futureagi` sends the same events as spans through Future AGI's
OpenTelemetry instrumentation: `fi_instrumentation.register(...)` with
`ProjectType.OBSERVE`, authenticating with `FI_API_KEY` and `FI_SECRET_KEY` and
exporting to `FI_TRACES_URL` (default `https://api.futureagi.com`). The packages
are imported on first use, so the rest of the project runs without them, and a
missing install raises a clear error instead of dropping spans.

Status: exercised against a live project. `python3 evals/run_evals.py` with
`TRACING_BACKEND=futureagi` sends `issue.received` and `decision.made` spans to the
`triagegate` project in Future AGI (verified in the platform's Tracing view).
Credentials live in a local `.env` (git-ignored) as `FI_API_KEY` and
`FI_SECRET_KEY`; nothing is hard-coded and no key is committed.

## Diagnosing a recorded run

The repository also ships a tool that takes recorded agent runs and points at
the step that broke, without crying wolf. `triagegate/diagnosis.py` does that
with the same discipline as the triage side, and it reads OpenTelemetry-shaped
spans or this repo's own JSONL; it does not read TrajectDB, and no TrajectDB
integration is claimed: every diagnosis lists the
signals behind it, and a run whose signals disagree is reported as
`insufficient_evidence` rather than guessed at.

Signals: an explicit error observation, a tool call repeated with identical
arguments, an empty observation, divergence from a reference run that did the
same task (repeats excluded so a loop is not counted twice), and the last step
as a weak fallback. Confidence only clears the floor when the signals agree.

Measured on 9 hand-written synthetic runs (6 failures,
3 successes):

| Metric | Value |
| --- | --- |
| Failing step located correctly | 5 of 6 |
| Located the wrong step | 0 |
| Declined to answer | 1 |
| False alarms on successful runs | 0 of 3 |
| Precision | 1.0 |
| Recall | 0.833 |

Run it with `python3 evals/run_diagnosis_eval.py`. These numbers come from runs I
wrote myself, so they show the behaviour of the gate, not skill on unseen data;
the judges' hidden runs will be harder, and the one declined case here is a
failure with no observable signal at all.

## Finishing after a stop

A batch of issues is handled by a queue runner that writes each finished issue to
a checkpoint before starting the next one, so a run that is killed halfway can be
started again and picks up at the first issue it never wrote down:

```bash
python3 -m triagegate.cli --queue data/synthetic_issues.json --state traces/queue.jsonl --fresh --limit 10
# stop here on purpose
python3 -m triagegate.cli --queue data/synthetic_issues.json --state traces/queue.jsonl
```

Observed on the 32-issue set: 10 handled, then a resumed run starting at 10 and
handling 7 (17 done), then a third run starting at 17 and finishing all 32. The
hash chain verifies at every step (`chain_ok: true`), and the resumed run rebuilds
the duplicate-detection pool from the checkpoint, so a duplicate found after a
restart is still matched against the issues that arrived before it.

## Where the label comes from

The label is produced by a pluggable backend (`triagegate/model.py`):

* `RuleClient` — the built-in keyword rules. No key, no network, and the
  default, so the repo runs offline.
* `OpenAICompatClient` — any OpenAI-compatible chat endpoint. Set
  `MODEL_BASE_URL`, `MODEL_NAME` and `MODEL_API_KEY` and the agent uses it;
  nothing is stored in the repo.

Whatever the backend proposes is checked before it is trusted. Every evidence
quote the model returns is searched for in the issue text; quotes that cannot be
found are counted, and any decision carrying one is escalated rather than
applied. That rule exists because a model that invents its justification is
exactly the failure this project is about.

## Trace adapters

`triagegate/adapters.py` loads recorded runs from three shapes:

* this repo's own run JSON;
* OpenTelemetry-style span lists, grouped by trace id and ordered by start time,
  with `status.code` mapped to the step status;
* the line-per-event JSONL written by `tracing.JsonlTracer`.

`data/sample_otel_trace.json` is a worked example, and
`tests/test_triagegate.py` checks that a converted trace still produces the
right diagnosis.

## Honest limits

* Labels come from keyword rules, not a model. That keeps it free and
  deterministic, and it caps recall on paraphrased issues (one of the
  32 synthetic issues matched no rule at all).
* Duplicate detection is lexical cosine over tokens. It found
  3 of 4 planted duplicates; a real
  deployment would add embeddings behind the same interface.
* Both datasets are synthetic and small, so the percentages are a smoke test of
  the gate's behaviour, not evidence about any real repository or any real agent
  run.
* The adapters read OpenTelemetry-shaped spans and this repo's JSONL, both
  tested against a local sample. TrajectDB's export format has never been seen,
  so there is no TrajectDB adapter and none is claimed.
* No real model has been called yet: the OpenAI-compatible client is written and
  unit-tested against a fake, but no endpoint has been exercised.
* The Future AGI adapter is live: the eval run exports `issue.received` and
  `decision.made` spans to the `triagegate` project on the Future AGI platform,
  verified in its Tracing view on 2026-12-29.

## What existed before 15 December 2026

Nothing in this repository predates 15 December 2026. The first commit is
2026-12-28 and every module, data file and number here was written after that
date. Earlier projects by the same author (VerifyGate, LedgerPilot) shaped the
approach, but no code, data or evaluation result is reused from them. Nothing
in this repository is hard-coded to the sample inputs: the label rules, size
charts and thresholds are data, and the evals run the same code path a judge
can run.

## Setup

```bash
git clone https://github.com/ToniAdreal/triagegate && cd triagegate
python3 -m unittest discover -s tests -v   # 21 tests, standard library only
python3 evals/run_evals.py                  # triage numbers
python3 evals/run_diagnosis_eval.py         # failing-step diagnosis numbers
```

Tracing is optional. `TRACING_BACKEND=jsonl` (the default) writes local JSONL.
`TRACING_BACKEND=futureagi` sends the same spans to Future AGI and needs
`FI_API_KEY` and `FI_SECRET_KEY` in a local `.env` (git-ignored); no key is
committed.

## Layout

```
triagegate/   models, policy card and gate, retriever, agent, queue runner, evidence chain, tracing
data/         synthetic issue set
evals/        evaluation harnesses (triage and run diagnosis) with JSON reports
tests/        22 unit tests
```

MIT licensed.
