# Self-Healing Compute Agent

A job fails from insufficient GPU memory. This agent triages the failure
locally, plans a fix using live GPU pricing, and heals automatically inside
a preset budget - escalating to a human only when a fix would cost more
than approved.

## Problem

A GPU job that fails overnight or unattended stays failed until someone
notices, reads the stack trace, prices a replacement instance, and
relaunches by hand. This automates that cycle: classify the failure, price
real alternatives, apply the fix, and remember it for next time.

Standard reliability tooling covers the failures a human already
anticipated: Kubernetes restarts a crashed pod on the same spec, job
schedulers retry against a pre-declared fallback tier. Both require someone
to have written the right config in advance. This targets the long tail -
failures nobody pre-configured a fallback for - by reading the actual error
at runtime and reasoning about a fix from live data instead.

## How this differs

| | Config required in advance | Reacts to | Fix source |
|---|---|---|---|
| Kubernetes restart | Yes - same pod spec | Crash (any cause) | None - just restarts |
| Job scheduler retry (SLURM etc.) | Yes - fallback tier per job | Crash (any cause) | Pre-declared list |
| Cloud autoscaler | Yes - scaling policy | Load, not failure type | Pre-declared instance range |
| On-call page (PagerDuty etc.) | No | Alert rule match | A human |
| This agent | No | The actual error text | Live pricing data, reasoned per-failure |

The distinction is diagnosis. Restart-and-retry tools run a fixed playbook
regardless of cause. This reads the failure, decides whether more hardware
actually fixes it, and picks a specific answer from real-time options -
work a human would otherwise do by hand for every case nobody wrote a
playbook for.

## Architecture

```mermaid
flowchart TD
  A[Job runs, fails] --> PF{"Classical ML pre-filter\n(instant, no LLM)"}
  PF -- confident --> C
  PF -- not confident --> B["Gemma 4 (local, via Ollama)\nclassifies the failure"]
  B -- low confidence --> B2["Gemini 3.7 Flash\nsecond opinion"]
  B2 --> C
  B -- high confidence --> C{Resource failure?}
  C -- no --> STOP[Stop - a bigger GPU won't fix this]
  C -- yes --> MEM{Seen this exact\nfailure before?}
  MEM -- yes --> PLAN[Reuse known fix instantly]
  MEM -- no --> GEMINI["Gemini 3.7 Flash\nplans an upgrade"]
  GEMINI -- tool call --> RUNPOD[RunPod API\nlive GPU offers]
  RUNPOD --> GEMINI
  GEMINI --> PLAN
  PLAN --> POLICY{Within pre-approved\nbudget/rate limit?}
  POLICY -- yes --> AUTO[Auto-upgrade, no prompt]
  POLICY -- no --> PHONE[Push notification\nwith Approve button]
  PHONE -- approved / timeout --> TERM[Terminal fallback]
  AUTO --> RERUN[Rerun job on\nupgraded resource]
  TERM --> RERUN
  RERUN -- succeeds --> LEARN[Remember the fix +\nstream an incident postmortem]
  RERUN -- fails again --> A
```

- **Classical ML pre-filter.** TF-IDF + logistic regression
  (`agent/train_prefilter.py`) classifies lexically obvious cases - "CUDA
  out of memory", "failed to allocate" - instantly, with no LLM call.
- **Gemma 4** runs locally (Ollama, `gemma4:e2b`) on the same machine as the
  job when the pre-filter isn't confident. Triage happens on-device; no log
  data leaves the machine for this step.
- **Confidence-based escalation.** Low-confidence Gemma output gets a
  second pass from Gemini before the agent acts on it.
- **Incident memory.** SQLite-backed cache of failure signature to fix
  (concurrency-safe, verified with 20 simultaneous writers). A repeat
  failure skips the LLM cascade and reuses the known fix.
- **Gemini 3.7 Flash** plans new fixes: calls `list_gpu_offers` against
  RunPod's live pricing, picks the cheapest match, returns a structured
  plan.
- **Bounded autonomy.** A policy set once up front (max $/hr, max
  auto-heals per job - `agent/policy.py`) governs every fix. Inside policy,
  the agent heals with no prompt. Outside it, a phone push notification
  (ntfy) with an Approve action fires, falling back to a terminal prompt if
  nothing comes back in time.
- **Streamed postmortem.** After a successful heal, Gemini writes a short
  incident summary, streamed token-by-token.

## Predictive mode

`agent/predictive_orchestrator.py` acts before the crash instead of after
it. It streams live memory telemetry (`demo/streaming_job.py`) and fits a
linear trend to recent readings (`agent/predictor.py`); if the trend
crosses the VRAM limit within a short window, it kills the job and starts
the same planning flow using the predicted requirement.

Trend extrapolation assumes the trend continues. A job about to plateau
rather than actually breach can trigger a false positive near the edge of
the prediction window - a known limitation of the method.

Prediction is the primary strategy here, not a separate mode from healing.
If the trend doesn't catch a failure in time and the job actually crashes,
this falls back to the same reactive diagnosis cascade `heal` uses, rather
than stopping - prediction and reaction are one continuous loop, and the
loop keeps watching on the upgraded resource afterward instead of ending.

Run via the CLI: `selfheal predict`

## Why Gemini + Gemma

Local triage needs speed and data privacy - a small local model covers it.
Comparing live offers against a cost objective, giving a second opinion,
and writing a postmortem need deeper reasoning - Gemini handles those.
Each model sits where its tradeoffs fit: cloud reasoning and tool use on
one side, local and private execution on the other.

## Setup

```bash
# 1. Local model
brew install ollama
brew services start ollama
ollama pull gemma4:e2b

# 2. Install (installs deps + a `selfheal` command, usable from anywhere)
python3 -m venv .venv && source .venv/bin/activate
pip install -e .

# 3. Credentials
cp .env.example .env
# fill in GEMINI_API_KEY (https://aistudio.google.com/apikey)
# RUNPOD_API_KEY is optional - falls back to a small fixture offer list if unset
# NTFY_TOPIC - pick a random topic name, see comment in .env.example
export $(cat .env | grep -v '^#' | xargs)

# 4. (optional) install the ntfy app and subscribe to your NTFY_TOPIC to see
#    phone approval requests: https://ntfy.sh/app

# 5. Run
selfheal heal              # reactive: run to completion, heal on crash
selfheal predict           # proactive: stream telemetry, heal before the crash
selfheal fleet --jobs 3    # watch several jobs concurrently
```

After step 3 (credentials set up once), every future run is one line from
any directory, any fresh shell, no venv activation or env export needed
first:

```bash
~/hackathon-selfheal-agent/run.sh heal
```

Without installing: `python3 agent/cli.py heal` (etc.) works the same way
from the repo root.

`selfheal heal`/`predict`/`fleet` run a fixed, controlled scenario
(`demo/train_job.py`) on purpose - it's a reproducible demo, not a
production job runner, and the "upgrade" is simulated (the demo script
re-runs itself pretending to have more VRAM; nothing here actually
provisions a real instance on RunPod today). The diagnosis and planning
underneath aren't fixtures, though: `classify_failure`, `plan_upgrade`, and
the MCP tools below take real, arbitrary input and return a genuine result
against live RunPod pricing - clone this and call them on your own error
text and you get a real answer, not the canned demo.

### For other agents: MCP server

`agent/mcp_server.py` exposes diagnosis, planning, offer-listing,
policy-checking, and incident memory as MCP tools - any MCP-compatible
agent calls these directly, no CLI and no human typing a command:

```bash
python agent/mcp_server.py
```

Point any MCP client at it via stdio. `agent/test_mcp_client.py` is a
verification script showing a real client connecting, discovering all five
tools, and calling `diagnose_gpu_failure` over the protocol.

### As a library

Every piece is an importable function, usable outside the CLI:

```python
from agent.gemma_classifier import classify_failure
from agent.gemini_planner import plan_upgrade
from agent.orchestrator import heal_loop

classification = classify_failure(some_log_text)
plan = plan_upgrade(classification)
```

## What you'll see

1. A simulated training job runs on a 16GB instance and fails with a
   CUDA out-of-memory error (it needs 40GB).
2. Gemma (local) reads the error and confirms it's a VRAM problem.
3. Gemini (cloud) calls the RunPod tool, sees real current GPU pricing, and
   recommends the cheapest offer with enough VRAM.
4. If the fix is within policy, it auto-upgrades and reruns with no
   prompt. If it's outside policy, a phone push notification fires with an
   Approve button.
5. On success, the fix is remembered and Gemini streams a short incident
   postmortem live.
6. Run the same failure again - step 3 is skipped, the agent reuses the fix
   instantly.

## Future roadmap

The incident memory already scales to concurrent writers via SQLite - the
orchestration loop is still single-job. Next steps:
run the loop async per-job so a fleet can be watched concurrently by
default; merge the predictive path into the main loop instead of a
separate entry point; widen the failure taxonomy past VRAM (spot
preemption, environment/dependency errors, bad input data - each needs its
own fix, distinct from a hardware upgrade); let Gemma propose a
free fix (smaller batch size, gradient checkpointing) before Gemini
proposes spending money on new hardware; for failure classes outside this
agent's scope, act as an MCP client and hand off to a specialized
diagnostic tool instead of reimplementing every failure type in-house.

## License

MIT - see [LICENSE](./LICENSE).
