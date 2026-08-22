# Self-Healing Compute Agent

A job fails because its GPU doesn't have enough VRAM. Instead of a human
digging through logs, shopping for a bigger instance, and relaunching by
hand, this agent does it — triages locally, escalates when unsure, plans a
fix using real live GPU pricing, remembers what worked, and only stops for a
human when it's about to spend money.

## Problem

Debugging a resource failure (OOM, wrong GPU class, insufficient VRAM) and
picking a replacement instance is repetitive, log-format-dependent, and
usually done by a human staring at a stack trace and a cloud pricing page —
made worse by the fact that nobody's watching a job that fails overnight or
while you're away. It's exactly the "terminal debugging / automated
infrastructure operator" pattern: tedious for a human to babysit, tractable
for an agent that can reliably tell a *resource* failure from an ordinary
*code* bug and reason about which of several live options actually fixes it.

## Architecture

```mermaid
flowchart TD
  A[Job runs, fails] --> B["Gemma 4 (local, via Ollama)\nclassifies the failure"]
  B -- low confidence --> B2["Gemini 3.7 Flash\nsecond opinion"]
  B2 --> C
  B -- high confidence --> C{Resource failure?}
  C -- no --> STOP[Stop — a bigger GPU won't fix this]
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

- **Gemma 4** runs locally (Ollama, `gemma4:e2b`) on the same machine as the
  failed job — fast, private, first-pass triage on raw log/stderr text, no
  data leaves the machine for this step.
- **Confidence-based escalation.** When Gemma isn't confident, the agent
  doesn't guess — it asks Gemini for a second opinion on the same log, the
  way a human unsure what they're looking at asks a more senior colleague
  instead of proceeding on a hunch.
- **Incident memory.** A SQLite-backed cache of failure-signature →
  fix-that-worked (concurrency-safe by construction — verified with 20
  simultaneous writers, zero lost rows). A repeat failure skips Gemini
  entirely and reuses the known fix instantly.
- **Gemini 3.7 Flash** does the harder reasoning for a new failure: calls a
  tool (`list_gpu_offers`) to fetch real, currently-priced GPU options from
  RunPod's public API, picks the cheapest one that satisfies the
  requirement, and returns a structured plan.
- **Bounded autonomy, not per-action approval.** A human sets a policy once
  up front (max $/hr, max auto-heals per job — `agent/policy.py`). Inside
  that policy the agent heals fully autonomously, no prompt. Outside it, it
  pushes a real phone notification (ntfy) with a tappable Approve button the
  agent's own poll loop picks up, falling back to a terminal prompt if
  nothing comes back in time.
- **Streamed incident postmortem.** Once healed, Gemini writes a short
  writeup of what broke and what fixed it, streamed live token-by-token —
  not a blocking wait for a full response.

## Why Gemini + Gemma, not just one

The steps have genuinely different requirements. Local triage needs to be
fast, run on arbitrary/private log data, and doesn't need much reasoning
depth — a good fit for a small local model. Picking the best of several live
GPU offers against a cost objective, giving a second opinion when the local
model is unsure, and writing a coherent postmortem are harder reasoning
tasks better suited to a larger cloud model. This isn't an arbitrary split —
it's cloud reasoning and tool use where that's the right tool, local/private
execution where that's the right tool, escalating between them exactly when
a human would.

## Setup

```bash
# 1. Local model
brew install ollama
brew services start ollama
ollama pull gemma4:e2b

# 2. Python deps
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 3. Credentials
cp .env.example .env
# fill in GEMINI_API_KEY (https://aistudio.google.com/apikey)
# RUNPOD_API_KEY is optional — falls back to a small fixture offer list if unset
# NTFY_TOPIC — pick a random topic name, see comment in .env.example
export $(cat .env | grep -v '^#' | xargs)

# 4. (optional) install the ntfy app and subscribe to your NTFY_TOPIC to see
#    phone approval requests: https://ntfy.sh/app

# 5. Run the demo
python3 agent/orchestrator.py
```

## What you'll see

1. A simulated training job runs on a 16GB instance and fails with a
   realistic CUDA out-of-memory error (it needs 40GB).
2. Gemma (local) reads the error and confirms it's a VRAM problem.
3. Gemini (cloud) calls the RunPod tool, sees real current GPU pricing, and
   recommends the cheapest offer with enough VRAM.
4. If the fix is within your pre-set policy, it auto-upgrades and reruns —
   no prompt. If it's outside policy, your phone gets a real push
   notification with an Approve button.
5. On success, the fix is remembered and Gemini streams a short incident
   postmortem live.
6. Run the exact same failure again and watch step 3 disappear entirely —
   the agent recognizes it and reuses the fix instantly.

## Future roadmap

The incident memory already scales to concurrent writers (SQLite, not a
plain JSON file) — what's still single-job is the orchestration loop itself.
Beyond one job at a time: run the loop async per-job so a fleet of jobs can
be watched concurrently; watch via streaming log output instead of waiting
for a process to exit (catches stalls, not just crashes); widen the failure
taxonomy past VRAM (spot preemption, environment/dependency errors, bad
input data — each a different kind of self-healing, not just "bigger
machine"); let Gemma propose a *free* fix (smaller batch size, gradient
checkpointing) before Gemini ever proposes spending money on new hardware.

## License

MIT — see [LICENSE](./LICENSE).
