"""MCP server exposing the self-healing agent as tools any MCP-compatible
agent can call directly - no CLI, no human typing a command.

This is the answer to "how does an agent use this": the agent's own
toolset includes these functions the same way it has any other tool,
discovered and called over the standard protocol agents already use.

Run: python agent/mcp_server.py
Then point any MCP client (Claude Desktop, another agent framework, etc.)
at it via stdio.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from mcp.server.mcpserver import MCPServer

from prefilter import classify_fast
from gemma_classifier import classify_failure
from gemini_planner import plan_upgrade, classify_with_gemini
from runpod_tool import list_gpu_offers
from policy import within_policy, MAX_PRICE_PER_HR_USD, MAX_AUTO_HEALS_PER_JOB
from memory import signature_for, lookup, remember

mcp = MCPServer("selfheal-agent")


@mcp.tool()
def diagnose_gpu_failure(log_text: str) -> str:
    """Diagnose whether a failed job's log indicates a GPU resource problem
    (VRAM/GPU count) as opposed to an ordinary code bug. Uses a fast
    classical pre-filter first, falls back to a local model, escalates to a
    cloud model only if still uncertain. Returns JSON with is_resource_failure,
    resource_type, required_amount_gb, confidence, and explanation."""
    classification = classify_fast(log_text)
    if not classification:
        classification = classify_failure(log_text)
        if classification.get("confidence") != "high":
            classification = classify_with_gemini(log_text)
    return json.dumps(classification)


@mcp.tool()
def list_available_gpus(min_vram_gb: int = 0) -> str:
    """List real, currently-priced GPU offers with at least min_vram_gb VRAM,
    cheapest first. Returns JSON array of offers."""
    return json.dumps(list_gpu_offers(min_vram_gb=min_vram_gb))


@mcp.tool()
def plan_gpu_fix(classification_json: str) -> str:
    """Given a diagnosis from diagnose_gpu_failure (as a JSON string), plan a
    fix: check incident memory for a known-working fix first, otherwise ask
    Gemini to pick the cheapest real GPU offer that resolves it. Returns a
    JSON plan with the recommended offer, price, and reasoning."""
    classification = json.loads(classification_json)
    signature = signature_for(classification)
    remembered = lookup(signature)
    if remembered:
        return json.dumps({**remembered, "source": "incident_memory"})
    plan = plan_upgrade(classification)
    return json.dumps({**plan, "source": "gemini"})


@mcp.tool()
def check_policy(plan_json: str, heals_so_far: int = 0) -> str:
    """Check whether a plan (from plan_gpu_fix, as a JSON string) is within
    the pre-approved budget (max $/hr, max auto-heals per job). If not, the
    calling agent should get human approval before acting - this tool never
    approves spending on its own. Returns JSON with 'within_policy' and 'reason'."""
    plan = json.loads(plan_json)
    ok, reason = within_policy(plan, heals_so_far)
    return json.dumps({
        "within_policy": ok,
        "reason": reason,
        "policy_ceiling_usd_per_hr": MAX_PRICE_PER_HR_USD,
        "max_auto_heals": MAX_AUTO_HEALS_PER_JOB,
    })


@mcp.tool()
def remember_fix(classification_json: str, plan_json: str) -> str:
    """Record that a plan successfully fixed a failure, so future identical
    failures can reuse it instantly without calling Gemini again."""
    classification = json.loads(classification_json)
    plan = json.loads(plan_json)
    signature = signature_for(classification)
    remember(signature, plan)
    return json.dumps({"remembered": True, "signature": signature})


if __name__ == "__main__":
    mcp.run()
