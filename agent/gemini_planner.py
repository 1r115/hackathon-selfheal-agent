"""Cloud-side planning using Gemini 3.7 Flash with tool use + structured output.

Takes Gemma's local failure classification, calls out to the RunPod tool to
see real current GPU pricing/availability, and reasons about the cheapest
offer that resolves the failure. Produces a structured plan but never
executes it — anything that spends money is left for a human to approve.
"""
import json
import os

from google import genai
from google.genai import types

from runpod_tool import list_gpu_offers

MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.7-flash")

CLASSIFY_SCHEMA = {
    "type": "object",
    "properties": {
        "is_resource_failure": {"type": "boolean"},
        "resource_type": {"type": "string", "enum": ["vram", "gpu_count", "none"]},
        "required_amount_gb": {"type": "integer"},
        "confidence": {"type": "string", "enum": ["low", "medium", "high"]},
        "explanation": {"type": "string"},
    },
    "required": ["is_resource_failure", "resource_type", "required_amount_gb", "confidence", "explanation"],
}


def classify_with_gemini(log_text: str) -> dict:
    """Second opinion when Gemma's local classification wasn't confident.

    Same job as gemma_classifier.classify_failure, same output shape — but
    using a stronger cloud model, the way a human would ask a senior
    colleague when they're not sure what they're looking at.
    """
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    prompt = (
        "A local classifier looked at this failed job's output and wasn't "
        "confident about the cause. Take a closer look and decide whether "
        "this is a GPU resource (VRAM/GPU count) problem, as opposed to an "
        "ordinary software bug.\n\nJob output:\n---\n"
        f"{log_text.strip()[-4000:]}\n---"
    )
    response = client.models.generate_content(
        model=MODEL,
        contents=[types.Content(role="user", parts=[types.Part(text=prompt)])],
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=CLASSIFY_SCHEMA,
        ),
    )
    return json.loads(response.text)


LIST_OFFERS_DECLARATION = types.FunctionDeclaration(
    name="list_gpu_offers",
    description="List currently available GPU offers on RunPod with at least the given VRAM, cheapest first.",
    parameters={
        "type": "object",
        "properties": {
            "min_vram_gb": {"type": "integer", "description": "Minimum VRAM required, in GB"},
        },
        "required": ["min_vram_gb"],
    },
)

PLAN_SCHEMA = {
    "type": "object",
    "properties": {
        "needs_upgrade": {"type": "boolean"},
        "selected_offer_id": {"type": "string"},
        "selected_offer_name": {"type": "string"},
        "vram_gb": {"type": "integer"},
        "price_per_hr_usd": {"type": "number"},
        "reasoning": {"type": "string"},
        "requires_human_approval": {"type": "boolean"},
    },
    "required": [
        "needs_upgrade", "selected_offer_id", "selected_offer_name",
        "vram_gb", "price_per_hr_usd", "reasoning", "requires_human_approval",
    ],
}


MAX_FUNCTION_CALL_ROUNDS = 4


def _plan_upgrade_once(classification: dict) -> dict:
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

    system_instruction = (
        "You are an infrastructure planning agent. A job just failed on a GPU "
        "instance. A local classifier already determined why. Your job: call "
        "list_gpu_offers to see real, currently-priced GPU options, then pick "
        "the CHEAPEST one that satisfies the VRAM requirement. Always set "
        "requires_human_approval to true — you plan, a human decides whether "
        "to actually spend money."
    )
    user_message = (
        f"Local failure classification from Gemma:\n{json.dumps(classification, indent=2)}\n\n"
        "Find and recommend the cheapest GPU offer that resolves this."
    )

    contents = [types.Content(role="user", parts=[types.Part(text=user_message)])]
    tool = types.Tool(function_declarations=[LIST_OFFERS_DECLARATION])

    # Loop rather than assuming exactly one function-call round — Gemini can
    # legitimately call the tool more than once before returning a final answer.
    for _ in range(MAX_FUNCTION_CALL_ROUNDS):
        response = client.models.generate_content(
            model=MODEL,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                tools=[tool],
                response_mime_type="application/json",
                response_schema=PLAN_SCHEMA,
            ),
        )
        candidate = response.candidates[0]
        function_call_part = next(
            (p for p in candidate.content.parts if getattr(p, "function_call", None)), None
        )
        if not function_call_part:
            return json.loads(response.text)

        call = function_call_part.function_call
        args = dict(call.args)
        result = list_gpu_offers(min_vram_gb=int(args.get("min_vram_gb", 0)))

        contents.append(candidate.content)
        contents.append(types.Content(
            role="user",
            parts=[types.Part(function_response=types.FunctionResponse(
                name="list_gpu_offers",
                response={"offers": result},
            ))],
        ))

    raise RuntimeError(f"Gemini did not return a final plan after {MAX_FUNCTION_CALL_ROUNDS} tool-call rounds")


def plan_upgrade(classification: dict) -> dict:
    """Given Gemma's local classification, ask Gemini to pick a real upgrade offer.

    Retries once on failure — occasional API hiccups shouldn't take down a
    live demo when the fix is just "ask again."
    """
    try:
        return _plan_upgrade_once(classification)
    except Exception as first_error:
        print(f"[gemini_planner] plan_upgrade failed once ({first_error}), retrying...")
        return _plan_upgrade_once(classification)


def stream_postmortem(classification: dict, plan: dict) -> str:
    """Stream a short incident writeup live, token by token, as Gemini generates it.

    Plain text (not JSON) specifically so streaming looks clean in a
    terminal demo — printing partial JSON tokens live is not a good look.
    """
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    prompt = (
        "Write a 2-3 sentence incident postmortem for an on-call engineer. "
        f"Failure: {json.dumps(classification)}. "
        f"Fix applied: upgraded to {plan['selected_offer_name']} "
        f"({plan['vram_gb']}GB VRAM) at ${plan['price_per_hr_usd']}/hr. "
        "Be concise and factual, no headers, no markdown."
    )
    full_text = ""
    for chunk in client.models.generate_content_stream(
        model=MODEL,
        contents=[types.Content(role="user", parts=[types.Part(text=prompt)])],
    ):
        if chunk.text:
            print(chunk.text, end="", flush=True)
            full_text += chunk.text
    print()
    return full_text


if __name__ == "__main__":
    sample_classification = {
        "is_resource_failure": True,
        "resource_type": "vram",
        "required_amount_gb": 40,
        "confidence": "high",
        "explanation": "CUDA OOM while allocating activation buffers.",
    }
    print(json.dumps(plan_upgrade(sample_classification), indent=2))
