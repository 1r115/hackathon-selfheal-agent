"""Push a real notification to a human's phone when a fix falls outside policy.

Uses ntfy.sh (https://ntfy.sh) — a free public push notification service,
no account or API key needed. Install the ntfy app and subscribe to your
topic to receive these on your phone.

The alert includes a tappable "Approve" action button that posts straight
back to a second topic, which we poll for — so approval can happen from the
phone itself, with a terminal fallback if nothing comes back in time.
"""
import os
import time

import requests

NTFY_BASE = "https://ntfy.sh"
ALERT_TOPIC = os.environ.get("NTFY_TOPIC", "selfheal-agent-demo-alert")
APPROVAL_TOPIC = f"{ALERT_TOPIC}-approve"

POLL_TIMEOUT_SECONDS = 45
POLL_INTERVAL_SECONDS = 2


def send_approval_request(plan: dict, reason: str) -> None:
    message = (
        f"Upgrade needed: {plan['selected_offer_name']} "
        f"(${plan['price_per_hr_usd']}/hr) — {reason}. "
        f"Reason: {plan['reasoning']}"
    )
    requests.post(
        f"{NTFY_BASE}/{ALERT_TOPIC}",
        data=message.encode("utf-8"),
        headers={
            "Title": "Self-healing agent needs approval",
            "Priority": "high",
            "Tags": "warning,moneybag",
            "Actions": (
                f"http, Approve, {NTFY_BASE}/{APPROVAL_TOPIC}, "
                f"method=POST, body=approved"
            ),
        },
        timeout=10,
    )
    print(f"\n[notifier] Pushed approval request to phone (topic: {ALERT_TOPIC})")
    print(f"[notifier] Subscribe once at: {NTFY_BASE}/{ALERT_TOPIC}")


def wait_for_phone_approval(since_epoch: float) -> bool | None:
    """Poll the approval topic. Returns True/False on a response, None on timeout."""
    deadline = time.time() + POLL_TIMEOUT_SECONDS
    print(f"[notifier] Waiting up to {POLL_TIMEOUT_SECONDS}s for a phone approval...")
    while time.time() < deadline:
        try:
            resp = requests.get(
                f"{NTFY_BASE}/{APPROVAL_TOPIC}/json",
                params={"poll": "1", "since": int(since_epoch)},
                timeout=10,
            )
            for line in resp.text.strip().splitlines():
                if '"message"' in line and "approved" in line.lower():
                    return True
        except requests.RequestException:
            pass
        time.sleep(POLL_INTERVAL_SECONDS)
    return None


if __name__ == "__main__":
    fake_plan = {
        "selected_offer_name": "H100 80GB PCIe",
        "price_per_hr_usd": 2.79,
        "reasoning": "cheapest offer with enough VRAM",
    }
    send_approval_request(fake_plan, "exceeds $3.00/hr policy ceiling")
    result = wait_for_phone_approval(since_epoch=time.time())
    print("Approved!" if result else "No response in time.")
