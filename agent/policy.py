"""The human-set boundary the agent operates inside — approved once, upfront.

The agent heals autonomously as long as a proposed fix stays within this
policy. If a fix would cost more than the ceiling, or the job has already
been auto-healed too many times, it pauses and asks a human instead of
guessing. This is the same shape as any real autoscaler: no per-action
approval, but a hard budget/rate limit a human set in advance.
"""

MAX_PRICE_PER_HR_USD = 3.00   # never auto-upgrade to something pricier than this
MAX_AUTO_HEALS_PER_JOB = 2    # give up and ask a human after this many auto-heals


def within_policy(plan: dict, heals_so_far: int) -> tuple[bool, str]:
    if heals_so_far >= MAX_AUTO_HEALS_PER_JOB:
        return False, f"already auto-healed {heals_so_far} times (limit {MAX_AUTO_HEALS_PER_JOB})"
    if plan["price_per_hr_usd"] > MAX_PRICE_PER_HR_USD:
        return False, f"${plan['price_per_hr_usd']}/hr exceeds policy ceiling of ${MAX_PRICE_PER_HR_USD}/hr"
    return True, "within policy"
