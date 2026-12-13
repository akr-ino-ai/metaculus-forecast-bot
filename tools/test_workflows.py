"""
Offline check of the GitHub workflow settings (independent review r1, 2026-12-01).

Run from the repo root:  python tools/test_workflows.py
"""
import sys

import yaml

failures = []


def check(name, cond):
    print(("PASS " if cond else "FAIL ") + name)
    if not cond:
        failures.append(name)


def load(name):
    with open(f".github/workflows/{name}", encoding="utf-8") as f:
        return yaml.safe_load(f)


def run_step_env(wf):
    steps = wf["jobs"]["forecast_job"]["steps"]
    return next(s for s in steps if s.get("name") == "Run bot").get("env", {})


for name, publishes, schedule in [
    # Only the tournament workflow runs on a schedule (enabled 2026-12-13 with approval).
    ("run_bot_on_tournament.yaml", "true", ["13,33,53 * * * *"]),
    ("run_bot_on_metaculus_cup.yaml", None, None),
    ("test_bot.yaml", "${{ inputs.publish }}", None),
]:
    wf = load(name)
    env = run_step_env(wf)
    job = wf["jobs"]["forecast_job"]
    check(f"{name}: PUBLISH_TO_METACULUS is {publishes!r}", env.get("PUBLISH_TO_METACULUS") == publishes)
    check(f"{name}: has timeout-minutes", isinstance(job.get("timeout-minutes"), int))
    check(f"{name}: permissions are read-only", wf.get("permissions") == {"contents": "read"})
    check(f"{name}: only the secrets it uses",
          {k for k, v in env.items() if "secrets." in str(v)} == {"METACULUS_TOKEN", "ANTHROPIC_API_KEY"})
    # yaml parses the key "on" as True.
    triggers = wf[True] or {}
    check(f"{name}: no pull_request trigger", "pull_request" not in triggers)
    crons = [s.get("cron") for s in triggers["schedule"]] if "schedule" in triggers else None
    check(f"{name}: schedule is {schedule!r}", crons == schedule)

wf = load("review_bot.yaml")
job = wf["jobs"]["review_job"]
check("review_bot.yaml: has timeout-minutes", isinstance(job.get("timeout-minutes"), int))
check("review_bot.yaml: permissions are read-only", wf.get("permissions") == {"contents": "read"})
review_step = next(s for s in job["steps"] if s.get("name") == "Review forecasts")
check("review_bot.yaml: inputs are not pasted into the script", "${{" not in review_step["run"])

print("\nfailures:", failures)
sys.exit(1 if failures else 0)
