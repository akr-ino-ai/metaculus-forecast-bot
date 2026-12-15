"""
Offline check of the GitHub workflow settings (independent review r1, 2026-12-01).

Run from the repo root:  python tools/test_workflows.py
"""
import os
import re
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


SECONDARY_SECRET = "${{ secrets.METACULUS_TOKEN_SECONDARY }}"

for name, publishes, schedule, secrets_used in [
    # Only the tournament workflow runs on a schedule (enabled 2026-12-13 with approval).
    # The second bot's token (design 08, section E) is passed to the tournament and the test
    # workflows only; the Metaculus Cup workflow never gets it.
    ("run_bot_on_tournament.yaml", "true", ["13,33,53 * * * *"],
     {"METACULUS_TOKEN", "METACULUS_TOKEN_SECONDARY", "ANTHROPIC_API_KEY"}),
    ("run_bot_on_metaculus_cup.yaml", None, None, {"METACULUS_TOKEN", "ANTHROPIC_API_KEY"}),
    ("test_bot.yaml", "${{ inputs.publish }}", None,
     {"METACULUS_TOKEN", "METACULUS_TOKEN_SECONDARY", "ANTHROPIC_API_KEY"}),
]:
    wf = load(name)
    env = run_step_env(wf)
    job = wf["jobs"]["forecast_job"]
    check(f"{name}: PUBLISH_TO_METACULUS is {publishes!r}", env.get("PUBLISH_TO_METACULUS") == publishes)
    check(f"{name}: has timeout-minutes", isinstance(job.get("timeout-minutes"), int))
    check(f"{name}: permissions are read-only", wf.get("permissions") == {"contents": "read"})
    check(f"{name}: only the secrets it uses",
          {k for k, v in env.items() if "secrets." in str(v)} == secrets_used)
    check(f"{name}: METACULUS_TOKEN_SECONDARY is " + ("passed from its secret" if "METACULUS_TOKEN_SECONDARY" in secrets_used
                                                       else "not passed"),
          (env.get("METACULUS_TOKEN_SECONDARY") == SECONDARY_SECRET) if "METACULUS_TOKEN_SECONDARY" in secrets_used
          else ("METACULUS_TOKEN_SECONDARY" not in env))
    check(f"{name}: each secret goes to the variable of the same name",
          all(v == "${{ secrets.%s }}" % k for k, v in env.items() if "secrets." in str(v)))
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

# Scoreboard workflow (design 08, section E): manual, read-only, no model key, artifact kept 90 days.
if not os.path.exists(".github/workflows/scoreboard.yaml"):
    check("scoreboard.yaml exists", False)
    print("\nfailures:", failures)
    sys.exit(1)
with open(".github/workflows/scoreboard.yaml", encoding="utf-8") as f:
    sb_text = f.read()
wf = yaml.safe_load(sb_text)
triggers = wf[True] or {}
check("scoreboard.yaml: workflow_dispatch is the only trigger", set(triggers) == {"workflow_dispatch"})
tournament_input = ((triggers.get("workflow_dispatch") or {}).get("inputs") or {}).get("tournament") or {}
check("scoreboard.yaml: input 'tournament' defaults to minibench", tournament_input.get("default") == "minibench")
check("scoreboard.yaml: permissions are read-only", wf.get("permissions") == {"contents": "read"})
check("scoreboard.yaml: exactly one job", len(wf["jobs"]) == 1)
sb_job = next(iter(wf["jobs"].values()))
check("scoreboard.yaml: timeout is 30 minutes", sb_job.get("timeout-minutes") == 30)
check("scoreboard.yaml: no ANTHROPIC_API_KEY anywhere (no model, no cost)", "ANTHROPIC_API_KEY" not in sb_text
      and "anthropic" not in sb_text.lower())
check("scoreboard.yaml: the only secrets are the two Metaculus tokens",
      set(re.findall(r"secrets\.(\w+)", sb_text)) == {"METACULUS_TOKEN", "METACULUS_TOKEN_SECONDARY"})
run_steps = [st for st in sb_job["steps"] if "run" in st]
check("scoreboard.yaml: no ${{ }} inside any run: script (inputs go through env)",
      run_steps and all("${{" not in st["run"] for st in run_steps))
score_step = next((st for st in run_steps if "scoreboard" in st["run"]), None)
check("scoreboard.yaml: a step runs tools/scoreboard.py", score_step is not None and "tools/scoreboard.py" in score_step["run"])
if score_step is not None:
    sb_env = score_step.get("env", {})
    check("scoreboard.yaml: that step gets both tokens and the tournament from env",
          sb_env.get("METACULUS_TOKEN") == "${{ secrets.METACULUS_TOKEN }}"
          and sb_env.get("METACULUS_TOKEN_SECONDARY") == SECONDARY_SECRET
          and any("inputs.tournament" in str(v) for v in sb_env.values()))
    env_name = next((k for k, v in sb_env.items() if "inputs.tournament" in str(v)), None)
    check("scoreboard.yaml: the script reads the tournament from that env variable (quoted)",
          env_name is not None and ('"$' + env_name + '"') in score_step["run"])
check("scoreboard.yaml: no other step sees a secret",
      all("secrets." not in str(st) for st in sb_job["steps"] if st is not score_step))
check("scoreboard.yaml: nothing is written to the step summary", "GITHUB_STEP_SUMMARY" not in sb_text)
uploads = [st for st in sb_job["steps"] if str(st.get("uses", "")).startswith("actions/upload-artifact")]
check("scoreboard.yaml: result is uploaded as an artifact kept 90 days",
      len(uploads) == 1 and (uploads[0].get("with") or {}).get("retention-days") == 90)
check("scoreboard.yaml: the artifact holds the scoreboard files", len(uploads) == 1 and "scoreboard" in str((uploads[0].get("with") or {}).get("path", "")))
check("scoreboard.yaml: does not post or write anywhere else (no publish variable, no git push)",
      "PUBLISH_TO_METACULUS" not in sb_text and "git push" not in sb_text)

print("\nfailures:", failures)
sys.exit(1 if failures else 0)
