"""
Offline test: the main bot (main.py) behaves exactly as before when the second bot is added
(design 08, sections B and F).

main.py's __main__ block is run with runpy. Everything that would touch the network or a model is
replaced by a deterministic fake:
  - MetaculusClient: the open-question list and the post_* methods (class level),
  - GeneralLlm.invoke, forecasting_tools.structure_output, claude_research.research_with_web_search.
One question of each kind (binary, multiple choice, numeric, discrete, date) goes through.

Expected values are recorded from the unchanged main.py (commit 21499d9):
    python tools/test_primary_unchanged.py --record
and a normal run compares against tools/fixtures/primary_unchanged.json. What is compared per
scenario: the tournaments asked, every post (prediction values, comment text, private flag),
every model call (count, model, prompt hash), every structure_output call, every research
call, the printed output, and the final exception (if any). Volatile parts (today's date,
minutes, cost, memory addresses) are normalized. Lines that mention "[secondary" are left out
of the comparison because the second bot is allowed to print its own status line.

Second-bot cases put a fake `secondary_bot` module into sys.modules (or None, which makes the
import fail) and check that the main bot's posts and its final exception are unchanged, and that
the second bot is called with the right arguments, also after a main-bot failure.
Exit codes are checked in child processes (--child NAME).

Run from the repo root:  python tools/test_primary_unchanged.py [--record]
"""
import contextlib
import hashlib
import io
import json
import logging
import os
import re
import runpy
import socket
import subprocess
import sys
import types
from datetime import datetime, timezone

ROOT = os.getcwd()
sys.path.insert(0, ROOT)
FIXTURE = os.path.join(ROOT, "tools", "fixtures", "primary_unchanged.json")
RECORD_COMMIT = "21499d9"

# Dummy values only so the environment check passes.
os.environ["METACULUS_TOKEN"] = "offline-check-not-a-real-token"
os.environ["ANTHROPIC_API_KEY"] = "offline-check-not-a-real-key"
os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
for k in ("PUBLISH_TO_METACULUS", "INCLUDE_SEASONAL_TOURNAMENT", "METACULUS_TOKEN_SECONDARY",
          "RESEARCH_SEARCH_TOOL", "RESEARCH_MAX_SEARCHES"):
    os.environ.pop(k, None)

# Hard guarantee: refuse every outgoing connection (same guard as tools/check_bot_offline.py).
_LOOPBACK = {"127.0.0.1", "::1", "localhost"}
_real_connect = socket.socket.connect
blocked_attempts = []


def _guarded_connect(self, address, *args, **kwargs):
    if isinstance(address, tuple) and len(address) >= 1 and address[0] in _LOOPBACK:
        return _real_connect(self, address, *args, **kwargs)
    blocked_attempts.append(address)
    raise RuntimeError(f"network blocked by offline check: {address!r}")


def _blocked(address=None, *args, **kwargs):
    blocked_attempts.append(address)
    raise RuntimeError(f"network blocked by offline check: {address!r}")


socket.socket.connect = _guarded_connect
socket.socket.connect_ex = _guarded_connect
socket.create_connection = _blocked

from bot_helpers import silence_noisy_dependencies  # noqa: E402

silence_noisy_dependencies()
import forecasting_tools  # noqa: E402
from forecasting_tools import (  # noqa: E402
    BinaryPrediction, BinaryQuestion, DateQuestion, DatePercentile, DiscreteQuestion, ForecastReport,
    GeneralLlm, MetaculusClient, MultipleChoiceQuestion, NumericQuestion, Percentile, PredictedOptionList,
)
from forecasting_tools.data_models.multiple_choice_report import PredictedOption  # noqa: E402
from forecasting_tools.data_models.questions import QuestionState  # noqa: E402
import claude_research  # noqa: E402

failures = []


def check(name, cond, detail=""):
    print(("PASS " if cond else "FAIL ") + name + (f"  [{detail}]" if (detail and not cond) else ""))
    if not cond:
        failures.append(name)


# ------------------------------------------------------------------ fake world
STATE = None
TODAY = datetime.now().strftime("%Y-%m-%d")
MINIBENCH = MetaculusClient.CURRENT_MINIBENCH_ID
SEASONAL = MetaculusClient.CURRENT_AI_COMPETITION_ID
CUP = MetaculusClient.CURRENT_METACULUS_CUP_ID
TEST_AREA = "bot-testing-area"
BASE_OF = {MINIBENCH: 10, TEST_AREA: 10, SEASONAL: 20, CUP: 30}


def norm(text):
    text = str(text).replace(TODAY, "<TODAY>")
    text = re.sub(r"\*Time Spent\*: [\d.]+ minutes", "*Time Spent*: <T> minutes", text)
    text = re.sub(r"\*Total Cost\*: \$[\d.e-]+ \(estimated\)", "*Total Cost*: <C> (estimated)", text)
    text = re.sub(r"0x[0-9a-fA-F]{6,}", "0x<ADDR>", text)
    return text


def fingerprint(text):
    text = norm(text)
    return {"sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(), "len": len(text), "head": text[:100]}


def make_questions(base):
    common = dict(background_info="background text", resolution_criteria="criteria text",
                  fine_print="fine print text", already_forecasted=False, state=QuestionState.OPEN)

    def url(i):
        return f"https://www.metaculus.com/questions/{base + i}"

    return [
        BinaryQuestion(question_text=f"[{base}-binary] Will it happen?", id_of_post=base + 1,
                       id_of_question=base + 101, page_url=url(1), **common),
        MultipleChoiceQuestion(question_text=f"[{base}-mc] Which colour?", id_of_post=base + 2,
                               id_of_question=base + 102, page_url=url(2),
                               options=["Red", "Green", "Blue"], **common),
        NumericQuestion(question_text=f"[{base}-numeric] How many widgets?", id_of_post=base + 3,
                        id_of_question=base + 103, page_url=url(3), lower_bound=0.0, upper_bound=100.0,
                        open_lower_bound=True, open_upper_bound=True, zero_point=None, cdf_size=201,
                        unit_of_measure="widgets", **common),
        DiscreteQuestion(question_text=f"[{base}-discrete] How many events?", id_of_post=base + 4,
                         id_of_question=base + 104, page_url=url(4), lower_bound=-0.5, upper_bound=9.5,
                         open_lower_bound=False, open_upper_bound=True, zero_point=None, cdf_size=11,
                         unit_of_measure="events", **common),
        DateQuestion(question_text=f"[{base}-date] When will it happen?", id_of_post=base + 5,
                     id_of_question=base + 105, page_url=url(5),
                     lower_bound=datetime(2026, 1, 1, tzinfo=timezone.utc),
                     upper_bound=datetime(2027, 1, 1, tzinfo=timezone.utc),
                     open_lower_bound=True, open_upper_bound=True, zero_point=None, cdf_size=201, **common),
    ]


def tag_of(text):
    m = re.search(r"\[(\d+)-(binary|mc|numeric|discrete|date)\]", text)
    return (int(m.group(1)), m.group(2)) if m else (None, None)


class State:
    def __init__(self, scenario):
        self.scenario = scenario
        self.tournaments = []
        self.posts = []
        self.llm_calls = []
        self.structure_calls = []
        self.research_calls = []
        self.unexpected = []
        self.secondary_calls = []
        self.stdout = io.StringIO()


async def fake_invoke(self, prompt, system_prompt=None):
    STATE.llm_calls.append({"model": str(self.model), "system": system_prompt is not None,
                            **fingerprint(prompt)})
    base, kind = tag_of(prompt)
    if prompt.lstrip().startswith("Please summarize"):
        return f"Summary of the research for {base}-{kind}."
    return f"Reasoning for [{base}-{kind}]. Final answer follows."


async def fake_structure_output(text_to_structure, output_type, model=None, num_validation_samples=1,
                                allowed_tries=3, additional_instructions=None):
    base, kind = tag_of(text_to_structure)
    STATE.structure_calls.append({
        "output_type": str(output_type), "model": str(getattr(model, "model", model)),
        "samples": num_validation_samples, "tries": allowed_tries,
        "text": fingerprint(text_to_structure), "instructions": fingerprint(additional_instructions or ""),
    })
    if STATE.scenario.get("failure") and kind == "numeric" and base == 10:
        raise ValueError("fake parse failure")
    if output_type is BinaryPrediction:
        return BinaryPrediction(prediction_in_decimal=0.37)
    if output_type is PredictedOptionList:
        return PredictedOptionList(predicted_options=[
            PredictedOption(option_name="Red", probability=0.5),
            PredictedOption(option_name="Green", probability=0.3),
            PredictedOption(option_name="Blue", probability=0.2)])
    if output_type == list[Percentile]:
        vals = [10, 20, 35, 50, 70, 85] if kind == "numeric" else [0, 1, 2, 3, 5, 7]
        return [Percentile(percentile=p, value=float(v)) for p, v in zip((0.1, 0.2, 0.4, 0.6, 0.8, 0.9), vals)]
    if output_type == list[DatePercentile]:
        months = [2, 3, 5, 7, 9, 11]
        return [DatePercentile(percentile=p, value=datetime(2026, m, 15, tzinfo=timezone.utc))
                for p, m in zip((0.1, 0.2, 0.4, 0.6, 0.8, 0.9), months)]
    raise AssertionError(f"unexpected output type {output_type}")


async def fake_research(prompt, *, model=None, effort=None, max_searches=None, question_url=None, **kw):
    base, kind = tag_of(prompt)
    STATE.research_calls.append({"model": model, "effort": effort, "max_searches": max_searches,
                                 "question_url": question_url, "extra": sorted(kw), **fingerprint(prompt)})
    return f"Research text for {base}-{kind}."


def fake_open_questions(self, tournament_id, group_question_mode="unpack_subquestions"):
    STATE.tournaments.append(str(tournament_id))
    return make_questions(BASE_OF.get(tournament_id, 40))


def p_binary(self, question_id, prediction_in_decimal):
    STATE.posts.append({"kind": "binary", "question_id": question_id, "value": prediction_in_decimal})


def p_numeric(self, question_id, cdf_values):
    STATE.posts.append({"kind": "numeric", "question_id": question_id,
                        "value": [round(float(v), 10) for v in cdf_values]})


def p_mc(self, question_id, options_with_probabilities):
    STATE.posts.append({"kind": "multiple_choice", "question_id": question_id,
                        "value": dict(options_with_probabilities)})


def p_comment(self, post_id, comment_text, is_private=True, included_forecast=True):
    STATE.posts.append({"kind": "comment", "post_id": post_id, "text": norm(comment_text),
                        "is_private": is_private, "included_forecast": included_forecast})


def other_call(name):
    def f(self, *a, **k):
        STATE.unexpected.append(name)
        raise RuntimeError(f"unexpected call to MetaculusClient.{name}")
    return f


MetaculusClient.get_all_open_questions_from_tournament = fake_open_questions
MetaculusClient.post_binary_question_prediction = p_binary
MetaculusClient.post_numeric_question_prediction = p_numeric
MetaculusClient.post_multiple_choice_question_prediction = p_mc
MetaculusClient.post_question_comment = p_comment
for _name in ("get_current_user_id", "get_question_by_post_id", "get_questions_matching_filter",
              "post_question_link", "_post_question_prediction", "_get_questions_from_api"):
    setattr(MetaculusClient, _name, other_call(_name))
GeneralLlm.invoke = fake_invoke
forecasting_tools.structure_output = fake_structure_output
claude_research.research_with_web_search = fake_research


# ------------------------------------------------------------------ second bot fakes
def install_secondary(mode):
    """absent: no module at all (real one if the repo has it); import_error; ok; raises."""
    sys.modules.pop("secondary_bot", None)
    if mode == "import_error":
        sys.modules["secondary_bot"] = None  # `import secondary_bot` raises ImportError
        return
    if mode in ("ok", "raises"):
        mod = types.ModuleType("secondary_bot")

        class SecondaryStats:
            candidates = posted = fallback = already = not_open = failed = timed_out = 0

        def secondary_token(env=os.environ):
            return "secondary-offline-check-token"

        def run_secondary_safely(**kw):
            reports = kw.get("reports") or []
            captured = kw.get("captured") or []
            STATE.secondary_calls.append({
                "keys": sorted(kw),
                "tournament_id": str(kw.get("tournament_id")),
                "publish": kw.get("publish"),
                "skip_existing": kw.get("skip_existing"),
                "report_post_ids": sorted(r.question.id_of_post for r in reports if isinstance(r, ForecastReport)),
                "n_exceptions": sum(1 for r in reports if isinstance(r, BaseException)),
                "captured": sorted(
                    ({"question_id": q.id_of_question, "kind": type(q).__name__,
                      "is_report_question": any(isinstance(r, ForecastReport) and r.question is q for r in reports),
                      "pairs": [list(p) for p in pairs],
                      "pair_types": sorted({type(x).__name__ for p in pairs for x in p})}
                     for q, pairs in captured), key=lambda d: d["question_id"]),
                "stdout_had_banner": ("Bot submitted" in STATE.stdout.getvalue()
                                      or "produced (dry run)" in STATE.stdout.getvalue()),
                "stdout_had_research_total": "[research total]" in STATE.stdout.getvalue(),
            })
            if mode == "raises":
                raise RuntimeError("secondary exploded")
            return SecondaryStats()

        mod.SecondaryStats, mod.secondary_token, mod.run_secondary_safely = (
            SecondaryStats, secondary_token, run_secondary_safely)
        sys.modules["secondary_bot"] = mod


# ------------------------------------------------------------------ running main.py
def apply_env(sc):
    os.environ["PUBLISH_TO_METACULUS"] = "false" if sc.get("dry_run") else "true"
    if sc.get("seasonal"):
        os.environ["INCLUDE_SEASONAL_TOURNAMENT"] = "true"
    else:
        os.environ.pop("INCLUDE_SEASONAL_TOURNAMENT", None)
    if sc.get("secondary") in ("ok", "raises", "import_error"):
        os.environ["METACULUS_TOKEN_SECONDARY"] = "secondary-offline-check-token"
    else:
        os.environ.pop("METACULUS_TOKEN_SECONDARY", None)
    sys.argv = ["main.py", "--mode", sc.get("mode", "tournament")]


def run_main(sc, propagate=False):
    global STATE
    STATE = State(sc)
    apply_env(sc)
    install_secondary(sc.get("secondary", "absent"))
    outcome = {"kind": "returned"}
    logging.disable(logging.CRITICAL)
    try:
        with contextlib.redirect_stdout(STATE.stdout):
            try:
                runpy.run_path(os.path.join(ROOT, "main.py"), run_name="__main__")
            except SystemExit as e:
                outcome = {"kind": "SystemExit", "code": e.code}
            except BaseException as e:
                if propagate:
                    raise
                outcome = {"kind": "exception", "type": type(e).__name__, "message": norm(str(e))[:3000]}
    finally:
        logging.disable(logging.NOTSET)
    return STATE, outcome


def canon(items):
    return sorted(items, key=lambda d: json.dumps(d, sort_keys=True, default=str))


def record_of(state, outcome):
    stdout = "\n".join(l for l in norm(state.stdout.getvalue()).splitlines() if "secondary" not in l.lower())
    return {
        "tournaments": state.tournaments,
        "posts": canon(state.posts),
        "llm_calls": canon(state.llm_calls),
        "structure_calls": canon(state.structure_calls),
        "research_calls": canon(state.research_calls),
        "stdout": stdout,
        "outcome": outcome,
        "unexpected_calls": state.unexpected,
    }


def diff(a, b, path=""):
    out = []
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out.append(f"{path}/{k}: missing on one side")
            else:
                out += diff(a[k], b[k], f"{path}/{k}")
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append(f"{path}: length {len(a)} != {len(b)}")
        for i, (x, y) in enumerate(zip(a, b)):
            out += diff(x, y, f"{path}[{i}]")
    elif a != b:
        out.append(f"{path}: {str(a)[:120]!r} != {str(b)[:120]!r}")
    return out


# ------------------------------------------------------------------ scenarios
BASE = {
    "tournament": dict(mode="tournament"),
    "tournament_dry_run": dict(mode="tournament", dry_run=True),
    "tournament_seasonal": dict(mode="tournament", seasonal=True),
    "test_questions": dict(mode="test_questions"),
    "metaculus_cup": dict(mode="metaculus_cup"),
    "tournament_one_failure": dict(mode="tournament", failure=True),
}


def main_sha():
    import hashlib as h
    with open(os.path.join(ROOT, "main.py"), "rb") as f:
        data = f.read()
    return h.sha1(b"blob %d\0" % len(data) + data).hexdigest()


if "--record" in sys.argv:
    expected_sha = subprocess.run(["git", "rev-parse", f"{RECORD_COMMIT}:main.py"], capture_output=True,
                                  text=True, cwd=ROOT).stdout.strip()
    if main_sha() != expected_sha:
        print(f"main.py is not identical to commit {RECORD_COMMIT}; refusing to record.")
        sys.exit(2)
    sys.argv.remove("--record")
    scenarios = {}
    for name, sc in BASE.items():
        st, oc = run_main(dict(sc, secondary="absent"))
        scenarios[name] = record_of(st, oc)
        print(f"recorded {name}: {len(st.posts)} posts, {len(st.llm_calls)} model calls, outcome={oc['kind']}")
    os.makedirs(os.path.dirname(FIXTURE), exist_ok=True)
    with open(FIXTURE, "w", encoding="utf-8", newline="\n") as f:
        json.dump({"meta": {"commit": RECORD_COMMIT, "main_py_sha1": expected_sha, "today_placeholder": "<TODAY>"},
                   "scenarios": scenarios}, f, ensure_ascii=False, indent=1, sort_keys=True)
        f.write("\n")
    print("wrote", FIXTURE)
    sys.exit(0)

if "--child" in sys.argv:
    # A child process runs one scenario with the exception left uncaught, so the process exit code
    # is the real exit code of main.py's __main__ block.
    name = sys.argv[sys.argv.index("--child") + 1]
    sc = {
        "failure_absent": dict(BASE["tournament_one_failure"], secondary="absent"),
        "failure_raises": dict(BASE["tournament_one_failure"], secondary="raises"),
        "failure_import_error": dict(BASE["tournament_one_failure"], secondary="import_error"),
        "ok_import_error": dict(BASE["tournament"], secondary="import_error"),
        "ok_raises": dict(BASE["tournament"], secondary="raises"),
    }[name]
    run_main(sc, propagate=True)
    sys.exit(0)

# ------------------------------------------------------------------ normal run
if not os.path.exists(FIXTURE):
    print("FAIL fixture missing: run `python tools/test_primary_unchanged.py --record` on the unchanged main.py")
    sys.exit(1)
with open(FIXTURE, encoding="utf-8") as f:
    FIX = json.load(f)
check("fixture was recorded from main.py of commit %s" % RECORD_COMMIT, FIX["meta"]["commit"] == RECORD_COMMIT)


def compare(label, sc, base_name):
    st, oc = run_main(sc)
    rec = record_of(st, oc)
    d = diff(FIX["scenarios"][base_name], json.loads(json.dumps(rec, default=str)))
    check(f"{label}: identical to the recorded main bot behaviour", not d, "; ".join(d[:4]))
    return st, oc


# Without the second bot: posts, model calls and output as recorded. Each base scenario once.
for name, sc in BASE.items():
    st, oc = compare(f"no second bot / {name}", dict(sc, secondary="absent"), name)

rec = FIX["scenarios"]
check("recorded run posts 5 predictions and 5 comments (one question of each kind)",
      len([p for p in rec["tournament"]["posts"] if p["kind"] != "comment"]) == 5
      and len([p for p in rec["tournament"]["posts"] if p["kind"] == "comment"]) == 5)
check("recorded kinds: binary, multiple_choice, numeric (x3: numeric, discrete, date)",
      sorted(p["kind"] for p in rec["tournament"]["posts"] if p["kind"] != "comment")
      == ["binary", "multiple_choice", "numeric", "numeric", "numeric"])
check("recorded dry run posts nothing", rec["tournament_dry_run"]["posts"] == [])
check("recorded failure run ends with the RuntimeError from log_report_summary",
      rec["tournament_one_failure"]["outcome"]["kind"] == "exception"
      and rec["tournament_one_failure"]["outcome"]["type"] == "RuntimeError"
      and "1 errors occurred while forecasting" in rec["tournament_one_failure"]["outcome"]["message"])
check("recorded: model is called for research (5), summary (5), forecast (5), parse (5)",
      len(rec["tournament"]["research_calls"]) == 5 and len(rec["tournament"]["llm_calls"]) == 10
      and len(rec["tournament"]["structure_calls"]) == 5)

# With the second bot switched on and healthy: main bot unchanged; second bot called properly.
st, oc = compare("second bot on (fake, healthy) / tournament", dict(BASE["tournament"], secondary="ok"), "tournament")
calls = st.secondary_calls
check("second bot is called exactly once", len(calls) == 1)
if len(calls) == 1:
    c = calls[0]
    check("second bot args: reports, captured, tournament_id, publish, skip_existing",
          {"reports", "captured", "tournament_id", "publish", "skip_existing"} <= set(c["keys"])
          and set(c["keys"]) <= {"reports", "captured", "tournament_id", "publish", "skip_existing", "env", "timeout_seconds"})
    check("second bot: MiniBench, publish on, skip existing on",
          (c["tournament_id"], c["publish"], c["skip_existing"]) == (MINIBENCH, True, True))
    check("second bot: gets the 5 reports of this run", c["report_post_ids"] == [11, 12, 13, 14, 15])
    cap = c["captured"]
    check("captured holds numeric, discrete and date questions only (3 entries)",
          [(d["kind"], d["question_id"]) for d in cap]
          == [("NumericQuestion", 113), ("DiscreteQuestion", 114), ("DateQuestion", 115)])
    check("captured question objects are the report's own question objects", all(d["is_report_question"] for d in cap))
    check("captured values are (percentile, value) float pairs with the six levels",
          all(d["pair_types"] == ["float"] and [p[0] for p in d["pairs"]] == [0.1, 0.2, 0.4, 0.6, 0.8, 0.9] for d in cap))
    check("captured numeric and discrete values are what the model parse returned",
          cap[0]["pairs"] == [[0.1, 10.0], [0.2, 20.0], [0.4, 35.0], [0.6, 50.0], [0.8, 70.0], [0.9, 85.0]]
          and [p[1] for p in cap[1]["pairs"]] == [0.0, 1.0, 2.0, 3.0, 5.0, 7.0])
    check("captured date values are timestamps",
          [p[1] for p in cap[2]["pairs"]]
          == [datetime(2026, m, 15, tzinfo=timezone.utc).timestamp() for m in (2, 3, 5, 7, 9, 11)])
    check("second bot runs after the main bot's own output (research total and banner printed first)",
          c["stdout_had_banner"] and c["stdout_had_research_total"])

st, oc = compare("second bot on (fake, healthy) / dry run", dict(BASE["tournament_dry_run"], secondary="ok"),
                 "tournament_dry_run")
check("dry run: second bot is told publish=False",
      len(st.secondary_calls) == 1 and st.secondary_calls[0]["publish"] is False)

st, oc = compare("second bot on / test_questions", dict(BASE["test_questions"], secondary="ok"), "test_questions")
check("test_questions: second bot reads bot-testing-area and does not skip existing",
      len(st.secondary_calls) == 1 and st.secondary_calls[0]["tournament_id"] == TEST_AREA
      and st.secondary_calls[0]["skip_existing"] is False and st.secondary_calls[0]["publish"] is True)

st, oc = compare("second bot on / metaculus_cup", dict(BASE["metaculus_cup"], secondary="ok"), "metaculus_cup")
check("metaculus_cup: second bot is not run", st.secondary_calls == [])

st, oc = compare("second bot on / seasonal tournament also on", dict(BASE["tournament_seasonal"], secondary="ok"),
                 "tournament_seasonal")
check("seasonal tournament: second bot only gets the MiniBench reports",
      len(st.secondary_calls) == 1 and st.secondary_calls[0]["report_post_ids"] == [11, 12, 13, 14, 15]
      and {113, 114, 115} <= {d["question_id"] for d in st.secondary_calls[0]["captured"]}
      and st.secondary_calls[0]["tournament_id"] == MINIBENCH)

# The second bot is broken: the main bot does not notice.
st, oc = compare("second bot import fails / tournament", dict(BASE["tournament"], secondary="import_error"), "tournament")
st, oc = compare("second bot raises / tournament", dict(BASE["tournament"], secondary="raises"), "tournament")
check("second bot raises: it was called, and its exception did not escape",
      len(st.secondary_calls) == 1 and oc["kind"] == "returned")

# A main-bot failure: log_report_summary raises. Its exception and exit stay; the second bot still runs.
st, oc = compare("main failure, second bot healthy", dict(BASE["tournament_one_failure"], secondary="ok"),
                 "tournament_one_failure")
check("main failure: the second bot is still called (once)", len(st.secondary_calls) == 1)
if st.secondary_calls:
    c = st.secondary_calls[0]
    check("main failure: second bot gets the 4 successful reports (the failed question has none)",
          c["report_post_ids"] == [11, 12, 14, 15])
    check("main failure: research total was printed before the second bot ran", c["stdout_had_research_total"])
st, oc = compare("main failure, second bot import fails", dict(BASE["tournament_one_failure"], secondary="import_error"),
                 "tournament_one_failure")
st, oc = compare("main failure, second bot raises", dict(BASE["tournament_one_failure"], secondary="raises"),
                 "tournament_one_failure")
check("main failure + second bot raises: the original RuntimeError stays (not the second bot's)",
      oc["kind"] == "exception" and oc["type"] == "RuntimeError" and "secondary exploded" not in oc["message"])
check("main failure + second bot raises: it was called", len(st.secondary_calls) == 1)

check("no unexpected Metaculus call and no blocked connection in any scenario", blocked_attempts == [])

# ------------------------------------------------------------------ real exit codes in child processes
env = dict(os.environ, PYTHONUTF8="1")


def child(name):
    p = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "test_primary_unchanged.py"), "--child", name],
                       cwd=ROOT, env=env, capture_output=True, text=True, timeout=600)
    return p.returncode, p.stdout, p.stderr


for name, want_rc, want_text in [
    ("failure_absent", 1, "1 errors occurred while forecasting"),
    ("failure_raises", 1, "1 errors occurred while forecasting"),
    ("failure_import_error", 1, "1 errors occurred while forecasting"),
    ("ok_import_error", 0, None),
    ("ok_raises", 0, None),
]:
    rc, out, err = child(name)
    check(f"exit code of main.py ({name}) is {want_rc}", rc == want_rc, f"rc={rc} stderr tail={err[-300:]!r}")
    if want_text:
        check(f"traceback of main.py ({name}) shows the main bot's error", want_text in err)

print("\nfailures:", failures)
sys.exit(1 if failures else 0)
