"""
Offline test for secondary_bot (design 08, section C and F).
No network, no model. Metaculus is a fake client; the one test that uses the real
MetaculusClient replaces only its `requests` layer (and its pause between requests).

Run from the repo root:  python tools/test_secondary_bot.py

Contract used here (taken from the design, plus two choices of the test author):
  run_secondary_safely(*, reports, captured, tournament_id, publish, skip_existing,
                       env=os.environ, make_client=MetaculusClient, build=build_curve,
                       timeout_seconds: float = 600) -> SecondaryStats
    - "clock" is gone; timeout_seconds is the join time of the worker thread.
    - captured: list of (question, [(percentile, value), ...]), matched by `is`.
    - SecondaryStats has candidates, posted, fallback, already, not_open, failed, timed_out.
  Fake clients are made through make_client(token=...) or make_client() for the main account;
  the test accepts both forms. The secondary list of open questions must come from
  get_all_open_questions_from_tournament(tournament_id) (the method main.py's bot uses).
"""
import contextlib
import inspect
import io
import json
import logging
import os
import re
import sys
import threading
import time
from datetime import datetime, timedelta, timezone

sys.path.insert(0, os.getcwd())
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
PRIMARY = "primary-token-AAAA1111"
SECOND = "secondary-token-BBBB2222"
os.environ["METACULUS_TOKEN"] = PRIMARY
os.environ.pop("METACULUS_TOKEN_SECONDARY", None)

from forecasting_tools import (  # noqa: E402
    BinaryQuestion, BinaryReport, DateQuestion, DateReport, DiscreteQuestion, DiscreteReport,
    MetaculusClient, MultipleChoiceQuestion, MultipleChoiceReport, NumericDistribution,
    NumericQuestion, NumericReport, Percentile, PredictedOptionList,
)
from forecasting_tools.data_models.multiple_choice_report import PredictedOption  # noqa: E402
from forecasting_tools.data_models.questions import QuestionState  # noqa: E402

import bot_helpers  # noqa: E402
import curve_recipe  # noqa: E402
import secondary_bot as sb  # noqa: E402

failures = []


def check(name, cond):
    print(("PASS " if cond else "FAIL ") + name)
    if not cond:
        failures.append(name)


LEVELS = (0.1, 0.2, 0.4, 0.6, 0.8, 0.9)
VALS = [1111.25, 2222.5, 3333.75, 4444.5, 5555.25, 6666.5]  # also checked to stay out of logs
SECRET_IN_ERROR = "leaky-error-secret-9f3a"
DATE_LO = datetime(2026, 1, 1, tzinfo=timezone.utc)
DATE_HI = datetime(2027, 1, 1, tzinfo=timezone.utc)
DATE_VALS = [(DATE_LO + timedelta(days=d)).timestamp() for d in (40, 80, 150, 220, 290, 330)]
URL = "https://www.metaculus.com/questions/%d"
EXPL = "# SUMMARY\n*Question*: demo\n\n# RESEARCH\nmain explanation text MARKER-42\n\n# FORECASTS\nreasoning\n"


# ------------------------------------------------------------------ objects
def mk_numeric(post_id, qid, cls=NumericQuestion, lower=0.0, upper=20000.0, n=201,
               already=False, open_lo=True, open_hi=True):
    return cls(question_text=f"Q{post_id}", id_of_post=post_id, id_of_question=qid,
               page_url=URL % post_id, lower_bound=lower, upper_bound=upper,
               open_lower_bound=open_lo, open_upper_bound=open_hi, zero_point=None, cdf_size=n,
               already_forecasted=already, state=QuestionState.OPEN)


def mk_date(post_id, qid, already=False):
    return DateQuestion(question_text=f"Q{post_id}", id_of_post=post_id, id_of_question=qid,
                        page_url=URL % post_id, lower_bound=DATE_LO, upper_bound=DATE_HI,
                        open_lower_bound=True, open_upper_bound=True, zero_point=None,
                        cdf_size=201, already_forecasted=already, state=QuestionState.OPEN)


def mk_binary(post_id, qid):
    return BinaryQuestion(question_text=f"Q{post_id}", id_of_post=post_id, id_of_question=qid,
                          page_url=URL % post_id, state=QuestionState.OPEN, already_forecasted=False)


def mk_mc(post_id, qid):
    return MultipleChoiceQuestion(question_text=f"Q{post_id}", id_of_post=post_id,
                                  id_of_question=qid, page_url=URL % post_id,
                                  options=["a", "b"], state=QuestionState.OPEN,
                                  already_forecasted=False)


def num_report(q, vals=None, explanation=EXPL):
    vals = vals or (DATE_VALS if isinstance(q, DateQuestion) else VALS)
    dist = NumericDistribution.from_question(
        [Percentile(percentile=p, value=v) for p, v in zip(LEVELS, vals)], q)
    cls = DateReport if isinstance(q, DateQuestion) else (
        DiscreteReport if isinstance(q, DiscreteQuestion) else NumericReport)
    return cls(question=q, prediction=dist, explanation=explanation)


def captured_for(q, vals=None):
    vals = vals or (DATE_VALS if isinstance(q, DateQuestion) else VALS)
    return (q, [(float(p), float(v)) for p, v in zip(LEVELS, vals)])


# ------------------------------------------------------------------ fake Metaculus
def fake_curve(percentiles, cdf_size):
    exponent = 1 + (sum(v for _, v in percentiles) % 7) / 10
    return [(i / (cdf_size - 1)) ** exponent for i in range(cdf_size)]


class World:
    def __init__(self):
        self.lock = threading.Lock()
        self.events = []        # dicts, in call order
        self.created = []       # tokens passed to make_client
        self.open_questions = []
        self.build_calls = []
        self.build_behavior = {}  # lower_bound -> "unsupported" | "error"
        self.hooks = {}         # event name -> callable run before it (may block or raise)
        self.user_ids = {PRIMARY: 1, SECOND: 2}
        self.tournaments_asked = []
        self.violations = []
        self.release = threading.Event()

    def record(self, **kw):
        with self.lock:
            self.events.append(kw)

    def of(self, kind):
        with self.lock:
            return [e for e in self.events if e["kind"] == kind]

    def make_client(self, *args, **kwargs):
        token = kwargs.get("token", args[0] if args else None)
        if token is None:
            token = PRIMARY  # the real client reads METACULUS_TOKEN
        with self.lock:
            self.created.append(token)
        return FakeClient(self, token)

    def build(self, percentiles, *, lower_bound, upper_bound, open_lower_bound,
              open_upper_bound, zero_point, cdf_size):
        with self.lock:
            self.build_calls.append(dict(
                percentiles=[tuple(p) for p in percentiles], lower_bound=lower_bound,
                upper_bound=upper_bound, open_lower_bound=open_lower_bound,
                open_upper_bound=open_upper_bound, zero_point=zero_point, cdf_size=cdf_size))
        behavior = self.build_behavior.get(lower_bound)
        if behavior == "unsupported":
            raise curve_recipe.CurveNotSupported("not supported")
        if behavior == "error":
            raise RuntimeError(f"boom {SECRET_IN_ERROR}")
        return fake_curve(percentiles, cdf_size)


class FakeClient:
    CURRENT_MINIBENCH_ID = "minibench"

    def __init__(self, world, token):
        self.world = world
        self.token = token

    def _hook(self, name, *args):
        h = self.world.hooks.get((name, self.token)) or self.world.hooks.get(name)
        if h:
            h(*args)

    def get_current_user_id(self):
        self._hook("user")
        self.world.record(kind="user", token=self.token)
        return self.world.user_ids[self.token]

    def get_all_open_questions_from_tournament(self, tournament_id, group_question_mode="unpack_subquestions"):
        self._hook("list")
        self.world.record(kind="list", token=self.token, tournament=tournament_id)
        if self.token == PRIMARY:
            self.world.violations.append("main account listed questions")
        return list(self.world.open_questions)

    async def get_questions_matching_filter(self, api_filter, num_questions=None, **kw):
        self._hook("list")
        self.world.record(kind="list", token=self.token, tournament=api_filter.allowed_tournaments)
        return list(self.world.open_questions)

    def post_question_comment(self, post_id, comment_text, is_private=True, included_forecast=True):
        self._hook("comment", post_id)
        self.world.record(kind="comment", token=self.token, post_id=post_id, text=comment_text,
                          is_private=is_private, included_forecast=included_forecast)

    def post_numeric_question_prediction(self, question_id, cdf_values):
        self._hook("prediction", question_id)
        self.world.record(kind="prediction", token=self.token, question_id=question_id,
                          cdf=list(cdf_values))

    def post_binary_question_prediction(self, question_id, p):
        self.world.violations.append(f"binary post on {question_id}")

    def post_multiple_choice_question_prediction(self, question_id, d):
        self.world.violations.append(f"multiple choice post on {question_id}")


@contextlib.contextmanager
def capture_logs():
    buf = io.StringIO()

    class H(logging.Handler):
        def emit(self, record):
            buf.write(record.getMessage() + "\n")

    handler = H(level=0)
    root = logging.getLogger()
    old_level = root.level
    root.addHandler(handler)
    root.setLevel(0)
    try:
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            yield buf
    finally:
        root.removeHandler(handler)
        root.setLevel(old_level)


ENV = {"METACULUS_TOKEN": PRIMARY, "METACULUS_TOKEN_SECONDARY": SECOND}


def run(world, reports, captured, env=ENV, publish=True, skip_existing=True,
        tournament_id="minibench", timeout=20.0, use_world_build=True, **extra):
    kwargs = dict(reports=reports, captured=captured, tournament_id=tournament_id,
                  publish=publish, skip_existing=skip_existing, env=env,
                  make_client=world.make_client, timeout_seconds=timeout)
    if use_world_build:
        kwargs["build"] = world.build
    kwargs.update(extra)
    with capture_logs() as buf:
        try:
            stats = sb.run_secondary_safely(**kwargs)
            err = None
        except BaseException as e:  # the function must never raise
            stats, err = None, e
    return stats, buf.getvalue(), err


def per_question_lines(log):
    return dict(re.findall(r"\[secondary\] (\S+) status=(\w+)", log))


def total_line(log):
    m = re.findall(r"\[secondary total\] .*", log)
    return m[-1] if m else None


def fields(stats):
    return {k: getattr(stats, k) for k in
            ("candidates", "posted", "fallback", "already", "not_open", "failed", "timed_out")}


def item(kind, post_id, qid):
    """A main-account question, its report, its captured values, and the secondary's copy."""
    if kind == "numeric":
        q = mk_numeric(post_id, qid)
        q2 = mk_numeric(post_id, qid)
    elif kind == "discrete":
        q = mk_numeric(post_id, qid, cls=DiscreteQuestion, lower=-0.5, upper=19999.5, n=201)
        q2 = mk_numeric(post_id, qid, cls=DiscreteQuestion, lower=-0.5, upper=19999.5, n=201)
    else:
        q, q2 = mk_date(post_id, qid), mk_date(post_id, qid)
    return q, num_report(q), captured_for(q), q2


def baseline(world=None, kinds=("numeric", "discrete", "date")):
    world = world or World()
    reports, captured = [], []
    for i, kind in enumerate(kinds):
        q, rep, cap, q2 = item(kind, 100 + i, 1000 + i)
        reports.append(rep)
        captured.append(cap)
        world.open_questions.append(q2)
    return world, reports, captured


# ------------------------------------------------------------------ 0. signature and token
sig = inspect.signature(sb.run_secondary_safely)
check("signature has no clock", "clock" not in sig.parameters)
check("timeout_seconds defaults to 600", sig.parameters.get("timeout_seconds") is not None
      and sig.parameters["timeout_seconds"].default == 600)
check("make_client defaults to MetaculusClient", sig.parameters["make_client"].default is MetaculusClient)
check("build defaults to curve_recipe.build_curve", sig.parameters["build"].default is curve_recipe.build_curve)
st = sb.SecondaryStats() if not any(p.default is inspect.Parameter.empty and p.name != "self"
                                    for p in inspect.signature(sb.SecondaryStats).parameters.values()) else None
check("SecondaryStats has all counters",
      st is not None and all(hasattr(st, k) for k in
                             ("candidates", "posted", "fallback", "already", "not_open", "failed", "timed_out")))

check("secondary_token: unset", sb.secondary_token({"METACULUS_TOKEN": PRIMARY}) is None)
check("secondary_token: empty", sb.secondary_token({"METACULUS_TOKEN_SECONDARY": ""}) is None)
check("secondary_token: spaces only", sb.secondary_token({"METACULUS_TOKEN_SECONDARY": "   \t"}) is None)
check("secondary_token: every placeholder value is off",
      all(sb.secondary_token({"METACULUS_TOKEN": PRIMARY, "METACULUS_TOKEN_SECONDARY": v}) is None
          for v in bot_helpers._PLACEHOLDER_ENV_VALUES))
check("secondary_token: same as the main token is off",
      sb.secondary_token({"METACULUS_TOKEN": PRIMARY, "METACULUS_TOKEN_SECONDARY": PRIMARY}) is None)
check("secondary_token: a real token comes back",
      (sb.secondary_token(ENV) or "").strip() == SECOND)
check("secondary_token: works when the main token is unset",
      (sb.secondary_token({"METACULUS_TOKEN_SECONDARY": SECOND}) or "").strip() == SECOND)

# ------------------------------------------------------------------ 1. off: no client, no traffic
off_envs = {
    "unset": {"METACULUS_TOKEN": PRIMARY},
    "empty": {"METACULUS_TOKEN": PRIMARY, "METACULUS_TOKEN_SECONDARY": ""},
    "spaces": {"METACULUS_TOKEN": PRIMARY, "METACULUS_TOKEN_SECONDARY": "  "},
    "placeholder": {"METACULUS_TOKEN": PRIMARY, "METACULUS_TOKEN_SECONDARY": "REPLACE_ME"},
    "same as main": {"METACULUS_TOKEN": PRIMARY, "METACULUS_TOKEN_SECONDARY": PRIMARY},
}
for label, env in off_envs.items():
    w, reports, captured = baseline()
    stats, log, err = run(w, reports, captured, env=env)
    check(f"off ({label}): returns stats without raising", err is None and isinstance(stats, sb.SecondaryStats))
    check(f"off ({label}): candidates = 0 and nothing posted",
          stats is not None and stats.candidates == 0 and stats.posted == 0)
    check(f"off ({label}): no client was created and nothing was sent", w.created == [] and w.events == [])
    off_lines = [l for l in log.splitlines() if l.startswith("[secondary] off:")]
    check(f"off ({label}): exactly one '[secondary] off:' line", len(off_lines) == 1)
    check(f"off ({label}): no token value in the log", PRIMARY not in log and SECOND not in log)

# ------------------------------------------------------------------ 2. same user / user lookup fails
w, reports, captured = baseline()
w.user_ids[SECOND] = w.user_ids[PRIMARY]
stats, log, err = run(w, reports, captured)
check("same user id: returns without raising", err is None and isinstance(stats, sb.SecondaryStats))
check("same user id: no comment, no prediction", w.of("comment") == [] and w.of("prediction") == [])
check("same user id: nothing posted in the stats", stats.posted == 0 and stats.fallback == 0)


def boom(*a):
    raise RuntimeError("user lookup failed")


for label, tok in [("main", PRIMARY), ("secondary", SECOND)]:
    w, reports, captured = baseline()
    w.hooks[("user", tok)] = boom
    stats, log, err = run(w, reports, captured)
    check(f"user id lookup fails for the {label} account: no post, no raise",
          err is None and w.of("comment") == [] and w.of("prediction") == [])

# ------------------------------------------------------------------ 3. normal run
w, reports, captured = baseline()
q_bin, q_mc = mk_binary(200, 2000), mk_mc(201, 2001)
rep_bin = BinaryReport(question=q_bin, prediction=0.3, explanation=EXPL)
rep_mc = MultipleChoiceReport(question=q_mc, explanation=EXPL, prediction=PredictedOptionList(
    predicted_options=[PredictedOption(option_name="a", probability=0.5),
                       PredictedOption(option_name="b", probability=0.5)]))
q_nocap = mk_numeric(202, 2002)
rep_nocap = num_report(q_nocap)  # forecast but no captured values
w.open_questions += [mk_binary(200, 2000), mk_mc(201, 2001), mk_numeric(202, 2002)]
reports = reports + [rep_bin, rep_mc, RuntimeError("one question failed"), rep_nocap]
stats, log, err = run(w, reports, captured)
check("run: returns stats without raising", err is None and isinstance(stats, sb.SecondaryStats))
check("run: counters are candidates=3 posted=3 and nothing else",
      fields(stats) == dict(candidates=3, posted=3, fallback=0, already=0, not_open=0, failed=0, timed_out=0))
comments, preds = w.of("comment"), w.of("prediction")
check("run: exactly 3 comments and 3 predictions", len(comments) == 3 and len(preds) == 3)
check("run: only the secondary account posted", {e["token"] for e in comments + preds} == {SECOND})
check("run: the main account only asked for its user id",
      all(e["kind"] == "user" for e in w.events if e["token"] == PRIMARY))
check("run: the open questions were read once, with the secondary account, for this tournament",
      [(e["token"], e["tournament"]) for e in w.of("list")] == [(SECOND, "minibench")])
check("run: nothing posted for binary, multiple choice, failed or capture-less questions",
      not ({2000, 2001, 2002} & {e["question_id"] for e in preds}) and w.violations == [])
check("run: comments are private and carry no forecast",
      all(e["is_private"] is True and e["included_forecast"] is False for e in comments))
order_ok = True
for qid, pid in [(1000, 100), (1001, 101), (1002, 102)]:
    ci = [i for i, e in enumerate(w.events) if e["kind"] == "comment" and e["post_id"] == pid]
    pi = [i for i, e in enumerate(w.events) if e["kind"] == "prediction" and e["question_id"] == qid]
    order_ok = order_ok and len(ci) == 1 and len(pi) == 1 and ci[0] < pi[0]
check("run: the comment is posted before the prediction (post id for the comment, question id for the prediction)", order_ok)
by_qid = {e["question_id"]: e for e in preds}
by_qid = {e["question_id"]: e for e in preds}
exact = len(by_qid) == 3
for q, cap in [(c[0], c) for c in captured]:
    bc = next((b for b in w.build_calls if [v for _, v in b["percentiles"]] == [v for _, v in cap[1]]), None)
    exact = exact and bc is not None and by_qid[q.id_of_question]["cdf"] == fake_curve(bc["percentiles"], bc["cdf_size"])
check("run: each posted curve is exactly the build output for that question", exact)
check("run: numeric, discrete and date questions all went through build",
      len(w.build_calls) == 3)
by_lo = {}
for bc in w.build_calls:
    by_lo.setdefault(bc["lower_bound"], bc)
num_bc = next(bc for bc in w.build_calls if bc["lower_bound"] == 0.0)
disc_bc = next(bc for bc in w.build_calls if bc["lower_bound"] == -0.5)
date_bc = next(bc for bc in w.build_calls if bc["lower_bound"] == DATE_LO.timestamp())
check("build gets the captured values as (level, value) pairs",
      num_bc["percentiles"] == [(p, v) for p, v in zip(LEVELS, VALS)])
check("build gets the question's range, openness, zero point and cdf size",
      (num_bc["upper_bound"], num_bc["open_lower_bound"], num_bc["open_upper_bound"],
       num_bc["zero_point"], num_bc["cdf_size"]) == (20000.0, True, True, None, 201))
check("discrete question: its own range is used", (disc_bc["upper_bound"], disc_bc["cdf_size"]) == (19999.5, 201))
check("date question: bounds and values are timestamps",
      date_bc["upper_bound"] == DATE_HI.timestamp()
      and [v for _, v in date_bc["percentiles"]] == DATE_VALS
      and all(isinstance(v, float) for v in (date_bc["lower_bound"], date_bc["upper_bound"])))

# ------------------------------------------------------------------ 4. comment text
first = next(e for e in comments if e["post_id"] == 100)
text = first["text"]
check("comment: contains the main explanation unchanged", EXPL in text)
check("comment: the experiment note (with the recipe version) comes first",
      "t4-v1" in text and text.index("t4-v1") < text.index("MARKER-42"))
head = text[:text.index("MARKER-42")]
check("comment: the note says no model was called (English)",
      "model" in head.lower() and any(w_ in head.lower() for w_ in ("did not call", "does not call", "no model", "not call")))
check("comment: all six percentile values are written before the main explanation",
      all(str(v) in head or f"{v:g}" in head for v in VALS))
w2, reports2, captured2 = baseline(kinds=("numeric",))
reports2[0] = num_report(captured2[0][0], explanation="#" + "x" * 200000)
stats, log, err = run(w2, reports2, captured2)
long_comment = w2.of("comment")[0]["text"] if w2.of("comment") else ""
check("comment: cut at 150000 characters, note kept", 0 < len(long_comment) <= 150000 and "t4-v1" in long_comment)

# ------------------------------------------------------------------ 5. matching by object, not by id
w = World()
standalone = mk_numeric(300, 3000)
child = mk_numeric(301, 3000)  # same question id, different object (a conditional child)
other_vals = [10.5, 20.5, 30.5, 40.5, 50.5, 60.5]
rep = num_report(standalone)
w.open_questions.append(mk_numeric(300, 3000))
for label, cap in [("child first", [captured_for(child, other_vals), captured_for(standalone)]),
                   ("child last", [captured_for(standalone), captured_for(child, other_vals)])]:
    w.events.clear(); w.build_calls.clear()
    stats, log, err = run(w, [rep], cap)
    check(f"same question id, different objects ({label}): the report's own values are used",
          len(w.build_calls) == 1 and [v for _, v in w.build_calls[0]["percentiles"]] == VALS)
w.events.clear(); w.build_calls.clear()
stats, log, err = run(w, [rep], [captured_for(child, other_vals)])
check("only a different object with the same id was captured: not a candidate",
      stats is not None and stats.candidates == 0 and w.of("prediction") == [])

# ------------------------------------------------------------------ 6. skipped questions
w, reports, captured = baseline(kinds=("numeric", "numeric"))
w.open_questions = [w.open_questions[0]]          # second question is not open any more
w.open_questions[0].already_forecasted = True      # first one already has a forecast of the 2nd account
stats, log, err = run(w, reports, captured, skip_existing=True)
check("already forecasted + not open: counted and not posted",
      fields(stats) == dict(candidates=2, posted=0, fallback=0, already=1, not_open=1, failed=0, timed_out=0)
      and w.of("prediction") == [] and w.of("comment") == [])
w.events.clear()
stats, log, err = run(w, reports, captured, skip_existing=False, tournament_id="bot-testing-area")
check("skip_existing False: the already forecasted question is posted again",
      stats.posted == 1 and stats.already == 0 and stats.not_open == 1 and len(w.of("prediction")) == 1)
check("test mode: the given tournament id is read", [e["tournament"] for e in w.of("list")] == ["bot-testing-area"])

# ------------------------------------------------------------------ 7. not supported: same curve as the main bot
w, reports, captured = baseline(kinds=("numeric", "numeric"))
w.open_questions[0].lower_bound = -777.0  # a marker for the fake build
w.build_behavior[-777.0] = "unsupported"
stats, log, err = run(w, reports, captured)
fb_pred = next(e for e in w.of("prediction") if e["question_id"] == 1000)
main_curve = [p.percentile for p in reports[0].prediction.get_cdf()]
check("not supported: counted as fallback, not posted",
      fields(stats) == dict(candidates=2, posted=1, fallback=1, already=0, not_open=0, failed=0, timed_out=0))
check("not supported: posts the main bot's own curve", fb_pred["cdf"] == main_curve)
fb_comment = next(e for e in w.of("comment") if e["post_id"] == 100)["text"].lower()
check("not supported: the comment says so", any(k in fb_comment for k in ("same curve", "not supported", "対象外")))
check("not supported: log status is fallback", per_question_lines(log).get(URL % 100) == "fallback")

# ------------------------------------------------------------------ 8. dry run
w, reports, captured = baseline()
stats, log, err = run(w, reports, captured, publish=False)
check("dry run: no comment and no prediction", w.of("comment") == [] and w.of("prediction") == [])
check("dry run: statuses are dry_run and nothing failed",
      set(per_question_lines(log).values()) == {"dry_run"} and stats.failed == 0 and stats.posted == 0)

# ------------------------------------------------------------------ 9. exceptions
def failing(name, exc_factory, which_pid=100):
    def f(*a):
        if a and a[0] not in (which_pid, 1000):
            return
        raise exc_factory()
    return f


w, reports, captured = baseline(kinds=("numeric", "numeric"))
w.hooks["comment"] = failing("comment", lambda: RuntimeError("comment failed"), which_pid=100)
stats, log, err = run(w, reports, captured)
check("comment fails: no prediction for that question, the next question still posts",
      err is None and 1000 not in {e["question_id"] for e in w.of("prediction")}
      and 1001 in {e["question_id"] for e in w.of("prediction")}
      and stats.failed == 1 and stats.posted == 1)

w, reports, captured = baseline(kinds=("numeric", "numeric"))
w.hooks["prediction"] = failing("prediction", lambda: RuntimeError("prediction failed"), which_pid=1000)
stats, log, err = run(w, reports, captured)
check("prediction fails: counted, the next question still posts",
      err is None and stats.failed == 1 and stats.posted == 1
      and 1001 in {e["question_id"] for e in w.of("prediction")})

w, reports, captured = baseline(kinds=("numeric", "numeric"))
w.open_questions[0].lower_bound = -777.0
w.build_behavior[-777.0] = "error"
stats, log, err = run(w, reports, captured)
check("build raises an unexpected error: counted failed, nothing posted for it, next one posts",
      err is None and stats.failed == 1 and stats.posted == 1 and stats.fallback == 0
      and 1000 not in {e["question_id"] for e in w.of("prediction")})
check("the exception text (which holds a secret here) is not logged, its type is",
      SECRET_IN_ERROR not in log and "RuntimeError" in log)

for label, hook in [("listing the open questions", "list")]:
    w, reports, captured = baseline()
    w.hooks[hook] = lambda *a: (_ for _ in ()).throw(RuntimeError(f"{label} failed"))
    stats, log, err = run(w, reports, captured)
    check(f"{label} fails: returns, nothing posted", err is None and isinstance(stats, sb.SecondaryStats)
          and w.of("prediction") == [])

w, reports, captured = baseline()
with capture_logs() as buf:
    try:
        stats = sb.run_secondary_safely(
            reports=reports, captured=captured, tournament_id="minibench", publish=True,
            skip_existing=True, env=ENV, make_client=lambda **kw: (_ for _ in ()).throw(RuntimeError("no client")),
            build=w.build, timeout_seconds=10)
        err = None
    except BaseException as e:
        stats, err = None, e
check("make_client raises: returns stats, no exception", err is None and isinstance(stats, sb.SecondaryStats))

w, reports, captured = baseline()
with capture_logs() as buf:
    try:
        stats = sb.run_secondary_safely(reports=None, captured=None, tournament_id="minibench", publish=True,
                                        skip_existing=True, env=ENV, make_client=w.make_client,
                                        build=w.build, timeout_seconds=10)
        err = None
    except BaseException as e:
        stats, err = None, e
check("garbage reports/captured (None): returns stats, no exception", err is None and isinstance(stats, sb.SecondaryStats))

# ------------------------------------------------------------------ 10. time limit
before_threads = set(threading.enumerate())
w, reports, captured = baseline()
w.hooks[("user", SECOND)] = lambda *a: w.release.wait(30)
t0 = time.monotonic()
stats, log, err = run(w, reports, captured, timeout=0.6)
elapsed = time.monotonic() - t0
check("stuck user lookup: returns around the time limit (%.1fs)" % elapsed, err is None and elapsed < 5)
check("stuck user lookup: timed_out is set", stats is not None and bool(stats.timed_out))
check("stuck user lookup: the total line reports it and a ::warning:: is printed",
      re.search(r"timed_out=[1-9]", total_line(log) or "") is not None and "::warning::" in log)
snap = fields(stats)
w.release.set()
time.sleep(1.5)
check("stuck user lookup: nothing is posted after the limit", w.of("comment") == [] and w.of("prediction") == [])
check("stuck user lookup: the returned stats are a copy that no longer changes", fields(stats) == snap)
extra = [t for t in threading.enumerate() if t not in before_threads and t.is_alive() and not t.daemon]
check("no non-daemon thread is left behind", extra == [])

w, reports, captured = baseline(kinds=("numeric", "numeric"))
w.hooks[("comment", SECOND)] = lambda *a: w.release.wait(30)
t0 = time.monotonic()
stats, log, err = run(w, reports, captured, timeout=0.6)
check("stuck comment post: returns around the time limit and reports timed_out",
      err is None and time.monotonic() - t0 < 5 and bool(stats.timed_out))
snap = fields(stats)
w.release.set()
time.sleep(1.5)
check("stuck comment post: no prediction is posted after the limit (the signal is checked before each post)",
      w.of("prediction") == [])
check("stuck comment post: the second question is not started", len(w.of("comment")) <= 1)
check("stuck comment post: the returned stats do not change afterwards", fields(stats) == snap)

# ------------------------------------------------------------------ 11. logging
w, reports, captured = baseline(kinds=("numeric", "discrete", "date"))
w.open_questions[0].already_forecasted = True
stats, log, err = run(w, reports, captured)
lines = per_question_lines(log)
check("log: one status line per question, with the question URL",
      lines == {URL % 100: "already", URL % 101: "posted", URL % 102: "posted"})
tl = total_line(log)
check("log: total line has recipe, all counters, model_calls=0 and cost",
      tl is not None and re.fullmatch(
          r"\[secondary total\] recipe=t4-v1 candidates=3 posted=2 fallback=0 already=1 not_open=0 "
          r"failed=0 timed_out=0 model_calls=0 cost=\$0\.0000", tl.strip()) is not None)
check("log: no warning when nothing failed", "::warning::" not in log)
check("log: no token and no forecast value in the log",
      PRIMARY not in log and SECOND not in log and not any(str(v) in log for v in VALS))
w, reports, captured = baseline(kinds=("numeric", "numeric"))
w.hooks["prediction"] = failing("prediction", lambda: RuntimeError(f"api said {SECRET_IN_ERROR} {SECOND}"), which_pid=1000)
stats, log, err = run(w, reports, captured)
check("log: a failure produces a ::warning:: line and status=failed",
      "::warning::" in log and per_question_lines(log).get(URL % 100) == "failed")
check("log: exception text and tokens stay out even when the exception holds them",
      SECRET_IN_ERROR not in log and SECOND not in log and PRIMARY not in log)

# ------------------------------------------------------------------ 12. real MetaculusClient, fake requests layer
from forecasting_tools.helpers import metaculus_client as mc_module  # noqa: E402
from forecasting_tools.data_models.data_organizer import DataOrganizer  # noqa: E402


def post_json(post_id, qid, kind="numeric", lower=0.0, upper=20000.0, n_out=200, already=False):
    q = {
        "id": qid, "title": f"Q{post_id}", "type": kind, "status": "open", "description": "d",
        "fine_print": "f", "resolution_criteria": "r", "unit": "u",
        "scheduled_close_time": "2026-12-20T00:00:00Z", "actual_resolve_time": None,
        "scheduled_resolve_time": "2026-12-21T00:00:00Z", "cp_reveal_time": None,
        "open_time": "2026-12-14T00:00:00Z", "open_upper_bound": True, "open_lower_bound": True,
        "scaling": {"range_min": lower, "range_max": upper, "zero_point": None,
                    "inbound_outcome_count": n_out, "nominal_min": None, "nominal_max": None,
                    "continuous_range": [lower + (upper - lower) * i / n_out for i in range(n_out + 1)]},
        "my_forecasts": {"history": [{"start_time": 1.0, "end_time": None,
                                      "forecast_values": [0.001 + 0.998 * i / n_out for i in range(n_out + 1)]}]
                         if already else [], "latest": None, "score_data": {}},
        "include_bots_in_aggregates": False, "question_weight": 1.0, "resolution": None, "label": "",
    }
    return {"id": post_id, "title": f"Q{post_id}", "question": q, "nr_forecasters": 1,
            "forecasts_count": 1, "published_at": "2026-12-14T00:00:00Z",
            "projects": {"default_project": {"id": 5, "slug": "minibench", "visibility": "normal"},
                         "tournament": [{"slug": "minibench"}]}}


class FakeResponse:
    def __init__(self, payload, status=200):
        self.status_code = status
        self.content = json.dumps(payload).encode()
        self.text = json.dumps(payload)
        self.reason = "OK"
        self.url = ""

    def json(self):
        return json.loads(self.content)

    def raise_for_status(self):
        pass


class FakeRequests:
    def __init__(self, posts):
        self.posts = posts
        self.sent = []
        self.lock = threading.Lock()

    def _rec(self, method, url, kw):
        headers = kw.get("headers") or {}
        with self.lock:
            self.sent.append(dict(method=method, url=url, auth=headers.get("Authorization"),
                                  json=kw.get("json")))

    def get(self, url, **kw):
        self._rec("GET", url, kw)
        auth = (kw.get("headers") or {}).get("Authorization")
        if url.rstrip("/").endswith("/users/me"):
            return FakeResponse({"id": 11 if auth == f"Token {PRIMARY}" else 22})
        if "/posts/" in url:
            return FakeResponse({"results": self.posts, "next": None, "count": len(self.posts)})
        return FakeResponse({})

    def post(self, url, **kw):
        self._rec("POST", url, kw)
        return FakeResponse({})

    def delete(self, url, **kw):
        self._rec("DELETE", url, kw)
        return FakeResponse({})

    put = patch = delete


fake_posts = [post_json(500, 5000), post_json(501, 5001, kind="discrete", lower=-0.5, upper=19999.5),
              post_json(502, 5002, already=True)]
questions_from_json = [DataOrganizer.get_question_from_post_json(p) for p in fake_posts]
main_reports = [num_report(q) for q in questions_from_json]
main_captured = [captured_for(q) for q in questions_from_json]
fake_requests = FakeRequests(fake_posts)
orig_requests = mc_module.requests
orig_sleep = MetaculusClient._sleep_between_requests
mc_module.requests = fake_requests
MetaculusClient._sleep_between_requests = lambda self: None
try:
    with capture_logs() as buf:
        try:
            stats = sb.run_secondary_safely(
                reports=main_reports, captured=main_captured, tournament_id="minibench",
                publish=True, skip_existing=True, env=ENV, timeout_seconds=30)
            err = None
        except BaseException as e:
            stats, err = None, e
    real_log = buf.getvalue()
finally:
    mc_module.requests = orig_requests
    MetaculusClient._sleep_between_requests = orig_sleep

sent = fake_requests.sent
users = [s for s in sent if s["url"].rstrip("/").endswith("/users/me")]
others = [s for s in sent if s not in users]
check("real client: returns stats without raising", err is None and isinstance(stats, sb.SecondaryStats))
check("real client: the main account is only used to look up its user id",
      all(s["auth"] == f"Token {SECOND}" for s in others) and len(others) > 0)
check("real client: both accounts looked up their user id once",
      sorted(s["auth"] for s in users) == sorted([f"Token {PRIMARY}", f"Token {SECOND}"]))
check("real client: no request was sent without an Authorization header", all(s["auth"] for s in sent))
check("real client: the main token appears in no other request", all(PRIMARY not in str(s["auth"]) for s in others))
posts_sent = [s for s in sent if s["method"] == "POST"]
comment_posts = [s for s in posts_sent if s["url"].rstrip("/").endswith("/comments/create")]
forecast_posts = [s for s in posts_sent if s["url"].rstrip("/").endswith("/questions/forecast")]
check("real client: every write goes to a comment or forecast endpoint",
      len(posts_sent) == len(comment_posts) + len(forecast_posts) and len(posts_sent) > 0)
check("real client: 2 questions posted (the third was already forecasted), comment first",
      stats is not None and stats.posted == 2 and stats.already == 1
      and len(comment_posts) == 2 and len(forecast_posts) == 2
      and posts_sent.index(comment_posts[0]) < posts_sent.index(forecast_posts[0]))
check("real client: comment bodies are private and carry no forecast",
      all(c["json"]["is_private"] is True and c["json"]["included_forecast"] is False for c in comment_posts))
posted_cdfs = {f["json"][0]["question"]: f["json"][0]["continuous_cdf"] for f in forecast_posts}
ok_curves = True
for q, cap in zip(questions_from_json[:2], main_captured[:2]):
    expected = curve_recipe.build_curve(cap[1], lower_bound=q.lower_bound, upper_bound=q.upper_bound,
                                        open_lower_bound=q.open_lower_bound, open_upper_bound=q.open_upper_bound,
                                        zero_point=q.zero_point, cdf_size=q.cdf_size)
    ok_curves = ok_curves and posted_cdfs.get(q.id_of_question) == expected
check("real client: the posted cdf is exactly curve_recipe.build_curve for the secondary's question", ok_curves)

print("\nfailures:", failures)
sys.exit(1 if failures else 0)
