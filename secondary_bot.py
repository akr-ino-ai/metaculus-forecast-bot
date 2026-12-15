"""
Second bot (design 08, section C): re-posts the main bot's model answer with a
different curve shape (curve_recipe, "t4-v1"), under a second Metaculus account.

It never calls a model. It reuses the six percentiles that main.py captured
while parsing the main bot's answer, builds a curve with curve_recipe, and posts
a private comment plus the prediction to the same question using the token in
METACULUS_TOKEN_SECONDARY.

Logging rules: this repository is public, so forecast values and tokens never
go to the log, and an exception is shown by its type name only.
"""
from __future__ import annotations

import dataclasses
import os
import threading
import time
from datetime import datetime, timezone

from forecasting_tools import DateQuestion, MetaculusClient, NumericQuestion, NumericReport

from bot_helpers import _PLACEHOLDER_ENV_VALUES
from curve_recipe import RECIPE_VERSION, CurveNotSupported, build_curve

SECONDARY_ENV = "METACULUS_TOKEN_SECONDARY"
MAX_COMMENT_CHARS = 150_000
NOTE = (
    f"Secondary bot experiment. The model's answer is the same as the main bot's; only the way "
    f"the curve is built differs (recipe {RECIPE_VERSION}). This bot did not call a model."
)
FALLBACK_NOTE = "same curve as the main bot (recipe not supported for this question)"


@dataclasses.dataclass
class SecondaryStats:
    candidates: int = 0
    posted: int = 0
    fallback: int = 0
    already: int = 0
    not_open: int = 0
    failed: int = 0
    timed_out: int = 0
    error: str = ""  # type name of a failure that stopped the whole run


def _token_or_reason(env) -> tuple[str | None, str]:
    token = (env.get(SECONDARY_ENV) or "").strip()
    if not token:
        return None, f"{SECONDARY_ENV} is not set"
    if token in _PLACEHOLDER_ENV_VALUES:
        return None, f"{SECONDARY_ENV} is a placeholder value"
    if token == (env.get("METACULUS_TOKEN") or "").strip():
        return None, f"{SECONDARY_ENV} is the same as the main token"
    return token, ""


def secondary_token(env=os.environ) -> str | None:
    """The second account's token, or None when the second bot must stay off."""
    return _token_or_reason(env)[0]


def _say(text: str) -> None:
    print(text, flush=True)


def _select_candidates(reports, captured):
    """(report, [(percentile, value), ...]) for successful numeric-type reports with captured values."""
    found = []
    for report in reports or []:
        if not isinstance(report, NumericReport):
            continue
        question = getattr(report, "question", None)
        if not isinstance(question, (NumericQuestion, DateQuestion)):
            continue
        for captured_question, pairs in captured or []:
            if captured_question is question:
                found.append((report, [(float(p), float(v)) for p, v in pairs]))
                break
    return found


def _bound(question, name: str) -> float:
    value = getattr(question, name)
    return value.timestamp() if isinstance(value, datetime) else float(value)


def _show_value(question, value: float) -> str:
    if isinstance(question, DateQuestion):
        return datetime.fromtimestamp(value, tz=timezone.utc).isoformat()
    return str(value)


def _comment_text(report, question, pairs, curve, fallback: bool) -> str:
    values = ", ".join(
        f"P{round(p * 100)}={_show_value(question, v)}" for p, v in pairs
    )
    below = f"{curve[0]:.4f}" if question.open_lower_bound else "n/a (closed)"
    above = f"{1 - curve[-1]:.4f}" if question.open_upper_bound else "n/a (closed)"
    lines = [NOTE, f"Declared percentiles: {values}",
             f"Probability below the range: {below}; above the range: {above}"]
    if fallback:
        lines.append(f"Note: {FALLBACK_NOTE}.")
    head = "\n".join(lines) + "\n\n"
    return (head + (report.explanation or ""))[:MAX_COMMENT_CHARS]


class _Worker:
    def __init__(self, candidates, tournament_id, publish, skip_existing, main_token,
                 second_token, make_client, build):
        self.candidates = candidates
        self.tournament_id = tournament_id
        self.publish = publish
        self.skip_existing = skip_existing
        self.main_token = main_token
        self.second_token = second_token
        self.make_client = make_client
        self.build = build
        self.stats = SecondaryStats(candidates=len(candidates))
        self.lock = threading.Lock()
        self.stop = threading.Event()

    def snapshot(self) -> SecondaryStats:
        with self.lock:
            return dataclasses.replace(self.stats)

    def _count(self, field: str) -> None:
        with self.lock:
            setattr(self.stats, field, getattr(self.stats, field) + 1)

    def _line(self, url: str, status: str, extra: str = "") -> None:
        if not self.stop.is_set():
            _say(f"[secondary] {url} status={status}{extra}")

    def run(self) -> None:
        try:
            self._run()
        except Exception as e:
            with self.lock:
                self.stats.error = type(e).__name__

    def _run(self) -> None:
        if not self.main_token:
            _say("[secondary] off: main token missing, cannot compare accounts")
            return
        main_id = self.make_client(token=self.main_token).get_current_user_id()
        client = self.make_client(token=self.second_token)
        if client.get_current_user_id() == main_id:
            _say("[secondary] off: both tokens belong to the same account")
            return
        open_by_id = {
            q.id_of_question: q
            for q in client.get_all_open_questions_from_tournament(self.tournament_id)
        }
        for report, pairs in self.candidates:
            if self.stop.is_set():
                break
            self._one(client, open_by_id, report, pairs)

    def _one(self, client, open_by_id, report, pairs) -> None:
        url = report.question.page_url
        try:
            question = open_by_id.get(report.question.id_of_question)
            if question is None:
                self._count("not_open")
                self._line(url, "not_open")
                return
            if self.skip_existing and question.already_forecasted:
                self._count("already")
                self._line(url, "already")
                return
            curve, fallback = self._curve(report, pairs, question)
            if not self.publish:
                self._line(url, "dry_run")
                return
            text = _comment_text(report, question, pairs, curve, fallback)
            if self.stop.is_set():
                return
            client.post_question_comment(
                question.id_of_post, text, is_private=True, included_forecast=False
            )
            if self.stop.is_set():
                return
            client.post_numeric_question_prediction(question.id_of_question, curve)
            self._count("fallback" if fallback else "posted")
            self._line(url, "fallback" if fallback else "posted")
        except Exception as e:
            self._count("failed")
            self._line(url, "failed", f" error={type(e).__name__}")

    def _curve(self, report, pairs, question) -> tuple[list[float], bool]:
        try:
            curve = self.build(
                pairs,
                lower_bound=_bound(question, "lower_bound"),
                upper_bound=_bound(question, "upper_bound"),
                open_lower_bound=question.open_lower_bound,
                open_upper_bound=question.open_upper_bound,
                zero_point=question.zero_point,
                cdf_size=question.cdf_size,
            )
            return list(curve), False
        except CurveNotSupported:
            return [p.percentile for p in report.prediction.get_cdf()], True


def _print_totals(stats: SecondaryStats) -> None:
    _say(
        f"[secondary total] recipe={RECIPE_VERSION} candidates={stats.candidates} "
        f"posted={stats.posted} fallback={stats.fallback} already={stats.already} "
        f"not_open={stats.not_open} failed={stats.failed} timed_out={stats.timed_out} "
        f"model_calls=0 cost=$0.0000"
    )
    if stats.error:
        _say(f"[secondary] stopped early: error={stats.error}")
    if stats.failed or stats.timed_out or stats.error:
        _say("::warning::Second bot: some questions failed, or the run stopped early or timed out "
             "(see the [secondary] lines).")


def run_secondary_safely(*, reports, captured, tournament_id, publish, skip_existing,
                         env=os.environ, make_client=MetaculusClient, build=build_curve,
                         timeout_seconds: float = 600) -> SecondaryStats:
    """Never raises an Exception. Posts only with the second account's token."""
    try:
        token, reason = _token_or_reason(env)
        if token is None:
            _say(f"[secondary] off: {reason}")
            return SecondaryStats()
        candidates = _select_candidates(reports, captured)
        if not candidates:
            _say("[secondary] nothing to do: no new numeric-type forecasts in this run")
            return SecondaryStats()
        worker = _Worker(candidates, tournament_id, publish, skip_existing,
                         (env.get("METACULUS_TOKEN") or "").strip(), token, make_client, build)
        thread = threading.Thread(target=worker.run, name="secondary-bot", daemon=True)
        thread.start()
        thread.join(timeout_seconds)
        if thread.is_alive():
            worker.stop.set()
            with worker.lock:
                worker.stats.timed_out = 1
            _say("[secondary] timed out; one post that was in progress may have an unknown result")
        stats = worker.snapshot()
        _print_totals(stats)
        return stats
    except Exception as e:
        _say(f"[secondary] stopped early: error={type(e).__name__}")
        return SecondaryStats(error=type(e).__name__)
