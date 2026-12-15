"""
Scoreboard for the main bot and the second bot (design 08, section D and H).

Read only: it uses GET requests (the /posts/ list and, for a resolved question whose score
is missing from the list, /posts/{id}/). Nothing is posted anywhere. The two accounts are read
with their own tokens. Without a usable second token the second bot's columns stay empty.

    python tools/scoreboard.py --tournament minibench --output scoreboard.md --json scoreboard.json

Open questions (and upcoming ones) are shown only as "受付中": no forecast value is written to
the Markdown or the JSON for them.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
import time
from datetime import datetime, timezone

import requests

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

API_BASE = "https://www.metaculus.com/api"
PAGE_SIZE = 100
PAUSE_SECONDS = 0.3
DASH = "—"

OPEN, UNRESOLVED, RESOLVED, INVALID, OUT_OF_SCOPE = "受付中", "未解決", "解決", "無効", "対象外"
NO_FORECAST = "予測なし"
NUMERIC_TYPES = ("numeric", "discrete", "date")
KNOWN_TYPES = ("binary", "multiple_choice") + NUMERIC_TYPES
SAME_CURVE_TOL = 1e-9


# ---------------------------------------------------------------- tokens
def second_token(env=os.environ) -> str | None:
    """Same rule as secondary_bot.secondary_token (kept here so no model library is imported)."""
    from bot_helpers import _PLACEHOLDER_ENV_VALUES

    token = (env.get("METACULUS_TOKEN_SECONDARY") or "").strip()
    if not token or token in _PLACEHOLDER_ENV_VALUES:
        return None
    if token == (env.get("METACULUS_TOKEN") or "").strip():
        return None
    return token


# ---------------------------------------------------------------- reading the API
def _headers(token: str) -> dict:
    return {"Authorization": f"Token {token}"}


def _questions_of(post: dict) -> list[dict]:
    if isinstance(post.get("question"), dict):
        return [post["question"]]
    group = post.get("group_of_questions")
    if isinstance(group, dict):
        return [q for q in group.get("questions") or [] if isinstance(q, dict)]
    return []


def _score_of(question: dict) -> float | None:
    data = (question.get("my_forecasts") or {}).get("score_data") or {}
    score = data.get("spot_peer_score")
    if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score):
        return None
    return float(score)


def _needs_detail(post: dict) -> bool:
    for q in _questions_of(post):
        resolution = q.get("resolution")
        if q.get("status") != "resolved" or resolution in (None, "", "annulled", "ambiguous"):
            continue
        mine = q.get("my_forecasts") or {}
        has_forecast = bool(mine.get("latest") or mine.get("history"))
        if has_forecast and _score_of(q) is None:
            return True
    return False


class MissingForecastField(RuntimeError):
    """The API did not return the account's own forecasts at all."""


def fetch_posts(token: str, tournament, session=requests) -> list[dict]:
    """All posts of a tournament (GET only), with details for resolved questions lacking a score."""
    posts: list[dict] = []
    offset = 0
    while True:
        params = {"tournaments": str(tournament), "limit": PAGE_SIZE, "offset": offset,
                  "order_by": "published_time",
                  "with_cp": "true"}  # without it the list has no "my_forecasts" field
        response = session.get(f"{API_BASE}/posts/", params=params, headers=_headers(token),
                               timeout=60)
        response.raise_for_status()
        payload = response.json()
        results = payload.get("results") or []
        posts.extend(results)
        if not payload.get("next") or not results:
            break
        offset += PAGE_SIZE
        time.sleep(PAUSE_SECONDS)
    closed = [q for p in posts for q in _questions_of(p) if q.get("status") in ("closed", "resolved")]
    if closed and not any("my_forecasts" in q for q in closed):
        raise MissingForecastField  # never report this as "no forecast"
    for i, post in enumerate(posts):
        if _needs_detail(post):
            time.sleep(PAUSE_SECONDS)
            response = session.get(f"{API_BASE}/posts/{post['id']}/", headers=_headers(token),
                                   timeout=60)
            response.raise_for_status()
            posts[i] = response.json()
    return posts


# ---------------------------------------------------------------- scale and bins
def _location(x: float, scaling: dict) -> float:
    lo, hi, zero = float(scaling["range_min"]), float(scaling["range_max"]), scaling.get("zero_point")
    if zero is None:
        return (x - lo) / (hi - lo)
    ratio = (hi - zero) / (lo - zero)
    return math.log((x - lo) * (ratio - 1) / (hi - lo) + 1) / math.log(ratio)


def _value_at(location: float, scaling: dict) -> float:
    lo, hi, zero = float(scaling["range_min"]), float(scaling["range_max"]), scaling.get("zero_point")
    if zero is None:
        return lo + (hi - lo) * location
    ratio = (hi - zero) / (lo - zero)
    return lo + (hi - lo) * (ratio ** location - 1) / (ratio - 1)


def _answer_number(resolution, question_type: str) -> float | None:
    try:
        if question_type == "date":
            text = str(resolution).strip().replace("Z", "+00:00")
            moment = datetime.fromisoformat(text)
            if moment.tzinfo is None:
                moment = moment.replace(tzinfo=timezone.utc)
            return moment.timestamp()
        value = float(str(resolution).strip())
    except (ValueError, TypeError, OverflowError):
        return None
    return value if math.isfinite(value) else None


def _answer_location(resolution, scaling: dict, question_type: str) -> float | None:
    """Location of the answer on the 0..1 axis; below/above strings give -1 / 2."""
    if resolution == "below_lower_bound":
        return -1.0
    if resolution == "above_upper_bound":
        return 2.0
    x = _answer_number(resolution, question_type)
    if x is None:
        return None
    try:
        loc = _location(x, scaling)
    except (ValueError, ZeroDivisionError, KeyError, TypeError):
        return None
    if not math.isfinite(loc):
        return None
    for edge in (0.0, 1.0):  # an answer exactly on a bound must not fall outside by float noise
        if abs(loc - edge) < 1e-9:
            return edge
    return loc


def bin_probability(cdf, resolution, scaling, question_type) -> float | None:
    """Probability the forecast gave to the interval that holds the answer."""
    try:
        loc = _answer_location(resolution, scaling, question_type)
        if loc is None or len(cdf) < 3:
            return None
        if loc < 0:
            return float(cdf[0])
        if loc > 1:
            return 1.0 - float(cdf[-1])
        bins = len(cdf) - 1
        position = loc * bins
        nearest = round(position)
        if abs(position - nearest) < 1e-9:
            position = float(nearest)
        index = min(bins, max(1, math.ceil(position)))
        return float(cdf[index]) - float(cdf[index - 1])
    except (TypeError, ValueError, KeyError, IndexError):
        return None


def _median(cdf, scaling) -> float | None:
    bins = len(cdf) - 1
    if cdf[0] >= 0.5:
        return _value_at(0.0, scaling)
    for i in range(1, len(cdf)):
        if cdf[i] >= 0.5:
            span = cdf[i] - cdf[i - 1]
            frac = (0.5 - cdf[i - 1]) / span if span > 0 else 0.0
            return _value_at((i - 1 + frac) / bins, scaling)
    return _value_at(1.0, scaling)


# ---------------------------------------------------------------- rows
def _parse_time(text) -> datetime | None:
    try:
        moment = datetime.fromisoformat(str(text).replace("Z", "+00:00"))
    except (ValueError, TypeError):
        return None
    return moment if moment.tzinfo else moment.replace(tzinfo=timezone.utc)


def _state(q: dict, now: datetime) -> str:
    if q.get("type") not in KNOWN_TYPES:
        return OUT_OF_SCOPE
    if q.get("status") not in ("closed", "resolved"):
        return OPEN
    close = _parse_time(q.get("scheduled_close_time"))
    if close is not None and close > now:
        return OPEN
    resolution = q.get("resolution")
    if resolution in ("annulled", "ambiguous"):
        return INVALID
    if resolution in (None, ""):
        return UNRESOLVED
    return RESOLVED


def _forecast_values(q: dict | None):
    latest = ((q or {}).get("my_forecasts") or {}).get("latest")
    values = (latest or {}).get("forecast_values")
    if not isinstance(values, list) or not values:
        return None
    return values


def _show_forecast(q: dict, values) -> object:
    qtype = q["type"]
    try:
        if qtype == "binary":
            return float(values[1])
        if qtype == "multiple_choice":
            options = q.get("options") or []
            best = max(range(len(values)), key=lambda i: values[i])
            name = options[best] if best < len(options) else str(best)
            return f"{name} ({values[best]:.2f})"
        median = _median([float(v) for v in values], q["scaling"])
        if qtype == "date":
            return datetime.fromtimestamp(median, tz=timezone.utc).strftime("%Y-%m-%dT%H:%MZ")
        return float(median)
    except (TypeError, ValueError, KeyError, IndexError, OverflowError, OSError):
        return NO_FORECAST


def _same_curve(a, b) -> bool:
    return len(a) == len(b) and all(abs(float(x) - float(y)) <= SAME_CURVE_TOL for x, y in zip(a, b))


def _answer_info(q: dict, state: str):
    """(outside, closed_side_hit) for a numeric-type question with a readable answer."""
    if state != RESOLVED or q.get("type") not in NUMERIC_TYPES or not q.get("scaling"):
        return None, False
    loc = _answer_location(q.get("resolution"), q["scaling"], q["type"])
    if loc is None:
        return None, False
    if loc < 0:
        return True, q.get("resolution") != "below_lower_bound" and q.get("open_lower_bound") is False
    if loc > 1:
        return True, q.get("resolution") != "above_upper_bound" and q.get("open_upper_bound") is False
    return False, False


def _base_row(post: dict, q: dict | None, title: str) -> dict:
    return {
        "post_id": post.get("id"), "question_id": (q or {}).get("id"), "title": title,
        "url": f"https://www.metaculus.com/questions/{post.get('id')}/",
        "type": (q or {}).get("type"), "close_time": (q or {}).get("scheduled_close_time"),
        "state": OUT_OF_SCOPE, "resolution": None,
        "primary_forecast": None, "primary_score": None,
        "secondary_forecast": None, "secondary_score": None,
        "score_diff": None, "ratio_score": None, "outside": None, "same_curve": None,
    }


def _question_row(post: dict, q: dict, title: str, sec_q: dict | None, have_second: bool,
                  now: datetime) -> dict:
    row = _base_row(post, q, title)
    state = _state(q, now)
    row["state"] = state
    if state in (OPEN, OUT_OF_SCOPE):
        return row
    row["resolution"] = q.get("resolution")
    p_values = _forecast_values(q)
    row["primary_forecast"] = _show_forecast(q, p_values) if p_values else NO_FORECAST
    row["primary_score"] = _score_of(q)
    row["outside"], closed_side_hit = _answer_info(q, state)
    if not have_second:
        return row
    s_values = _forecast_values(sec_q)
    row["secondary_forecast"] = _show_forecast(q, s_values) if s_values else NO_FORECAST
    row["secondary_score"] = _score_of(sec_q) if sec_q else None
    if row["primary_score"] is not None and row["secondary_score"] is not None:
        row["score_diff"] = row["secondary_score"] - row["primary_score"]
    if q["type"] in NUMERIC_TYPES and p_values and s_values:
        row["same_curve"] = _same_curve(p_values, s_values)
        if state == RESOLVED and not closed_side_hit:
            p1 = bin_probability(p_values, q.get("resolution"), q.get("scaling"), q["type"])
            p2 = bin_probability(s_values, q.get("resolution"), q.get("scaling"), q["type"])
            if p1 and p2 and p1 > 0 and p2 > 0:
                row["ratio_score"] = 50 * math.log(p2 / p1)
    return row


def build_rows(primary_posts, secondary_posts, now) -> list[dict]:
    have_second = secondary_posts is not None
    second_by_qid = {}
    for post in secondary_posts or []:
        for q in _questions_of(post):
            second_by_qid[q.get("id")] = q
    rows = []
    for post in primary_posts:
        post_title = str(post.get("title") or "")
        if isinstance(post.get("question"), dict):
            q = post["question"]
            title = post_title or str(q.get("title") or "")
            rows.append(_question_row(post, q, title, second_by_qid.get(q.get("id")), have_second, now))
        elif isinstance(post.get("group_of_questions"), dict):
            for q in _questions_of(post):
                sub = str(q.get("title") or q.get("label") or "")
                title = sub if not post_title or post_title == sub else f"{post_title}: {sub}"
                rows.append(_question_row(post, q, title, second_by_qid.get(q.get("id")),
                                          have_second, now))
        else:
            rows.append(_base_row(post, None, post_title))
    return rows


# ---------------------------------------------------------------- summary
def _mean(values):
    return statistics.mean(values) if values else DASH


def _se(values):
    if len(values) < 2:
        return DASH
    return statistics.stdev(values) / math.sqrt(len(values))


def summarize(rows) -> dict:
    resolved = [r for r in rows if r["state"] == RESOLVED]
    diffs = [r["secondary_score"] - r["primary_score"] for r in resolved
             if r["primary_score"] is not None and r["secondary_score"] is not None]
    ratios = [r["ratio_score"] for r in resolved if r["ratio_score"] is not None]
    readable = [r for r in resolved if r["outside"] is not None]
    primary = [r["primary_score"] for r in resolved if r["primary_score"] is not None]
    missing = [r for r in rows if r["state"] in (RESOLVED, UNRESOLVED) and r["type"] in NUMERIC_TYPES
               and r["secondary_forecast"] == NO_FORECAST
               and r["primary_forecast"] not in (None, NO_FORECAST)]
    return {
        "both_scored_n": len(diffs), "diff_mean": _mean(diffs), "diff_se": _se(diffs),
        "ratio_n": len(ratios), "ratio_mean": _mean(ratios), "ratio_se": _se(ratios),
        "outside_rate": (sum(1 for r in readable if r["outside"]) / len(readable)) if readable else DASH,
        "primary_n": len(primary), "primary_mean": _mean(primary),
        "same_curve_n": sum(1 for r in resolved if r["same_curve"] is True),
        "secondary_missing_n": len(missing),
    }


# ---------------------------------------------------------------- Markdown
def _num(value, digits: int = 2) -> str:
    return f"{value:.{digits}f}" if isinstance(value, (int, float)) else str(value)


def _cell(value) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        value = f"{value:.6g}"
    return str(value).replace("|", "\\|").replace("\n", " ")


def _score_cell(value) -> str:
    return "" if value is None else f"{value:.2f}"


def _title_cell(row: dict) -> str:
    title = _cell(row["title"]).replace("[", "(").replace("]", ")")
    return f"[{title}]({row['url']})"


def _answer_cell(row: dict) -> str:
    if row["state"] == RESOLVED:
        return _cell(row["resolution"])
    return row["state"]


def render_markdown(rows, summary, meta) -> str:
    name = meta.get("name") or meta.get("tournament") or ""
    lines = [
        f"# 採点表：{name}（ID {meta.get('tournament_id', '')}）", "",
        f"- 問題の公開日：{meta.get('first_published', '')} 〜 {meta.get('last_published', '')}",
        f"- 作成：{meta.get('generated_at', '')}", "",
        "## まとめ", "",
        f"- 得点が両方にある問題：{summary['both_scored_n']} 件、得点の差（2体目−本番）の平均 "
        f"{_num(summary['diff_mean'])}、標準誤差 {_num(summary['diff_se'])}",
        f"- 確率比の得点（数値系）：{summary['ratio_n']} 件、平均 {_num(summary['ratio_mean'])}、"
        f"標準誤差 {_num(summary['ratio_se'])}",
        f"- 答えが範囲の外に出た割合：{_num(summary['outside_rate'], 3)}",
        f"- 本番だけの得点：{summary['primary_n']} 件、平均 {_num(summary['primary_mean'])}",
        f"- 対象外で同じ曲線（確率比の得点が0）：{summary['same_curve_n']} 件",
        f"- 本番に予測があり2体目に無い数値系の問題：{summary['secondary_missing_n']} 件",
        "- 注：関連の強い問題が含まれるため、標準誤差は実際より小さめに出る。", "",
        "## 問題ごと", "",
        "| 問題 | 種類 | 締切 | 答え | 本番の予測 | 本番の得点 | 2体目の予測 | 2体目の得点 | 得点の差 | 確率比の得点 |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append("| " + " | ".join([
            _title_cell(r), _cell(r["type"]), _cell(r["close_time"]), _answer_cell(r),
            _cell(r["primary_forecast"]), _score_cell(r["primary_score"]),
            _cell(r["secondary_forecast"]), _score_cell(r["secondary_score"]),
            _score_cell(r["score_diff"]), _score_cell(r["ratio_score"]),
        ]) + " |")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- main
def _meta(tournament: str, posts: list[dict], now: datetime) -> dict:
    project = ((posts[0].get("projects") or {}).get("default_project") or {}) if posts else {}
    dates = sorted(str(p["published_at"])[:10] for p in posts if p.get("published_at"))
    return {
        "tournament": tournament, "name": project.get("name") or tournament,
        "tournament_id": project.get("id", tournament), "slug": project.get("slug", tournament),
        "first_published": dates[0] if dates else "", "last_published": dates[-1] if dates else "",
        "generated_at": now.isoformat(timespec="seconds"),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Scoreboard for the main bot and the second bot")
    parser.add_argument("--tournament", required=True, help="slug or id (e.g. minibench or 33228)")
    parser.add_argument("--output", default="scoreboard.md")
    parser.add_argument("--json", dest="json_path", default="scoreboard.json")
    args = parser.parse_args(argv)

    token = (os.environ.get("METACULUS_TOKEN") or "").strip()
    if not token:
        print("METACULUS_TOKEN is not set", file=sys.stderr)
        return 2
    second = second_token(os.environ)
    if second is None:
        print("[scoreboard] second token is off: only the main bot's columns are built")
    try:
        primary_posts = fetch_posts(token, args.tournament)
        secondary_posts = fetch_posts(second, args.tournament) if second else None
        now = datetime.now(timezone.utc)
        rows = build_rows(primary_posts, secondary_posts, now)
        summary = summarize(rows)
        meta = _meta(args.tournament, primary_posts, now)
        markdown = render_markdown(rows, summary, meta)
        payload = json.dumps({"meta": meta, "summary": summary, "rows": rows},
                             ensure_ascii=False, indent=1, default=str)
    except Exception as e:  # type name only: messages can carry request details
        print(f"[scoreboard] failed: {type(e).__name__}", file=sys.stderr)
        return 1
    with open(args.output, "w", encoding="utf-8", newline="\n") as f:
        f.write(markdown)
    with open(args.json_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(payload + "\n")
    print(f"[scoreboard] wrote {args.output} and {args.json_path}: {len(rows)} rows")
    return 0


if __name__ == "__main__":
    sys.exit(main())
