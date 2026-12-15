"""
Offline test for tools/scoreboard.py (design 08, section D and F).
No network: the API answers come from fake post JSON in the shape of Metaculus' /posts/ API
(the same shape the bot-review package reads), and fetch_posts gets a fake session.

Run from the repo root:  python tools/test_scoreboard.py

Contract used here:
  build_rows(primary_posts, secondary_posts | None, now) -> list[dict]
  summarize(rows) -> dict
  render_markdown(rows, summary, meta) -> str
  fetch_posts(token, tournament, session=requests) -> list[dict]       (GET only)
  bin_probability(cdf, resolution, scaling, question_type) -> float | None
  main(argv) -> int
Row keys: post_id, question_id, title, url, type, close_time, state, resolution,
  primary_forecast, primary_score, secondary_forecast, secondary_score, score_diff,
  ratio_score, outside, same_curve.
Summary keys: both_scored_n, diff_mean, diff_se, ratio_n, ratio_mean, ratio_se, outside_rate,
  primary_n, primary_mean, same_curve_n, secondary_missing_n.

Things the design leaves open and this test fixes (see the report): score_diff is
secondary minus main; the standard error is sd(ddof=1)/sqrt(n); "—" (U+2014) stands for a
missing mean or SE; meta for render_markdown carries the keys listed in META below.
"""
import json
import math
import os
import statistics
import sys
import tempfile
from datetime import datetime, timezone

sys.path.insert(0, os.path.join(os.getcwd(), "tools"))
sys.path.insert(0, os.getcwd())

import scoreboard as sbd  # noqa: E402

failures = []


def check(name, cond, detail=""):
    print(("PASS " if cond else "FAIL ") + name + (f"  [{detail}]" if (detail and not cond) else ""))
    if not cond:
        failures.append(name)


def isclose(a, b, tol=1e-9):
    return a is not None and b is not None and abs(a - b) <= tol


NOW = datetime(2026, 12, 15, 12, 0, tzinfo=timezone.utc)
PAST = "2026-12-14T03:00:00Z"
FUTURE = "2026-12-16T03:00:00Z"
ASCENDING = "—"

# ---------------------------------------------------------------- bin_probability
cdf9 = [0.04, 0.09, 0.19, 0.39, 0.59, 0.74, 0.84, 0.91, 0.95]           # 9 points, 8 bins, tails 0.04 / 0.05
scal9 = {"range_min": 0.0, "range_max": 8.0, "zero_point": None}
check("bin: answer 3 on a 0..8 grid falls in (2, 3], the 3rd bin",
      isclose(sbd.bin_probability(cdf9, "3", scal9, "numeric"), cdf9[3] - cdf9[2]))
check("bin: answer 2.5 falls in (2, 3]", isclose(sbd.bin_probability(cdf9, "2.5", scal9, "numeric"), cdf9[3] - cdf9[2]))
check("bin: the lower bound itself belongs to the first bin",
      isclose(sbd.bin_probability(cdf9, "0", scal9, "numeric"), cdf9[1] - cdf9[0]))
check("bin: just above the lower bound is the first bin",
      isclose(sbd.bin_probability(cdf9, "0.0001", scal9, "numeric"), cdf9[1] - cdf9[0]))
check("bin: the upper bound itself belongs to the last bin",
      isclose(sbd.bin_probability(cdf9, "8", scal9, "numeric"), cdf9[8] - cdf9[7]))
check("bin: answer 1 (a grid point) is (0, 1], the first bin",
      isclose(sbd.bin_probability(cdf9, "1", scal9, "numeric"), cdf9[1] - cdf9[0]))
check("bin: below_lower_bound is cdf[0]", isclose(sbd.bin_probability(cdf9, "below_lower_bound", scal9, "numeric"), 0.04))
check("bin: above_upper_bound is 1 - cdf[-1]", isclose(sbd.bin_probability(cdf9, "above_upper_bound", scal9, "numeric"), 0.05))
check("bin: unreadable answer gives None", sbd.bin_probability(cdf9, "not a number", scal9, "numeric") is None)
check("bin: empty answer gives None", sbd.bin_probability(cdf9, "", scal9, "numeric") in (None,))
# A decimal grid point that is not exactly representable (0.3 * 10 = 3.0000000000000004).
cdf11 = [(i / 10) ** 2 for i in range(11)]
scal01 = {"range_min": 0.0, "range_max": 1.0, "zero_point": None}
check("bin: answer 0.3 on a 0..1 grid of 11 points is (0.2, 0.3] despite float noise",
      isclose(sbd.bin_probability(cdf11, "0.3", scal01, "numeric"), 0.3 ** 2 - 0.2 ** 2, 1e-9))
check("bin: answer 0.35 is (0.3, 0.4]", isclose(sbd.bin_probability(cdf11, "0.35", scal01, "numeric"), 0.4 ** 2 - 0.3 ** 2))
# Log scale: location of x is ln(x) / ln(1001) for range 1..1001 with zero point 0.
scal_log = {"range_min": 1.0, "range_max": 1001.0, "zero_point": 0.0}
check("bin: log-scaled question: x = 10 is at location 0.333, the 4th bin (0.3, 0.4]",
      isclose(sbd.bin_probability(cdf11, "10", scal_log, "numeric"), cdf11[4] - cdf11[3]))
check("bin: log-scaled question: x = 1 is the lower bound, first bin",
      isclose(sbd.bin_probability(cdf11, "1", scal_log, "numeric"), cdf11[1] - cdf11[0]))
# Date questions: ISO answer, timestamp range.
ts0 = datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp()
scal_date = {"range_min": ts0, "range_max": ts0 + 8 * 86400, "zero_point": None}
check("bin: date answer 2026-01-04 is a grid point, the (2, 3] bin",
      isclose(sbd.bin_probability(cdf9, "2026-01-04T00:00:00Z", scal_date, "date"), cdf9[3] - cdf9[2]))
check("bin: date answer with a UTC offset is read as the same instant",
      isclose(sbd.bin_probability(cdf9, "2026-01-04T09:00:00+09:00", scal_date, "date"), cdf9[3] - cdf9[2]))
check("bin: date answer 2026-01-04T12:00 is in (3, 4]",
      isclose(sbd.bin_probability(cdf9, "2026-01-04T12:00:00Z", scal_date, "date"), cdf9[4] - cdf9[3]))
check("bin: date question, below_lower_bound is cdf[0]",
      isclose(sbd.bin_probability(cdf9, "below_lower_bound", scal_date, "date"), 0.04))
# Discrete: nominal value (bin centre) falls in its own bin. Range -0.5..7.5, bins of width 1.
scal_disc = {"range_min": -0.5, "range_max": 7.5, "zero_point": None}
check("bin: discrete answer 2 (centre of (1.5, 2.5]) is the 3rd bin",
      isclose(sbd.bin_probability(cdf9, "2", scal_disc, "discrete"), cdf9[3] - cdf9[2]))
check("bin: discrete answer 0 is the first bin", isclose(sbd.bin_probability(cdf9, "0", scal_disc, "discrete"), cdf9[1] - cdf9[0]))
check("bin: discrete answer 7 is the last bin", isclose(sbd.bin_probability(cdf9, "7", scal_disc, "discrete"), cdf9[8] - cdf9[7]))


# ---------------------------------------------------------------- fake API posts
def scaling(lo=0.0, hi=8.0, n=8, zp=None):
    return {"range_min": lo, "range_max": hi, "zero_point": zp, "inbound_outcome_count": n,
            "continuous_range": [lo + (hi - lo) * i / n for i in range(n + 1)],
            "nominal_min": lo, "nominal_max": hi}


def forecast(values, ts=1_765_000_000.0):
    return {"start_time": ts, "end_time": None, "forecast_values": values}


def question(qid, title, qtype, status, resolution=None, close=PAST, latest=None, score=None,
             scal=None, options=None, label=""):
    q = {"id": qid, "title": title, "type": qtype, "status": status, "resolution": resolution,
         "scheduled_close_time": close, "actual_close_time": close if status != "open" else None,
         "actual_resolve_time": None, "open_time": "2026-12-14T00:00:00Z", "label": label,
         "my_forecasts": {"history": [latest] if latest else [], "latest": latest,
                          "score_data": ({"spot_peer_score": score} if score is not None else {})}}
    if scal is not None:
        q["scaling"] = scal
    if options is not None:
        q["options"] = options
    return q


def post(pid, q=None, title=None, group=None, conditional=None):
    p = {"id": pid, "title": title or (q or {}).get("title") or f"post {pid}",
         "published_at": "2026-12-14T00:00:00Z",
         "projects": {"default_project": {"id": 9, "slug": "minibench", "name": "MiniBench"}}}
    if q is not None:
        p["question"] = q
    if group is not None:
        p["group_of_questions"] = {"questions": group, "fine_print": "", "description": "", "resolution_criteria": ""}
    if conditional is not None:
        p["conditional"] = conditional
    return p


PRIM = forecast(cdf9)
SEC_CDF = [0.08, 0.13, 0.23, 0.48, 0.63, 0.75, 0.84, 0.90, 0.90]    # inc at bin 3 = 0.25, cdf[0] = 0.08, tail 0.10
SEC = forecast(SEC_CDF)
SECRET_MEDIAN_CDF = [0.0125 * i + 0.0001 for i in range(9)]      # open question: values must stay hidden

TITLE = {k: f"Title-{k}" for k in ("bin", "r2", "r3", "r4", "r5", "r6", "r7", "r8", "r9", "g1", "g2",
                                   "annul", "unres", "open", "upc", "cond", "mc")}
# (primary question, secondary question) pairs by key.
PAIRS = {}


def pair(key, pid, qid, qtype, status, resolution, p_latest, s_latest, p_score, s_score, scal=None,
         options=None, close=PAST):
    PAIRS[key] = (
        post(pid, question(qid, TITLE[key], qtype, status, resolution, close, p_latest, p_score, scal, options)),
        post(pid, question(qid, TITLE[key], qtype, status, resolution, close, s_latest, s_score, scal, options)),
    )


sc8 = scaling(0.0, 8.0, 8)
pair("bin", 11, 101, "binary", "resolved", "yes", forecast([0.7, 0.3]), None, 10.0, None)
pair("r2", 12, 102, "numeric", "resolved", "3", PRIM, SEC, 20.0, 24.0, sc8)
pair("r3", 13, 103, "numeric", "resolved", "below_lower_bound", PRIM, SEC, -10.0, 5.0, sc8)
pair("r4", 14, 104, "numeric", "resolved", "above_upper_bound", PRIM, SEC, 6.0, None, sc8)
pair("r5", 15, 105, "numeric", "resolved", "3", PRIM, PRIM, 2.0, 2.0, sc8)
pair("r7", 17, 107, "date", "resolved", "2026-01-04T00:00:00Z", PRIM, SEC, 8.0, 11.0,
     scaling(ts0, ts0 + 8 * 86400, 8))
pair("r8", 18, 108, "discrete", "resolved", "2", PRIM, SEC, 3.0, 1.0, scaling(-0.5, 7.5, 8))
pair("unres", 31, 131, "numeric", "closed", None, PRIM, SEC, None, None, sc8)
pair("annul", 30, 130, "numeric", "resolved", "annulled", PRIM, SEC, 100.0, 100.0, sc8)
pair("open", 40, 140, "numeric", "open", None, forecast(SECRET_MEDIAN_CDF), forecast([c * 0.9 for c in SECRET_MEDIAN_CDF]),
     None, None, scaling(0.0, 987654.0, 8), close=FUTURE)
pair("upc", 41, 141, "binary", "upcoming", None, forecast([0.3827, 0.6173]), None, None, None, close=FUTURE)
pair("mc", 19, 109, "multiple_choice", "resolved", "b", forecast([0.2, 0.5, 0.3]), None, 4.0, None,
     options=["a", "b", "c"])
# group: two numeric sub-questions
g1 = question(121, TITLE["g1"], "numeric", "resolved", "3", PAST, PRIM, 5.0, sc8, label="first")
g2 = question(122, TITLE["g2"], "numeric", "resolved", "3", PAST, PRIM, 7.0, sc8, label="second")
g1s = question(121, TITLE["g1"], "numeric", "resolved", "3", PAST, SEC, 6.0, sc8, label="first")
g2s = question(122, TITLE["g2"], "numeric", "resolved", "3", PAST, SEC, 9.0, sc8, label="second")
GROUP_P, GROUP_S = post(120, group=[g1, g2], title="group post"), post(120, group=[g1s, g2s], title="group post")
COND = post(150, conditional={"condition": question(151, "cond-parent", "binary", "resolved", "yes"),
                              "condition_child": question(152, "cond-child", "numeric", "resolved", "3", scal=sc8),
                              "question_yes": question(153, "cond-yes", "numeric", "resolved", "3", latest=PRIM, score=3.0, scal=sc8),
                              "question_no": question(154, "cond-no", "numeric", "resolved", "3", latest=PRIM, score=4.0, scal=sc8)},
            title="conditional post")
WEIRD = post(160, q={"id": 161, "title": "weird", "type": "something_new", "status": "resolved", "resolution": "x",
                     "my_forecasts": {"latest": forecast([0.1, 0.9]), "history": [], "score_data": {"spot_peer_score": 77.0}}})

KEYS_A = ["bin", "r2", "r3", "r4", "r5", "r7", "r8", "unres", "annul", "open", "upc", "mc"]
primary_A = [PAIRS[k][0] for k in KEYS_A] + [GROUP_P, COND, WEIRD]
secondary_A = [PAIRS[k][1] for k in KEYS_A] + [GROUP_S]
rows = sbd.build_rows(primary_A, secondary_A, NOW)
byq = {r["question_id"]: r for r in rows if r["question_id"] is not None}

# ---------------------------------------------------------------- rows
KEYSET = {"post_id", "question_id", "title", "url", "type", "close_time", "state", "resolution",
          "primary_forecast", "primary_score", "secondary_forecast", "secondary_score",
          "score_diff", "ratio_score", "outside", "same_curve"}
check("rows: every row has exactly the contract keys", all(set(r) == KEYSET for r in rows))
check("rows: one row per question, groups split, unknown posts one 'not applicable' row each",
      len([r for r in rows if r["post_id"] != 150]) == 12 + 2 + 1, str(len(rows)))
check("rows: ids, titles and links",
      byq[102]["post_id"] == 12 and byq[102]["title"] == TITLE["r2"] and "12" in byq[102]["url"]
      and byq[102]["url"].startswith("https://www.metaculus.com/questions/12"))
check("rows: type is the API type", [byq[i]["type"] for i in (101, 102, 107, 108, 109)]
      == ["binary", "numeric", "date", "discrete", "multiple_choice"])
check("rows: states (resolved, unresolved, annulled, open, upcoming)",
      [byq[i]["state"] for i in (102, 131, 130, 140, 141)] == ["解決", "未解決", "無効", "受付中", "受付中"])
check("rows: a closed question whose close time is still in the future counts as open",
      next(r for r in sbd.build_rows([post(70, question(170, "late", "binary", "closed", None, FUTURE,
                                                        forecast([0.2, 0.8])))], None, NOW))["state"] == "受付中")
check("rows: resolution is carried for resolved questions", byq[102]["resolution"] == "3" and byq[103]["resolution"] == "below_lower_bound")

# open questions: no forecast values anywhere
for qid in (140, 141):
    r = byq[qid]
    check(f"rows: open question {qid} shows no forecast", r["primary_forecast"] is None and r["secondary_forecast"] is None)
    check(f"rows: open question {qid} has no scores or ratio", r["primary_score"] is None and r["secondary_score"] is None
          and r["score_diff"] is None and r["ratio_score"] is None)
dump = json.dumps(rows, ensure_ascii=False, default=str)
check("rows: open forecast values do not appear in the JSON of the rows",
      all(s not in dump for s in ("6173", "3827", "987654", "0.0126", "0.0251")))

# forecasts shown
check("rows: binary shows the probability of yes (0.3)",
      "0.3" in str(byq[101]["primary_forecast"]) or "30" in str(byq[101]["primary_forecast"]))
check("rows: multiple choice shows the largest option and its probability",
      "b" in str(byq[109]["primary_forecast"]) and ("0.5" in str(byq[109]["primary_forecast"]) or "50" in str(byq[109]["primary_forecast"])))
check("rows: numeric shows the median (cdf crosses 0.5 in (3, 4]: about 3.55)",
      isclose(float(byq[102]["primary_forecast"]), 3.0 + (0.5 - 0.39) / (0.59 - 0.39), 1e-6))
check("rows: the second bot's median is its own (cdf crosses 0.5 in (3, 4])",
      isclose(float(byq[102]["secondary_forecast"]), 3.0 + (0.5 - 0.48) / (0.63 - 0.48), 1e-6))
check("rows: date question shows a median (not missing)", byq[107]["primary_forecast"] not in (None, "予測なし"))
check("rows: discrete question shows a median", isinstance(byq[108]["primary_forecast"], (int, float))
      or str(byq[108]["primary_forecast"]).replace(".", "", 1).replace("-", "", 1).isdigit())
check("rows: no forecast of the second bot is shown as 予測なし", byq[101]["secondary_forecast"] == "予測なし")
check("rows: unresolved question still shows both forecasts",
      byq[131]["primary_forecast"] not in (None, "予測なし") and byq[131]["secondary_forecast"] not in (None, "予測なし"))

# scores
check("rows: scores come from my_forecasts.score_data.spot_peer_score",
      (byq[102]["primary_score"], byq[102]["secondary_score"]) == (20.0, 24.0))
check("rows: a missing score is None, not 0", byq[104]["secondary_score"] is None and byq[101]["secondary_score"] is None)
check("rows: score_diff is secondary minus main", byq[102]["score_diff"] == 4.0 and byq[103]["score_diff"] == 15.0)
check("rows: score_diff is None when one score is missing", byq[104]["score_diff"] is None and byq[101]["score_diff"] is None)

# ratio score
check("rows: ratio score = 50 ln(p2 / p1), answer in range (0.25 / 0.20)",
      isclose(byq[102]["ratio_score"], 50 * math.log(0.25 / 0.20)))
check("rows: ratio score below the lower bound uses cdf[0] (0.08 / 0.04)",
      isclose(byq[103]["ratio_score"], 50 * math.log(0.08 / 0.04)) and byq[103]["outside"] is True)
check("rows: ratio score above the upper bound uses 1 - cdf[-1] (0.10 / 0.05) even when the score is missing",
      isclose(byq[104]["ratio_score"], 50 * math.log(0.10 / 0.05)) and byq[104]["outside"] is True)
check("rows: answer inside the range is not outside", byq[102]["outside"] is False)
check("rows: same curve gives ratio score 0 and same_curve True",
      isclose(byq[105]["ratio_score"], 0.0) and byq[105]["same_curve"] is True)
check("rows: a different curve is not same_curve", byq[102]["same_curve"] is False)
check("rows: date question ratio score", isclose(byq[107]["ratio_score"], 50 * math.log(0.25 / 0.20)))
check("rows: discrete question ratio score (nominal answer 2 is the 3rd bin)",
      isclose(byq[108]["ratio_score"], 50 * math.log(0.25 / 0.20)))
check("rows: no ratio score for binary and multiple choice", byq[101]["ratio_score"] is None and byq[109]["ratio_score"] is None)
check("rows: group sub-questions each get their own row and ratio",
      isclose(byq[121]["ratio_score"], 50 * math.log(0.25 / 0.20)) and isclose(byq[122]["ratio_score"], 50 * math.log(0.25 / 0.20))
      and byq[121]["post_id"] == byq[122]["post_id"] == 120 and byq[121]["title"] != byq[122]["title"])
check("rows: annulled question is 無効 and its numbers do not matter downstream", byq[130]["state"] == "無効")

cond_rows = [r for r in rows if r["post_id"] == 150]
check("rows: conditional post is a 対象外 row with no values",
      len(cond_rows) >= 1 and all(r["state"] == "対象外" and r["primary_forecast"] is None
                                   and r["secondary_forecast"] is None and r["primary_score"] is None for r in cond_rows))
weird_rows = [r for r in rows if r["post_id"] == 160]
check("rows: unknown question type is a 対象外 row with no values",
      len(weird_rows) == 1 and weird_rows[0]["state"] == "対象外" and weird_rows[0]["primary_forecast"] is None
      and weird_rows[0]["primary_score"] is None)

# no forecast at all
none_rows = sbd.build_rows([post(80, question(180, "none", "numeric", "resolved", "3", PAST, None, 1.0, sc8))],
                           [post(80, question(180, "none", "numeric", "resolved", "3", PAST, None, None, sc8))], NOW)
check("rows: no forecast on a closed question is 予測なし on both sides",
      none_rows[0]["primary_forecast"] == "予測なし" and none_rows[0]["secondary_forecast"] == "予測なし")
check("rows: no forecast gives no ratio score", none_rows[0]["ratio_score"] is None)

# unreadable and missing second forecast
b_rows = sbd.build_rows(
    [post(90, question(190, "unread", "numeric", "resolved", "n/a", PAST, PRIM, 1.0, sc8)),
     post(91, question(191, "secmissing", "numeric", "resolved", "3", PAST, PRIM, 4.0, sc8)),
     post(92, question(192, "fine", "numeric", "resolved", "3", PAST, PRIM, 4.0, sc8))],
    [post(90, question(190, "unread", "numeric", "resolved", "n/a", PAST, SEC, 2.0, sc8)),
     post(91, question(191, "secmissing", "numeric", "resolved", "3", PAST, None, None, sc8)),
     post(92, question(192, "fine", "numeric", "resolved", "3", PAST, SEC, 5.0, sc8))], NOW)
bq = {r["question_id"]: r for r in b_rows}
check("rows: unreadable answer leaves the ratio score empty but keeps the scores",
      bq[190]["ratio_score"] is None and bq[190]["score_diff"] == 1.0)
check("rows: second bot missing on a numeric question: no ratio, no diff", bq[191]["ratio_score"] is None
      and bq[191]["secondary_forecast"] == "予測なし" and bq[191]["score_diff"] is None)

# no second bot at all
rows_none = sbd.build_rows(primary_A, None, NOW)
bn = {r["question_id"]: r for r in rows_none if r["question_id"] is not None}
check("rows: without a second bot its columns are empty and nothing is derived from them",
      all(r["secondary_forecast"] is None and r["secondary_score"] is None and r["score_diff"] is None
          and r["ratio_score"] is None for r in rows_none))
check("rows: without a second bot the main bot's columns are unchanged",
      bn[102]["primary_score"] == 20.0 and bn[102]["state"] == "解決" and bn[140]["primary_forecast"] is None)

# ---------------------------------------------------------------- summary
s = sbd.summarize(rows)
check("summary: has exactly the contract keys",
      set(s) == {"both_scored_n", "diff_mean", "diff_se", "ratio_n", "ratio_mean", "ratio_se", "outside_rate",
                 "primary_n", "primary_mean", "same_curve_n", "secondary_missing_n"})
diffs = [24 - 20, 5 - (-10), 2 - 2, 11 - 8, 1 - 3, 6 - 5, 9 - 7]   # r2 r3 r5 r7 r8 g1 g2 (secondary minus main)
check("summary: scored on both sides counts only rows with both scores (annulled and open left out): %d" % len(diffs),
      s["both_scored_n"] == len(diffs))
check("summary: mean score difference", isclose(s["diff_mean"], statistics.mean(diffs), 1e-9))
check("summary: standard error of the difference", isclose(s["diff_se"], statistics.stdev(diffs) / math.sqrt(len(diffs)), 1e-9))
ratios = [50 * math.log(0.25 / 0.20)] * 5 + [50 * math.log(2), 50 * math.log(2), 0.0]  # r2 r7 r8 g1 g2, r3 r4, r5
check("summary: ratio score count (numeric, date, discrete, including ones without a score and zeros)",
      s["ratio_n"] == len(ratios), str(s["ratio_n"]))
check("summary: ratio score mean", isclose(s["ratio_mean"], statistics.mean(ratios), 1e-9))
check("summary: ratio score standard error", isclose(s["ratio_se"], statistics.stdev(ratios) / math.sqrt(len(ratios)), 1e-9))
check("summary: share of answers outside the range (2 of 8)", isclose(s["outside_rate"], 2 / 8, 1e-9))
prim_scores = [10.0, 20.0, -10.0, 6.0, 2.0, 8.0, 3.0, 4.0, 5.0, 7.0]   # bin r2 r3 r4 r5 r7 r8 mc g1 g2
check("summary: main-bot-only count and mean (all scored valid rows, annulled left out)",
      s["primary_n"] == len(prim_scores) and isclose(s["primary_mean"], statistics.mean(prim_scores), 1e-9),
      f"{s['primary_n']} {s['primary_mean']}")
check("summary: same-curve count", s["same_curve_n"] == 1)
check("summary: no numeric question is missing on the second bot's side in this data", s["secondary_missing_n"] == 0)

sb_rows = b_rows
sb_sum = sbd.summarize(sb_rows)
check("summary: numeric questions with a main forecast but none from the second bot are counted", sb_sum["secondary_missing_n"] == 1)
check("summary: unreadable answer is left out of the ratio count (1 of 3)", sb_sum["ratio_n"] == 1)
one = sbd.summarize(sbd.build_rows([PAIRS["r2"][0]], [PAIRS["r2"][1]], NOW))
check("summary: standard error with fewer than 2 values is the dash",
      one["both_scored_n"] == 1 and one["diff_se"] == ASCENDING and one["ratio_se"] == ASCENDING)
sum_none = sbd.summarize(rows_none)
check("summary: without a second bot nothing is paired", sum_none["both_scored_n"] == 0 and sum_none["ratio_n"] == 0
      and sum_none["primary_n"] == 10)

# ---------------------------------------------------------------- markdown
META = {"tournament": "MiniBench 2026-12-14", "name": "MiniBench 2026-12-14", "tournament_name": "MiniBench 2026-12-14",
        "tournament_id": 33228, "id": 33228, "slug": "minibench", "first_published": "2026-12-14",
        "last_published": "2026-12-15", "first": "2026-12-14", "last": "2026-12-15",
        "first_published_date": "2026-12-14", "last_published_date": "2026-12-15",
        "published_from": "2026-12-14", "published_to": "2026-12-15", "generated_at": NOW.isoformat()}
md = sbd.render_markdown(rows, s, META)
check("markdown: returns text", isinstance(md, str) and len(md) > 200)
check("markdown: heading names the tournament, its id and the publication dates",
      all(x in md for x in ("MiniBench 2026-12-14", "33228", "2026-12-15")))
check("markdown: every question is a link", all(f"]({r['url']})" in md for r in rows if r["state"] != "対象外"))
check("markdown: open questions are marked 受付中", "受付中" in md)
check("markdown: nothing of an open question's forecast is in the table",
      all(x not in md for x in ("6173", "61.7", "3827", "38.2", "38.3", "987654", "0.0126", "0.0251")))
check("markdown: states are shown", all(x in md for x in ("未解決", "無効", "対象外")))
check("markdown: 予測なし is shown", "予測なし" in md)
check("markdown: same-curve count is labelled 対象外で同じ曲線", "対象外で同じ曲線" in md)
check("markdown: note that related questions make the standard error look small", "標準誤差" in md and "小さ" in md)
mean_d = statistics.mean(diffs)
check("markdown: the mean score difference is written out (rounded or not)",
      any(t in md for t in (f"{mean_d:.1f}", f"{mean_d:.2f}", f"{mean_d:.3f}", f"{mean_d:.4f}", str(mean_d)[:4])))
md_none = sbd.render_markdown(rows_none, sum_none, META)
check("markdown: renders without a second bot", isinstance(md_none, str) and "MiniBench 2026-12-14" in md_none)


# ---------------------------------------------------------------- fetch_posts with a fake session
class FakeResp:
    def __init__(self, payload, status=200):
        self.status_code = status
        self._p = payload
        self.text = json.dumps(payload)
        self.content = self.text.encode()
        self.headers = {}
        self.reason = "OK"
        self.url = ""

    def json(self):
        return self._p

    def raise_for_status(self):
        if self.status_code >= 400:
            import requests
            raise requests.exceptions.HTTPError(f"{self.status_code}")


class FakeSession:
    """GET only. The /posts/ list is paged by offset (a `next` link is given too)."""

    def __init__(self, all_posts, details=None, fail_on=None):
        self.all_posts = all_posts
        self.details = details or {}
        self.calls = []
        self.other_methods = []
        self.fail_on = fail_on

    def get(self, url, params=None, headers=None, timeout=None, **kw):
        self.calls.append({"url": url, "params": dict(params or {}), "headers": dict(headers or {})})
        if self.fail_on and self.fail_on in url:
            return FakeResp({"detail": "boom"}, 500)
        base = url.split("?")[0].rstrip("/")
        if base.endswith("/posts"):
            qs = dict(params or {})
            if "?" in url:
                from urllib.parse import parse_qs, urlparse
                for k, v in parse_qs(urlparse(url).query).items():
                    qs[k] = v[0]
            off = int(qs.get("offset", 0))
            lim = int(qs.get("limit", 100))
            chunk = self.all_posts[off:off + lim]
            nxt = (f"https://www.metaculus.com/api/posts/?limit={lim}&offset={off + lim}"
                   if off + lim < len(self.all_posts) else None)
            return FakeResp({"count": len(self.all_posts), "next": nxt, "results": chunk})
        pid = int(base.rsplit("/", 1)[1])
        return FakeResp(self.details[pid])

    def _bad(self, name):
        def f(*a, **k):
            self.other_methods.append(name)
            raise AssertionError(f"{name} must not be called")
        return f

    def __getattr__(self, name):
        if name in ("post", "put", "patch", "delete", "request", "head"):
            return self._bad(name)
        raise AttributeError(name)


many = [post(1000 + i, question(2000 + i, f"t{i}", "binary", "open", None, FUTURE)) for i in range(250)]
resolved_noscore = post(5000, question(6000, "needs detail", "numeric", "resolved", "3", PAST, PRIM, None, sc8))
resolved_detail = post(5000, question(6000, "needs detail", "numeric", "resolved", "3", PAST, PRIM, 12.5, sc8))
resolved_withscore = post(5001, question(6001, "has score", "numeric", "resolved", "3", PAST, PRIM, 3.0, sc8))
annulled_noscore = post(5002, question(6002, "annulled", "numeric", "resolved", "annulled", PAST, PRIM, None, sc8))
closed_unresolved = post(5003, question(6003, "unresolved", "numeric", "closed", None, PAST, PRIM, None, sc8))
sess = FakeSession(many + [resolved_noscore, resolved_withscore, annulled_noscore, closed_unresolved],
                   details={5000: resolved_detail})
got = sbd.fetch_posts("tok-123", "minibench", session=sess)
list_calls = [c for c in sess.calls if c["url"].rstrip("/").endswith("/posts") or "/posts/?" in c["url"]]
detail_calls = [c for c in sess.calls if c not in list_calls]
check("fetch: all pages are read (254 posts from 3 list requests)", len(got) == 254 and len(list_calls) == 3,
      f"{len(got)} posts, {len(list_calls)} list calls")
check("fetch: posts come back in order", [p["id"] for p in got[:250]] == [1000 + i for i in range(250)])
check("fetch: pages of at most 100", all(int(c["params"].get("limit", 100)) <= 100 for c in list_calls))
check("fetch: the tournament is passed to the list request",
      all("minibench" in json.dumps(c["params"]) or "minibench" in c["url"] for c in list_calls))
check("fetch: every request carries the token", all(c["headers"].get("Authorization") == "Token tok-123" for c in sess.calls))
check("fetch: only GET was used", sess.other_methods == [])
check("fetch: a resolved question without a score in the list is read again from /posts/{id}/ (once)",
      len(detail_calls) == 1 and detail_calls[0]["url"].rstrip("/").endswith("/posts/5000"))
by_id = {p["id"]: p for p in got}
check("fetch: the detail replaces the list entry", by_id[5000]["question"]["my_forecasts"]["score_data"].get("spot_peer_score") == 12.5)
check("fetch: no detail request for open, scored, annulled or unresolved questions", len(detail_calls) == 1)
sess_fail = FakeSession(many[:5], fail_on="/posts")
try:
    sbd.fetch_posts("tok", "minibench", session=sess_fail)
    raised = False
except Exception:
    raised = True
check("fetch: an HTTP error is raised, not swallowed", raised)
check("fetch: a tournament id given as a number is passed on",
      len(sbd.fetch_posts("tok", "33228", session=FakeSession(many[:3]))) == 3)

# ---------------------------------------------------------------- main
PRIMARY_TOKEN, SECOND_TOKEN = "scoreboard-main-token", "scoreboard-second-token"
fetched = []


def fake_fetch_factory(fail_for=None):
    def fake_fetch(token, tournament, session=None):
        fetched.append((token, str(tournament)))
        if fail_for == token:
            raise RuntimeError("API said no " + token)
        return primary_A if token == PRIMARY_TOKEN else secondary_A
    return fake_fetch


real_fetch = sbd.fetch_posts
saved_env = {k: os.environ.get(k) for k in ("METACULUS_TOKEN", "METACULUS_TOKEN_SECONDARY")}


def run_main(second_env, fail_for=None, tournament="33228"):
    with tempfile.TemporaryDirectory() as d:
        out_md, out_json = os.path.join(d, "scoreboard.md"), os.path.join(d, "scoreboard.json")
        os.environ["METACULUS_TOKEN"] = PRIMARY_TOKEN
        if second_env is None:
            os.environ.pop("METACULUS_TOKEN_SECONDARY", None)
        else:
            os.environ["METACULUS_TOKEN_SECONDARY"] = second_env
        fetched.clear()
        sbd.fetch_posts = fake_fetch_factory(fail_for)
        try:
            rc = sbd.main(["--tournament", tournament, "--output", out_md, "--json", out_json])
        except SystemExit as e:
            rc = e.code if isinstance(e.code, int) else 1
        finally:
            sbd.fetch_posts = real_fetch
        md_text = open(out_md, encoding="utf-8").read() if os.path.exists(out_md) else None
        json_text = open(out_json, encoding="utf-8").read() if os.path.exists(out_json) else None
        return rc, md_text, json_text, list(fetched)


try:
    rc, md_text, json_text, calls = run_main(SECOND_TOKEN)
    check("main: returns 0 and writes both files", rc == 0 and md_text and json_text)
    check("main: reads the tournament once per token (main account, then second account)",
          [c[0] for c in calls] == [PRIMARY_TOKEN, SECOND_TOKEN] and all(c[1] == "33228" for c in calls))
    check("main: the JSON file is valid JSON", bool(json_text) and isinstance(json.loads(json_text), (dict, list)))
    check("main: open questions' forecast values are in neither file",
          all(x not in (md_text or "") + (json_text or "") for x in ("6173", "3827", "987654", "0.0126", "0.0251")))
    check("main: tokens are not written to the output", all(t not in (md_text or "") + (json_text or "")
                                                            for t in (PRIMARY_TOKEN, SECOND_TOKEN)))
    for label, env_value in [("no second token", None), ("empty second token", ""), ("placeholder second token", "REPLACE_ME"),
                             ("second token equal to the main token", PRIMARY_TOKEN)]:
        rc, md_text, json_text, calls = run_main(env_value)
        check(f"main ({label}): builds the main bot's columns only", rc == 0 and md_text and len(calls) == 1
              and calls[0][0] == PRIMARY_TOKEN)
    rc, md_text, json_text, calls = run_main(SECOND_TOKEN, fail_for=PRIMARY_TOKEN)
    check("main: API failure of the main account: non-zero exit, no partial files", rc not in (0, None) and md_text is None and json_text is None)
    rc, md_text, json_text, calls = run_main(SECOND_TOKEN, fail_for=SECOND_TOKEN)
    check("main: API failure of the second account: non-zero exit, no partial files", rc not in (0, None) and md_text is None and json_text is None)
finally:
    for k, v in saved_env.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v
    sbd.fetch_posts = real_fetch

print("\nfailures:", failures)
sys.exit(1 if failures else 0)
