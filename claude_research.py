"""
Research step that calls Claude directly through the official Anthropic SDK,
with Anthropic's server-side web search tool.

Why this exists: in the 2026-11-29..12-01 dry runs, research that went through
litellm often came back saying the search tool "hit its usage limit" and fell
back to background knowledge. Calling the SDK directly lets us
  - resume `pause_turn` (a long server-side tool turn that stopped early),
  - see every search result block and its error code, and
  - count searches and cost ourselves.

Per-question limits (independent review r1, 2026-12-01): each resumed request
is a new request with its own `max_uses`, so the totals are enforced here
across resumes. A question stops resuming once it has used `max_searches`
searches in total or spent `RESEARCH_MAX_COST_USD` (default $1).

Transient failures never raise: a rate limit, overload, timeout or server
error, a refusal or an empty answer returns "" (the forecast is then made from
background knowledge) and is counted in STATS. Raising would make the question
fail and be researched again on every 20-minute run.
Configuration errors (bad request, authentication, permission, not found, or a
TypeError from an SDK that does not accept an argument) on the first request do
raise: they cost nothing, would repeat on every question, and must not silently
turn every forecast into a no-research one (independent review r2, N1). On a
resumed request they do not raise (the earlier requests were already paid for);
the research so far is used and marked as cut short.

Logs one line per question:
  [research] ... searches=<n> results=<n> errors={code: n} pauses=<n> stop=<reason> cost=$x
"""
from __future__ import annotations

import json
import logging
import os
from collections import Counter
from dataclasses import dataclass, field

import anthropic

logger = logging.getLogger(__name__)

# Prices (USD per million tokens) and per search: Opus 5.5 $4 / $20,
# Fable 5.2 $8 / $40. Cache reads are 0.05x input, 5-minute cache writes
# 1.25x input. Web search: $10 per 1,000 searches.
_PRICES = {
    "claude-opus-5-5": {"input": 4.0, "output": 20.0, "cache_read": 0.20, "cache_write": 5.0},
    "claude-fable-5-2": {"input": 8.0, "output": 40.0, "cache_read": 0.40, "cache_write": 10.0},
}
_SEARCH_PRICE = 10.0 / 1000

MAX_PAUSE_RESUMES = 4
MAX_SEARCHES_CAP = 10  # upper bound for the RESEARCH_MAX_SEARCHES override
DEFAULT_MAX_COST_USD = 1.0
MAX_SOURCES_LISTED = 20
_CONFIG_ERRORS = (
    anthropic.BadRequestError,
    anthropic.AuthenticationError,
    anthropic.PermissionDeniedError,
    anthropic.NotFoundError,
    TypeError,
)
CUT_SHORT_NOTE = "(Research was cut short (per-question limit or an API error) and may be incomplete.)\n\n"
_NO_SEARCH_PHRASES = ("usage limit", "search limit", "background knowledge", "limit exceeded")


@dataclass
class ResearchStats:
    questions: int = 0
    searches: int = 0
    results: int = 0
    errors: Counter = field(default_factory=Counter)
    cost_usd: float = 0.0
    no_search_questions: int = 0
    text_says_no_search: int = 0
    refusals: int = 0
    api_failures: int = 0
    config_failures: int = 0
    empty_research: int = 0
    capped: Counter = field(default_factory=Counter)

    def summary(self) -> str:
        return (
            f"[research total] questions={self.questions} searches={self.searches} "
            f"results={self.results} errors={dict(self.errors)} "
            f"questions_without_search_results={self.no_search_questions} "
            f"text_says_no_search={self.text_says_no_search} "
            f"refusals={self.refusals} api_failures={self.api_failures} "
            f"config_failures={self.config_failures} "
            f"empty_research={self.empty_research} capped={dict(self.capped)} "
            f"cost=${self.cost_usd:.4f}"
        )


def _excerpt(block, limit: int = 1200) -> str:
    try:
        data = block.model_dump(exclude_none=True)
    except AttributeError:
        data = getattr(block, "__dict__", {"type": getattr(block, "type", "?")})
    text = json.dumps(data, ensure_ascii=False, default=str)
    return text if len(text) <= limit else text[:limit] + f"...(+{len(text) - limit} chars)"


STATS = ResearchStats()
_client: anthropic.AsyncAnthropic | None = None


def _get_client() -> anthropic.AsyncAnthropic:
    global _client
    if _client is None:
        _client = anthropic.AsyncAnthropic(timeout=180.0, max_retries=2)
    return _client


def _cost(model: str, usage, requested_model: str = "") -> float:
    """Cost of one response, priced by the model that actually answered."""
    p = _PRICES.get(model)
    if p is None:
        logger.warning(
            f"[research] no price for model {model!r}; using {requested_model!r} prices"
        )
        p = _PRICES.get(requested_model)
    if p is None:
        return 0.0
    cost = (
        usage.input_tokens * p["input"]
        + usage.output_tokens * p["output"]
        + (usage.cache_read_input_tokens or 0) * p["cache_read"]
        + (usage.cache_creation_input_tokens or 0) * p["cache_write"]
    ) / 1_000_000
    stu = getattr(usage, "server_tool_use", None)
    if stu is not None:
        cost += (stu.web_search_requests or 0) * _SEARCH_PRICE
    return cost


def _one_line(text: str, limit: int = 150) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _env_int(name: str, default: int, low: int, high: int) -> int:
    raw = os.getenv(name)
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        logger.warning(f"[research] {name}={raw!r} is not a number; using {default}")
        return default
    return max(low, min(high, value))


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        logger.warning(f"[research] {name}={raw!r} is not a number; using {default}")
        return default
    return value if value > 0 else default


async def research_with_web_search(
    prompt: str,
    model: str = "claude-opus-5-5",
    effort: str = "medium",
    max_searches: int = 5,
    question_url: str = "",
) -> str:
    client = _get_client()
    messages: list = [{"role": "user", "content": prompt}]
    # Overridable from the workflow for experiments:
    #   RESEARCH_SEARCH_TOOL: web_search_20260209 (dynamic filtering, the model
    #     filters results with code) or web_search_20250305 (basic).
    #   RESEARCH_MAX_SEARCHES: total searches per question (1..10).
    #   RESEARCH_MAX_COST_USD: stop resuming once a question has cost this much.
    # Default is the basic tool: in the 2026-12-01 dry runs, web_search_20260209
    # batched searches in one code cell, hit max_uses mid-cell ("Server tool use
    # limit exceeded during code execution") and lost those results; 5 of 10
    # research texts fell back to background knowledge. The basic tool had 0.
    search_tool = os.getenv("RESEARCH_SEARCH_TOOL") or "web_search_20250305"
    if search_tool not in ("web_search_20250305", "web_search_20260209"):
        logger.warning(f"[research] unknown RESEARCH_SEARCH_TOOL={search_tool!r}; using web_search_20250305")
        search_tool = "web_search_20250305"
    max_searches = _env_int("RESEARCH_MAX_SEARCHES", max_searches, 1, MAX_SEARCHES_CAP)
    max_cost = _env_float("RESEARCH_MAX_COST_USD", DEFAULT_MAX_COST_USD)

    searches = 0
    results = 0
    errors: Counter = Counter()
    block_types: Counter = Counter()
    pauses = 0
    cost = 0.0
    texts: list[str] = []
    sources: dict[str, str] = {}  # cited url -> title, in first-cited order
    stop = "none"
    answered_by = model
    capped = ""
    failed = False

    while True:
        # Each request gets only the searches left for this question.
        tools = [{"type": search_tool, "name": "web_search", "max_uses": max_searches - searches}]
        try:
            response = await client.beta.messages.create(
                model=model,
                max_tokens=16000,
                thinking={"type": "adaptive"},
                output_config={"effort": effort},
                tools=tools,
                messages=messages,
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
            )
        except _CONFIG_ERRORS as e:
            STATS.config_failures += 1
            if pauses == 0:
                # First request: nothing was spent, and the same error would
                # repeat on every question. Fail the question loudly.
                logger.exception(f"[research] {question_url} configuration error; not retrying")
                raise
            # A resumed request failed: the earlier requests were paid for, so
            # keep what we have instead of failing the question and paying for
            # the research again on the next run (independent review r3, new-1).
            logger.warning(
                f"[research] {question_url} resumed request failed: {type(e).__name__}: {e}; "
                f"using the research so far"
            )
            stop = f"error:{type(e).__name__}"
            capped = "error"
            break
        except Exception as e:  # noqa: BLE001 - transient: research must not fail the question
            logger.warning(f"[research] {question_url} API call failed: {type(e).__name__}: {e}")
            failed = True
            stop = f"error:{type(e).__name__}"
            break
        answered_by = getattr(response, "model", None) or model
        cost += _cost(answered_by, response.usage, model)
        searches_before = searches
        stop = response.stop_reason

        for block in response.content:
            block_types[block.type] += 1
            if block.type not in ("text", "thinking", "web_search_tool_result"):
                # Code the model ran to filter search results, its output, and
                # any other tool blocks: log a short excerpt for diagnosis.
                logger.info(f"[research-block] {question_url} {_excerpt(block)}")
            if block.type == "server_tool_use" and block.name == "web_search":
                searches += 1
            elif block.type == "web_search_tool_result":
                content = block.content
                if isinstance(content, list):
                    results += len(content)
                else:
                    errors[getattr(content, "error_code", "unknown")] += 1
            elif block.type == "text" and block.text:
                texts.append(block.text)
                for citation in getattr(block, "citations", None) or []:
                    url = getattr(citation, "url", None)
                    if url and url not in sources:
                        sources[url] = (getattr(citation, "title", None) or "").strip()

        # Searches run inside code execution (web_search_20260209) may not show
        # up as blocks; the billed count in usage covers them.
        stu = getattr(response.usage, "server_tool_use", None)
        billed = (getattr(stu, "web_search_requests", 0) or 0) if stu is not None else 0
        searches = max(searches, searches_before + billed)

        if response.stop_reason != "pause_turn":
            break
        if pauses >= MAX_PAUSE_RESUMES:
            capped = "pauses"
            break
        if searches >= max_searches:
            capped = "searches"
            break
        if cost >= max_cost:
            capped = "cost"
            break
        pauses += 1
        messages.append({"role": "assistant", "content": response.content})

    research_text = "".join(texts).strip()
    if stop == "refusal" or failed:
        research_text = ""
    elif capped and research_text:
        research_text = CUT_SHORT_NOTE + research_text
    # Judge the "no search" wording on the model's own text, before the list of
    # page titles is added (review r5, light-1).
    says_no_search = any(p in research_text.lower() for p in _NO_SEARCH_PHRASES)
    listed: list = []
    if research_text and sources:
        # The text blocks carry their sources only as citation objects; without
        # this list the forecaster and the posted summary never see the URLs
        # (2026-12-01 posted comment: "the research does not include URLs").
        # Titles come from web pages: keep them on one line and short.
        listed = list(sources.items())[:MAX_SOURCES_LISTED]
        research_text += "\n\nSources cited in this research:\n" + "\n".join(
            f"- {_one_line(title)} {url}" if title else f"- {url}" for url, title in listed
        )
    logger.info(
        f"[research] {question_url} model={answered_by} tool={search_tool} "
        f"max_uses={max_searches} searches={searches} results={results} "
        f"errors={dict(errors)} pauses={pauses} stop={stop} capped={capped or '-'} "
        f"text_says_no_search={says_no_search} empty={not research_text} sources={len(sources)}/{len(listed)} "
        f"blocks={dict(block_types)} cost=${cost:.4f}"
    )

    STATS.questions += 1
    STATS.searches += searches
    STATS.results += results
    STATS.errors.update(errors)
    STATS.cost_usd += cost
    if results == 0:
        STATS.no_search_questions += 1
    if says_no_search:
        STATS.text_says_no_search += 1
    if stop == "refusal":
        STATS.refusals += 1
    if failed:
        STATS.api_failures += 1
    if not research_text:
        STATS.empty_research += 1
    if capped:
        STATS.capped[capped] += 1

    return research_text
