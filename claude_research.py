"""
Research step that calls Claude directly through the official Anthropic SDK,
with Anthropic's server-side web search tool.

Why this exists: in the 2026-11-29..12-01 dry runs, research that went through
litellm often came back saying the search tool "hit its usage limit" and fell
back to background knowledge. Calling the SDK directly lets us
  - resume `pause_turn` (a long server-side tool turn that stopped early),
  - see every search result block and its error code, and
  - count searches and cost ourselves.

Logs one line per question:
  [research] searches=<n> results=<n> errors={code: n} pauses=<n> stop=<reason> cost=$x
"""
from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass, field

import anthropic

logger = logging.getLogger(__name__)

# Prices for the research model (USD per million tokens) and per search.
# Claude Opus 5.5: $4 input / $20 output, cache reads $0.20. Web search: $10 per 1,000.
_PRICES = {
    "claude-opus-5-5": {"input": 4.0, "output": 20.0, "cache_read": 0.20, "cache_write": 5.0},
}
_SEARCH_PRICE = 10.0 / 1000

MAX_PAUSE_RESUMES = 4


@dataclass
class ResearchStats:
    questions: int = 0
    searches: int = 0
    results: int = 0
    errors: Counter = field(default_factory=Counter)
    cost_usd: float = 0.0
    no_search_questions: int = 0

    def summary(self) -> str:
        return (
            f"[research total] questions={self.questions} searches={self.searches} "
            f"results={self.results} errors={dict(self.errors)} "
            f"questions_without_search_results={self.no_search_questions} "
            f"cost=${self.cost_usd:.4f}"
        )


STATS = ResearchStats()
_client: anthropic.AsyncAnthropic | None = None


def _get_client() -> anthropic.AsyncAnthropic:
    global _client
    if _client is None:
        _client = anthropic.AsyncAnthropic(timeout=600.0, max_retries=3)
    return _client


def _cost(model: str, usage) -> float:
    p = _PRICES.get(model)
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


async def research_with_web_search(
    prompt: str,
    model: str = "claude-opus-5-5",
    effort: str = "medium",
    max_searches: int = 5,
    question_url: str = "",
) -> str:
    client = _get_client()
    messages: list = [{"role": "user", "content": prompt}]
    tools = [{"type": "web_search_20260209", "name": "web_search", "max_uses": max_searches}]

    searches = 0
    results = 0
    errors: Counter = Counter()
    pauses = 0
    cost = 0.0
    texts: list[str] = []

    while True:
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
        cost += _cost(model, response.usage)

        for block in response.content:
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

        if response.stop_reason == "pause_turn" and pauses < MAX_PAUSE_RESUMES:
            pauses += 1
            messages.append({"role": "assistant", "content": response.content})
            continue
        break

    logger.info(
        f"[research] {question_url} model={response.model} searches={searches} "
        f"results={results} errors={dict(errors)} pauses={pauses} "
        f"stop={response.stop_reason} cost=${cost:.4f}"
    )

    STATS.questions += 1
    STATS.searches += searches
    STATS.results += results
    STATS.errors.update(errors)
    STATS.cost_usd += cost
    if results == 0:
        STATS.no_search_questions += 1

    if response.stop_reason == "refusal":
        return ""
    return "".join(texts).strip()
