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

import json
import logging
import os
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
    text_says_no_search: int = 0

    def summary(self) -> str:
        return (
            f"[research total] questions={self.questions} searches={self.searches} "
            f"results={self.results} errors={dict(self.errors)} "
            f"questions_without_search_results={self.no_search_questions} "
            f"text_says_no_search={self.text_says_no_search} "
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
    # Overridable from the workflow for experiments:
    #   RESEARCH_SEARCH_TOOL: web_search_20260209 (dynamic filtering, the model
    #     filters results with code) or web_search_20250305 (basic).
    #   RESEARCH_MAX_SEARCHES: max_uses for the tool.
    # Default is the basic tool: in the 2026-12-01 dry runs, web_search_20260209
    # batched searches in one code cell, hit max_uses mid-cell ("Server tool use
    # limit exceeded during code execution") and lost those results; 5 of 10
    # research texts fell back to background knowledge. The basic tool had 0.
    search_tool = os.getenv("RESEARCH_SEARCH_TOOL") or "web_search_20250305"
    max_searches = int(os.getenv("RESEARCH_MAX_SEARCHES") or max_searches)
    tools = [{"type": search_tool, "name": "web_search", "max_uses": max_searches}]

    searches = 0
    results = 0
    errors: Counter = Counter()
    block_types: Counter = Counter()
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

        if response.stop_reason == "pause_turn" and pauses < MAX_PAUSE_RESUMES:
            pauses += 1
            messages.append({"role": "assistant", "content": response.content})
            continue
        break

    research_text = "".join(texts)
    says_no_search = any(
        phrase in research_text.lower()
        for phrase in ("usage limit", "search limit", "background knowledge", "limit exceeded")
    )
    logger.info(
        f"[research] {question_url} model={response.model} tool={search_tool} "
        f"max_uses={max_searches} searches={searches} results={results} "
        f"errors={dict(errors)} pauses={pauses} stop={response.stop_reason} "
        f"text_says_no_search={says_no_search} blocks={dict(block_types)} cost=${cost:.4f}"
    )
    if says_no_search:
        STATS.text_says_no_search += 1

    STATS.questions += 1
    STATS.searches += searches
    STATS.results += results
    STATS.errors.update(errors)
    STATS.cost_usd += cost
    if results == 0:
        STATS.no_search_questions += 1

    if response.stop_reason == "refusal":
        return ""
    return research_text.strip()
