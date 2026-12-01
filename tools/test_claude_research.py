"""
Offline test for claude_research.research_with_web_search with a fake client.
No network: the Anthropic client is replaced before the function runs.

Run from the repo root:  python tools/test_claude_research.py
"""
import asyncio
import os
import sys
from types import SimpleNamespace as NS

sys.path.insert(0, os.getcwd())
import claude_research as cr  # noqa: E402


def usage(inp, out, searches):
    return NS(
        input_tokens=inp,
        output_tokens=out,
        cache_read_input_tokens=0,
        cache_creation_input_tokens=0,
        server_tool_use=NS(web_search_requests=searches),
    )


def search_use():
    return NS(type="server_tool_use", name="web_search")


def search_ok(n):
    return NS(type="web_search_tool_result", content=[NS(type="web_search_result")] * n)


def search_err(code):
    return NS(type="web_search_tool_result", content=NS(type="web_search_tool_result_error", error_code=code))


def text(t):
    return NS(type="text", text=t)


class FakeMessages:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        return self.responses.pop(0)


def fake_client(responses):
    msgs = FakeMessages(responses)
    return NS(beta=NS(messages=msgs)), msgs


def run(responses):
    cr.STATS = cr.ResearchStats()
    client, msgs = fake_client(responses)
    cr._client = client
    out = asyncio.run(cr.research_with_web_search("prompt", question_url="q"))
    return out, msgs


failures = []


def check(name, cond):
    print(("PASS " if cond else "FAIL ") + name)
    if not cond:
        failures.append(name)


# 1. pause_turn is resumed, searches/results/errors are counted, texts joined.
out, msgs = run([
    NS(model="claude-opus-5-5", stop_reason="pause_turn", usage=usage(1000, 100, 2),
       content=[search_use(), search_ok(5), search_use(), search_err("too_many_requests"), text("part one. ")]),
    NS(model="claude-opus-5-5", stop_reason="end_turn", usage=usage(2000, 500, 1),
       content=[search_use(), search_ok(3), text("part two.")]),
])
check("two API calls when the first one pauses", len(msgs.calls) == 2)
check("paused turn is sent back as the assistant message",
      msgs.calls[1]["messages"][-1]["role"] == "assistant")
check("texts are joined", out == "part one. part two.")
check("searches counted", cr.STATS.searches == 3)
check("results counted", cr.STATS.results == 8)
check("errors counted by code", dict(cr.STATS.errors) == {"too_many_requests": 1})
expected = (1000 * 4 + 100 * 20 + 2000 * 4 + 500 * 20) / 1e6 + 3 * 0.01
check("cost includes tokens and searches", abs(cr.STATS.cost_usd - expected) < 1e-9)
first = msgs.calls[0]
check("request uses web_search_20250305 by default",
      first["tools"][0]["type"] == "web_search_20250305" and first["tools"][0]["max_uses"] == 5)
check("request sets adaptive thinking and effort",
      first["thinking"] == {"type": "adaptive"} and first["output_config"] == {"effort": "medium"})
check("request has no temperature or budget_tokens",
      "temperature" not in first and "budget_tokens" not in str(first["thinking"]))

# 2. Pauses are capped so a stuck turn cannot loop forever.
paused = NS(model="claude-opus-5-5", stop_reason="pause_turn", usage=usage(10, 10, 0), content=[text("x")])
out, msgs = run([paused] * (cr.MAX_PAUSE_RESUMES + 1))
check("pause resumes are capped", len(msgs.calls) == cr.MAX_PAUSE_RESUMES + 1)

# 3. No search results counts as a question without search results.
out, msgs = run([NS(model="claude-opus-5-5", stop_reason="end_turn", usage=usage(10, 10, 1),
                    content=[search_use(), search_err("max_uses_exceeded"), text("from memory")])])
check("question without results is counted", cr.STATS.no_search_questions == 1)

# 4. A refusal returns an empty research string.
out, msgs = run([NS(model="claude-opus-5-5", stop_reason="refusal", usage=usage(10, 0, 0), content=[])])
check("refusal returns empty research", out == "")

# 5. Workflow overrides pick the tool type and max_uses; "no search" wording is counted.
os.environ["RESEARCH_SEARCH_TOOL"] = "web_search_20260209"
os.environ["RESEARCH_MAX_SEARCHES"] = "10"
out, msgs = run([NS(model="claude-opus-5-5", stop_reason="end_turn", usage=usage(10, 10, 1),
                    content=[NS(type="server_tool_use", name="code_execution", input={"code": "x"}),
                             text("The search tool hit its usage limit, so this is background knowledge.")])])
tool = msgs.calls[0]["tools"][0]
check("search tool type can be overridden", tool["type"] == "web_search_20260209")
check("max_uses can be overridden", tool["max_uses"] == 10)
check("'no search' wording is counted", cr.STATS.text_says_no_search == 1)
check("non-search tool block does not count as a search", cr.STATS.searches == 0)
del os.environ["RESEARCH_SEARCH_TOOL"], os.environ["RESEARCH_MAX_SEARCHES"]

print("\nfailures:", failures)
sys.exit(1 if failures else 0)
