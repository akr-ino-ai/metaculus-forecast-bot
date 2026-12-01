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
out, msgs = run([NS(model="claude-opus-5-5", stop_reason="end_turn", usage=usage(10, 10, 0),
                    content=[search_use(), search_err("max_uses_exceeded"), text("from memory")])])
check("question without results is counted", cr.STATS.no_search_questions == 1)

# 4. A refusal returns an empty research string.
out, msgs = run([NS(model="claude-opus-5-5", stop_reason="refusal", usage=usage(10, 0, 0), content=[])])
check("refusal returns empty research", out == "")

# 5. Workflow overrides pick the tool type and max_uses; "no search" wording is counted.
os.environ["RESEARCH_SEARCH_TOOL"] = "web_search_20260209"
os.environ["RESEARCH_MAX_SEARCHES"] = "10"
out, msgs = run([NS(model="claude-opus-5-5", stop_reason="end_turn", usage=usage(10, 10, 0),
                    content=[NS(type="server_tool_use", name="code_execution", input={"code": "x"}),
                             text("The search tool hit its usage limit, so this is background knowledge.")])])
tool = msgs.calls[0]["tools"][0]
check("search tool type can be overridden", tool["type"] == "web_search_20260209")
check("max_uses can be overridden", tool["max_uses"] == 10)
check("'no search' wording is counted", cr.STATS.text_says_no_search == 1)
check("non-search tool block does not count as a search", cr.STATS.searches == 0)
del os.environ["RESEARCH_SEARCH_TOOL"], os.environ["RESEARCH_MAX_SEARCHES"]

# 6. Searches are capped across resumes: the next request gets only what is left,
#    and no resume once the total is used up.
out, msgs = run([
    NS(model="claude-opus-5-5", stop_reason="pause_turn", usage=usage(10, 10, 3),
       content=[search_use(), search_ok(1), search_use(), search_ok(1), search_use(), search_ok(1)]),
    NS(model="claude-opus-5-5", stop_reason="pause_turn", usage=usage(10, 10, 2),
       content=[search_use(), search_ok(1), search_use(), search_ok(1), text("partial")]),
    NS(model="claude-opus-5-5", stop_reason="end_turn", usage=usage(10, 10, 0), content=[text("never")]),
])
check("second request gets the remaining searches", msgs.calls[1]["tools"][0]["max_uses"] == 2)
check("no resume after the search total is used up", len(msgs.calls) == 2)
check("capped by searches is counted", cr.STATS.capped == {"searches": 1})
check("partial text is kept and marked when capped", out == cr.CUT_SHORT_NOTE + "partial")

# 7. Cost cap stops resuming.
os.environ["RESEARCH_MAX_COST_USD"] = "0.5"
out, msgs = run([
    NS(model="claude-opus-5-5", stop_reason="pause_turn", usage=usage(0, 30000, 0), content=[text("a")]),
    NS(model="claude-opus-5-5", stop_reason="end_turn", usage=usage(0, 10, 0), content=[text("b")]),
])
check("no resume after the cost cap", len(msgs.calls) == 1 and cr.STATS.capped == {"cost": 1})
del os.environ["RESEARCH_MAX_COST_USD"]

# 8. A refusal after a resume drops the partial text and is counted.
out, msgs = run([
    NS(model="claude-opus-5-5", stop_reason="pause_turn", usage=usage(10, 10, 0), content=[text("half")]),
    NS(model="claude-opus-5-5", stop_reason="refusal", usage=usage(10, 0, 0), content=[]),
])
check("refusal after resume returns empty", out == "")
check("refusal and empty research counted", cr.STATS.refusals == 1 and cr.STATS.empty_research == 1)


# 9. An API error does not raise: empty research, counted as a failure.
class Boom:
    async def create(self, **kwargs):
        raise RuntimeError("overloaded")


cr.STATS = cr.ResearchStats()
cr._client = NS(beta=NS(messages=Boom()))
out = asyncio.run(cr.research_with_web_search("prompt", question_url="q"))
check("API error returns empty research", out == "" and cr.STATS.api_failures == 1)

# 9b. A configuration error raises (and costs nothing).
import anthropic  # noqa: E402
import httpx  # noqa: E402


class BadRequest:
    async def create(self, **kwargs):
        req = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
        raise anthropic.BadRequestError("bad", response=httpx.Response(400, request=req), body=None)


cr.STATS = cr.ResearchStats()
cr._client = NS(beta=NS(messages=BadRequest()))
try:
    asyncio.run(cr.research_with_web_search("prompt", question_url="q"))
    raised = False
except anthropic.BadRequestError:
    raised = True
check("configuration error raises", raised and cr.STATS.config_failures == 1)

# 9b2. A configuration error on a resumed request keeps the research so far.
class PauseThenBadRequest:
    def __init__(self):
        self.n = 0

    async def create(self, **kwargs):
        self.n += 1
        if self.n == 1:
            return NS(model="claude-opus-5-5", stop_reason="pause_turn", usage=usage(0, 10000, 1),
                      content=[search_use(), search_ok(3), text("found things")])
        req = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
        raise anthropic.BadRequestError("bad", response=httpx.Response(400, request=req), body=None)


cr.STATS = cr.ResearchStats()
cr._client = NS(beta=NS(messages=PauseThenBadRequest()))
out = asyncio.run(cr.research_with_web_search("prompt", question_url="q"))
check("resumed configuration error keeps research", out == cr.CUT_SHORT_NOTE + "found things")
check("resumed configuration error is counted and costed",
      cr.STATS.config_failures == 1 and cr.STATS.cost_usd > 0.2 and cr.STATS.capped == {"error": 1})


# 9b2b. Resumed configuration error with no text so far: empty research.
class PauseNoTextThenBadRequest(PauseThenBadRequest):
    async def create(self, **kwargs):
        self.n += 1
        if self.n == 1:
            return NS(model="claude-opus-5-5", stop_reason="pause_turn", usage=usage(10, 10, 1),
                      content=[search_use(), search_ok(3)])
        req = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
        raise anthropic.BadRequestError("bad", response=httpx.Response(400, request=req), body=None)


cr.STATS = cr.ResearchStats()
cr._client = NS(beta=NS(messages=PauseNoTextThenBadRequest()))
out = asyncio.run(cr.research_with_web_search("prompt", question_url="q"))
check("resumed configuration error without text gives empty research",
      out == "" and cr.STATS.empty_research == 1 and cr.STATS.capped == {"error": 1})


# 9b3. TypeError (SDK rejects an argument) raises on the first request.
class Typo:
    async def create(self, **kwargs):
        raise TypeError("unexpected keyword argument 'fallbacks'")


cr.STATS = cr.ResearchStats()
cr._client = NS(beta=NS(messages=Typo()))
try:
    asyncio.run(cr.research_with_web_search("prompt", question_url="q"))
    raised = False
except TypeError:
    raised = True
check("TypeError raises and is counted", raised and cr.STATS.config_failures == 1)

# 9c. Searches inside code execution are counted from usage.
out, msgs = run([
    NS(model="claude-opus-5-5", stop_reason="pause_turn", usage=usage(10, 10, 5),
       content=[NS(type="server_tool_use", name="code_execution", input={}), text("x")]),
    NS(model="claude-opus-5-5", stop_reason="end_turn", usage=usage(10, 10, 0), content=[text("y")]),
])
check("searches counted from usage stop the resume", len(msgs.calls) == 1 and cr.STATS.searches == 5)

# 9d. Cited URLs are listed after the research text (once each, in order).
def cited(t, *pairs):
    return NS(type="text", text=t,
              citations=[NS(type="web_search_result_location", url=u, title=ti) for u, ti in pairs])


out, msgs = run([NS(model="claude-opus-5-5", stop_reason="end_turn", usage=usage(10, 10, 1), content=[
    search_use(), search_ok(2),
    cited("CBO says 8.15T. ", ("https://cbo.gov/a", "CBO outlook")),
    cited("Treasury says 7.4T.", ("https://fiscal.treasury.gov/b", ""), ("https://cbo.gov/a", "CBO outlook")),
])])
check("cited urls are listed once each, in order",
      out == "CBO says 8.15T. Treasury says 7.4T.\n\nSources cited in this research:\n"
             "- CBO outlook https://cbo.gov/a\n- https://fiscal.treasury.gov/b")
out, msgs = run([NS(model="claude-opus-5-5", stop_reason="refusal", usage=usage(10, 0, 0),
                    content=[cited("x", ("https://cbo.gov/a", "t"))])])
check("no source list on a refusal", out == "")
out, msgs = run([NS(model="claude-opus-5-5", stop_reason="end_turn", usage=usage(10, 10, 1), content=[
    cited("Fine.", ("https://x.org/1", "API usage limit\nexplained " + "y" * 300)),
])])
check("a page title does not count as 'no search' wording", cr.STATS.text_says_no_search == 0)
check("page titles are one line and shortened",
      out.splitlines()[-1].startswith("- API usage limit explained yyy") and "..." in out
      and len(out.splitlines()[-1]) < 200)

# 10. max_tokens stop keeps the text it has.
out, msgs = run([NS(model="claude-opus-5-5", stop_reason="max_tokens", usage=usage(10, 10, 0),
                    content=[text("cut off")])])
check("max_tokens keeps partial text", out == "cut off")

# 11. Bad overrides fall back or are clamped.
os.environ["RESEARCH_MAX_SEARCHES"] = "abc"
out, msgs = run([NS(model="claude-opus-5-5", stop_reason="end_turn", usage=usage(1, 1, 0), content=[text("x")])])
check("non-number max searches falls back to 5", msgs.calls[0]["tools"][0]["max_uses"] == 5)
os.environ["RESEARCH_MAX_SEARCHES"] = "999"
out, msgs = run([NS(model="claude-opus-5-5", stop_reason="end_turn", usage=usage(1, 1, 0), content=[text("x")])])
check("large max searches is clamped to 10", msgs.calls[0]["tools"][0]["max_uses"] == 10)
del os.environ["RESEARCH_MAX_SEARCHES"]
os.environ["RESEARCH_SEARCH_TOOL"] = "web_search_bogus"
out, msgs = run([NS(model="claude-opus-5-5", stop_reason="end_turn", usage=usage(1, 1, 0), content=[text("x")])])
check("unknown search tool falls back", msgs.calls[0]["tools"][0]["type"] == "web_search_20250305")
del os.environ["RESEARCH_SEARCH_TOOL"]

# 12. Cost is priced by the model that answered.
out, msgs = run([NS(model="claude-fable-5-2", stop_reason="end_turn", usage=usage(1_000_000, 0, 0),
                    content=[text("x")])])
check("cost uses the answering model's price", abs(cr.STATS.cost_usd - 8.0) < 1e-9)

print("\nfailures:", failures)
sys.exit(1 if failures else 0)
