"""
Offline check for main.py: runs the real __main__ block with the network
part (asyncio.run of the forecasting coroutines) replaced by a stub, so the
syntax, imports, model settings and bot construction are exercised without
calling Metaculus or the Anthropic API.

Run from the repo root:  python <this file>
"""
import asyncio
import os
import runpy
import sys

# Dummy values only so the environment check passes. Nothing is sent anywhere:
# every coroutine that would touch the network is closed without running.
os.environ["METACULUS_TOKEN"] = "offline-check-not-a-real-token"
os.environ["ANTHROPIC_API_KEY"] = "offline-check-not-a-real-key"
os.environ.pop("PUBLISH_TO_METACULUS", None)
# litellm downloads its price table at import unless told to use the bundled copy.
os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"

calls = []

# Hard guarantee: refuse every outgoing connection for the rest of this process.
import socket


_LOOPBACK = {"127.0.0.1", "::1", "localhost"}
_real_connect = socket.socket.connect
blocked_attempts = []


def _is_loopback(address):
    return isinstance(address, tuple) and len(address) >= 1 and address[0] in _LOOPBACK


def _guarded_connect(self, address, *args, **kwargs):
    # asyncio on Windows needs a loopback socket pair for its own event loop.
    if _is_loopback(address):
        return _real_connect(self, address, *args, **kwargs)
    blocked_attempts.append(address)
    raise RuntimeError(f"network blocked by offline check: {address!r}")


def _blocked(address=None, *args, **kwargs):
    blocked_attempts.append(address)
    raise RuntimeError(f"network blocked by offline check: {address!r}")


socket.socket.connect = _guarded_connect
socket.socket.connect_ex = _guarded_connect
socket.create_connection = _blocked

# forecasting_tools applies nest_asyncio on import, which replaces asyncio.run.
# Import it first so the stub below is the one main.py ends up calling.
sys.path.insert(0, os.getcwd())
from bot_helpers import silence_noisy_dependencies

silence_noisy_dependencies()
import forecasting_tools  # noqa: E402,F401


def fake_asyncio_run(coro, *args, **kwargs):
    calls.append(getattr(coro, "__qualname__", repr(coro)))
    coro.close()
    return []


asyncio.run = fake_asyncio_run
sys.argv = ["main.py", "--mode", sys.argv[1] if len(sys.argv) > 1 else "test_questions"]
sys.path.insert(0, os.getcwd())

ns = runpy.run_path("main.py", run_name="__main__")

bot = ns["template_bot"]
print("\n=== offline check ===")
print("publish_to_metaculus:", ns["publish_to_metaculus"], "| bot.publish:", bot.publish_reports_to_metaculus)
for purpose in ("default", "researcher", "summarizer", "parser"):
    llm = bot.get_llm(purpose)
    if isinstance(llm, str):
        print(f"{purpose}: {llm}")
        continue
    kw = dict(llm.litellm_kwargs)
    print(f"{purpose}: model={llm.model} kwargs={ {k: kw[k] for k in sorted(kw) if k not in ('model',)} }")
print("stubbed network calls:", calls)
print("blocked outgoing connections:", blocked_attempts)
